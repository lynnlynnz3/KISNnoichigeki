#!/usr/bin/env python3
"""Gate-1 CPU Verification Suite for Kimi-Nozo Anchor-Only Cold Rescue, Official Kimi-K3.1 Server & DSpark Fast KV.

責務 (Responsibility):
  - ローカル CPU (GPU / SSH 不使用) 上で以下 5 群の完全単体・結合テストを実行する:
      1. `select_nozo_routed_experts` の `cold_anchor_only=True`・`cold_score_margin`
         および `KimiV7FastRunner.reset_cache(decay_moe_shift=...)` の厳密検証。
      2. `encode_kimi_chat_messages` の実機 GGUF 確定公式テンプレート
         (`<|open|>=163587, <|close|>=163588, <|sep|>=163589, <|end_of_msg|>=163586`) 厳密検証。
      3. `Utf8SafeTokenStreamDecoder` (3 バイト日本語「騰」「点」分割ゼロ文字化け・`stop` 境界保護)
         + `KimiThinkingStreamParser` (`reasoning_content` / `content` 分離・`<|close|>` 以降タグ漏出 0)
         + `apply_repetition_penalty` / `apply_tree_repetition_penalty`。
      4. 実 `ThreadingHTTPServer` (`127.0.0.1:0`) + モックエンジン結合テスト
         (`/health`, `/v1/models`, `/`, `/avatar` 404 & 200, `OPTIONS` CORS,
         `POST /v1/chat/completions` の即答モード `<|close|>` 停止・思考モード `reasoning_content` 分離・
         `stream=true` SSE・`stop` 文字列・CLI スイートスポット既定値)。
      5. `OfficialDSparkDrafter` の事前確保連続 KV バッファ + ゼロコピー GQA ブロードキャスト +
         自動倍増リサイズ + O(1) `rollback_kv` が、旧 `np.stack + np.repeat` 参照実装と
         100% ビット同一 (`bit_diffs == 0`) であることを検証する。

ここでは扱わないこと (Out of Scope):
  - Multi-GPU 実機での 93 層モデルロードおよび E2E 生成速度計測 (Gate-2/3 担当)。
"""

from __future__ import annotations

import http.client
import json
import math
import py_compile
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Iterator

import numpy as np

kScriptDir = Path(__file__).resolve().parent
if str(kScriptDir) not in sys.path:
    sys.path.insert(0, str(kScriptDir))

import kimi_nozo_server as nozo_srv  # noqa: E402
import kimi_v7_dspark_bridge as dspark_bridge  # noqa: E402
import kimi_v7_fast_proto as fast_proto  # noqa: E402
import kimi_v7_inference_proto as infer_proto  # noqa: E402

kNumExperts = 896


class _MockByteTokenizer:
    """`PureTiktokenBPE` と同一契約 (特殊トークン文字列をそのままバイト分割し、ID->bytes を UTF-8 復号) のモック。"""

    def __init__(self, extra_id_to_bytes: dict[int, bytes] | None = None) -> None:
        self.id_to_bytes: dict[int, bytes] = {b: bytes([b]) for b in range(256)}
        if extra_id_to_bytes:
            self.id_to_bytes.update(extra_id_to_bytes)

    def encode(self, text: str, add_bos: bool = True) -> list[int]:
        ids = [nozo_srv.kKimiBosTokenId] if add_bos else []
        ids.extend(list(text.encode("utf-8")))
        return ids

    def decode(self, ids: list[int]) -> str:
        out = bytearray()
        for tid in ids:
            if tid == nozo_srv.kKimiBosTokenId:
                continue
            if tid == nozo_srv.kKimiEndOfMsgTokenId:
                break
            b = self.id_to_bytes.get(int(tid))
            if b is not None:
                out.extend(b)
        return out.decode("utf-8", errors="replace")


def test_anchor_only_score_gated_cold_and_decay() -> None:
    """Test 1: `cold_anchor_only` + `cold_score_margin` + 既定値ビット同一 + `reset_cache(decay_moe_shift)`。"""
    rng = np.random.default_rng(20261213)
    n_tok = 16
    r_probs = rng.uniform(0.01, 0.25, size=(n_tok, kNumExperts)).astype(np.float32)
    r_bias = rng.normal(0.0, 0.02, size=(kNumExperts,)).astype(np.float32)

    # 1A) 既定値は厳密 Top-16 と 100% ビット同一
    sel_ref = (r_probs + r_bias[None, :]).astype(np.float32)
    idx_ref = np.argpartition(sel_ref, -16, axis=-1)[:, -16:]
    ord_ref = np.argsort(-np.take_along_axis(sel_ref, idx_ref, axis=-1), axis=-1)
    exp_ref = np.take_along_axis(idx_ref, ord_ref, axis=-1).astype(np.int32)
    w_ref = np.take_along_axis(r_probs, exp_ref, axis=-1).astype(np.float32)
    w_ref /= np.sum(w_ref, axis=-1, keepdims=True) + 1e-12

    exp_def, w_def, _ = fast_proto.select_nozo_routed_experts(r_probs, r_bias)
    assert np.array_equal(exp_def, exp_ref)
    assert np.array_equal(w_def, w_ref)

    # 1B) Anchor-Only (`t=0` のみ max_cold=1 許可) + Score-Margin (`0.35 * sel_std`)
    hot_mask = np.zeros(kNumExperts, dtype=bool)
    hot_mask[:32] = True
    r_probs_c = np.full((n_tok, kNumExperts), 0.05, dtype=np.float32)
    r_bias_c = np.zeros(kNumExperts, dtype=np.float32)
    for h in range(32):
        r_probs_c[:, h] = np.float32(0.30 + 0.004 * h)

    r_probs_c[0, 100] = np.float32(0.75)
    r_probs_c[0, 102] = np.float32(0.65)
    r_probs_c[0, 101] = np.float32(0.402)
    r_probs_c[1:, 200] = np.float32(0.99)

    exp_ao, w_ao, st_ao = fast_proto.select_nozo_routed_experts(
        r_probs=r_probs_c,
        r_bias=r_bias_c,
        k_active=8,
        hot_mask=hot_mask,
        cache_bias=0.25,
        max_cold_experts=1,
        allow_cold_cap=True,
        cold_anchor_only=True,
        cold_score_margin=0.35,
    )
    t0_cold = [int(e) for e in exp_ao[0].tolist() if not hot_mask[int(e)]]
    assert t0_cold == [100]
    for t_idx in range(1, n_tok):
        assert [int(e) for e in exp_ao[t_idx].tolist() if not hot_mask[int(e)]] == []
    assert st_ao["nozo_cold_selected"] == 1
    w_expected = np.take_along_axis(r_probs_c, exp_ao, axis=-1).astype(np.float32)
    w_expected /= np.sum(w_expected, axis=-1, keepdims=True) + 1e-12
    assert np.max(np.abs(w_ao - w_expected)) < 1e-6
    assert np.allclose(np.sum(w_ao, axis=-1), 1.0, atol=1e-5)

    # 1C) 微差冷エキスパート棄却
    r_probs_small = r_probs_c.copy()
    r_probs_small[0, 100] = np.float32(0.05)
    r_probs_small[0, 102] = np.float32(0.05)
    exp_rej, _, st_rej = fast_proto.select_nozo_routed_experts(
        r_probs=r_probs_small,
        r_bias=r_bias_c,
        k_active=8,
        hot_mask=hot_mask,
        cache_bias=0.0,
        max_cold_experts=1,
        allow_cold_cap=True,
        cold_anchor_only=True,
        cold_score_margin=0.35,
    )
    assert st_rej["nozo_cold_selected"] == 0
    assert all(hot_mask[int(e)] for e in np.unique(exp_rej).tolist())

    # 1D) reset_cache(decay_moe_shift=1)
    calls: list[tuple[str, Any]] = []

    class _MockFast:
        def reset_cache(self) -> None:
            calls.append(("fast_reset", None))

    class _MockMoeWithDecay:
        def decay_lru_freq(self, shift_bits: int) -> None:
            calls.append(("moe_decay", shift_bits))

    class _MockMoeNoDecay:
        pass

    runner = object.__new__(fast_proto.KimiV7FastRunner)
    runner.fast = _MockFast()  # type: ignore[assignment]
    runner.moe = _MockMoeWithDecay()  # type: ignore[assignment]
    runner._forward_step_count = 7
    runner.reset_cache()
    assert runner._forward_step_count == 0 and calls == [("fast_reset", None)]
    runner._forward_step_count = 9
    runner.reset_cache(decay_moe_shift=1)
    assert runner._forward_step_count == 0
    assert calls == [("fast_reset", None), ("fast_reset", None), ("moe_decay", 1)]
    runner.moe = _MockMoeNoDecay()  # type: ignore[assignment]
    runner.reset_cache(decay_moe_shift=2)
    assert runner._forward_step_count == 0

    # 1E) cold_anchor_only は投機検証ステップのみ有効、マルチトークン・プリフィル時は必ず無効
    runner.nozo_cold_anchor_only = True
    assert runner._effective_cold_anchor_only(tree_plan=None, compute_logits_all_tokens=False) is False
    assert runner._effective_cold_anchor_only(tree_plan=None, compute_logits_all_tokens=True) is True
    assert runner._effective_cold_anchor_only(tree_plan=object(), compute_logits_all_tokens=False) is True  # type: ignore[arg-type]
    runner.nozo_cold_anchor_only = False
    assert runner._effective_cold_anchor_only(tree_plan=object(), compute_logits_all_tokens=True) is False  # type: ignore[arg-type]
    print("[TEST 1] PASS (Anchor-Only + Prefill Guard + Score-Margin cold rescue + unbiased route_w + reset_cache decay)", flush=True)


def test_encode_kimi_chat_messages_gguf_official() -> None:
    """Test 2: 実機 GGUF 確定 Kimi-K3.1-Pro `<|open|>/<|close|>/<|sep|>/<|end_of_msg|>` 厳密検証。"""
    tok = _MockByteTokenizer()

    def ot(tag: str, attrs: list[tuple[str, str]] | None = None) -> list[int]:
        s = tag + ("".join(f' {k}="{v}"' for k, v in attrs) if attrs else "")
        return [163587] + tok.encode(s, add_bos=False) + [163589]

    def ct(tag: str) -> list[int]:
        return [163588] + tok.encode(tag, add_bos=False) + [163589]

    msgs = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "こんにちは"},
        {"role": "assistant", "content": "やあ！"},
        {"role": "user", "content": [{"type": "text", "text": "続き"}, {"type": "text", "text": "教えて"}]},
    ]
    prefix_expected = (
        [163584]
        + ot("message", [("role", "system")]) + tok.encode("SYS", add_bos=False) + ct("message") + [163586]
        + ot("message", [("role", "user")]) + tok.encode("こんにちは", add_bos=False) + ct("message") + [163586]
        + ot("message", [("role", "assistant")])
        + ot("response") + tok.encode("やあ！", add_bos=False) + ct("response")
        + ct("message") + [163586]
        + ot("message", [("role", "user")]) + tok.encode("続き教えて", add_bos=False) + ct("message") + [163586]
    )

    ids_instant = nozo_srv.encode_kimi_chat_messages(tok, msgs, enable_thinking=False)
    expected_instant = prefix_expected + ot("message", [("role", "assistant")]) + ot("response")
    assert ids_instant == expected_instant, f"Instant mode mismatch:\n{ids_instant}\nvs\n{expected_instant}"

    ids_think = nozo_srv.encode_kimi_chat_messages(tok, msgs, enable_thinking=True)
    expected_think = prefix_expected + ot("message", [("role", "assistant")]) + ot("think")
    assert ids_think == expected_think, f"Thinking mode mismatch:\n{ids_think}\nvs\n{expected_think}"
    assert nozo_srv.kKimiCloseTagTokenId in nozo_srv.kKimiInstantReplyEogTokenIds
    assert nozo_srv.kKimiCloseTagTokenId not in nozo_srv.kKimiBaseEogTokenIds
    print("[TEST 2] PASS (Official GGUF Kimi-K3.1 <|open|>/<|close|>/<|sep|>/<|end_of_msg|> template)", flush=True)


def test_utf8_stream_decoder_thinking_parser_and_rep_penalty() -> None:
    """Test 3: UTF-8 分割ゼロ文字化け + `KimiThinkingStreamParser` + `stop` 緩衝 + `repetition_penalty`。"""
    # 3A) 3 バイト日本語「騰」「点」2/3 分割ゼロ文字化け
    tok = _MockByteTokenizer({
        1000: "沸".encode("utf-8"),
        1001: b"\xe9\xa8",
        1002: b"\xb0",
        1003: b"\xe7",
        1004: b"\x82",
        1005: b"\xb9",
        1006: "は86°C".encode("utf-8"),
    })
    dec = nozo_srv.Utf8SafeTokenStreamDecoder(tok)
    emitted: list[str] = []
    for tid in [1000, 1001, 1002, 1003, 1004, 1005, 1006]:
        delta, stopped = dec.push_token(tid)
        assert not stopped and "\ufffd" not in delta
        emitted.append(delta)
    emitted.append(dec.flush())
    assert emitted[0] == "沸" and emitted[1] == "" and emitted[2] == "騰"
    assert emitted[3] == "" and emitted[4] == "" and emitted[5] == "点"
    assert "".join(emitted) == "沸騰点は86°C"

    # 3B) KimiThinkingStreamParser: think -> <|close|>think<|sep|><|open|>response<|sep|> -> content -> <|close|>response<|sep|>
    tok_th = _MockByteTokenizer({
        4001: "検".encode("utf-8"),
        4002: b"\xe8\xa8",        # 「討」先頭 2 バイト (think 内で分割!)
        4003: b"\x8e",            # 「討」末尾 1 バイト
        4004: "中".encode("utf-8"),
        4005: "答えは86°C".encode("utf-8"),
        4006: "だよ！".encode("utf-8"),
    })
    stream_seq = (
        [4001, 4002, 4003, 4004]
        + [163588] + tok_th.encode("think", add_bos=False) + [163589]
        + [163587] + tok_th.encode("response", add_bos=False) + [163589]
        + [4005, 4006]
        + [163588] + tok_th.encode("response", add_bos=False) + [163589]
        + [163588] + tok_th.encode("message", add_bos=False) + [163589]
        + [163586]
    )
    parser = nozo_srv.KimiThinkingStreamParser(tok_th)
    r_acc: list[str] = []
    c_acc: list[str] = []
    stopped_idx = -1
    for idx, tid in enumerate(stream_seq):
        rd, cd, st = parser.push_token(tid)
        assert "\ufffd" not in rd and "\ufffd" not in cd
        if rd:
            r_acc.append(rd)
        if cd:
            c_acc.append(cd)
        if st:
            stopped_idx = idx
            break
    rt, ct = parser.flush()
    r_acc.append(rt)
    c_acc.append(ct)
    assert "".join(r_acc) == "検討中", f"Unexpected reasoning_content: {''.join(r_acc)!r}"
    assert "".join(c_acc) == "答えは86°Cだよ！", f"Unexpected content: {''.join(c_acc)!r}"
    # response 直後の最初の `<|close|>` (163588) で即停止し、後続タグが一切漏出しないこと!
    assert stream_seq[stopped_idx] == 163588

    # 3C) `stop` 文字列境界保護
    tok_stop = _MockByteTokenizer({
        2001: "答え<EN".encode("utf-8"),
        2002: "X>続き<EN".encode("utf-8"),
        2003: "D>漏出禁止".encode("utf-8"),
    })
    dec_stop = nozo_srv.Utf8SafeTokenStreamDecoder(tok_stop, stop_strings=["<END>"])
    d1, s1 = dec_stop.push_token(2001)
    d2, s2 = dec_stop.push_token(2002)
    d3, s3 = dec_stop.push_token(2003)
    assert d1 == "答え" and not s1 and d2 == "<ENX>続き" and not s2 and d3 == "" and s3 is True
    assert dec_stop.flush() == ""

    # 3D) `repetition_penalty`
    logits = np.array([[2.0, -2.0, 3.0, -3.0]], dtype=np.float32)
    assert nozo_srv.apply_repetition_penalty(logits, [0, 1], penalty=1.0) is logits
    pen = nozo_srv.apply_repetition_penalty(logits, [0, 1], penalty=1.1)
    assert np.isclose(pen[0, 0], 2.0 / 1.1, atol=1e-6) and np.isclose(pen[0, 1], -2.0 * 1.1, atol=1e-6)
    assert pen[0, 2] == 3.0 and pen[0, 3] == -3.0
    print("[TEST 3] PASS (UTF-8 split zero-mojibake + KimiThinkingStreamParser + stop + repetition_penalty)", flush=True)


class _MockServerEngine:
    """実 `ThreadingHTTPServer` 結合テスト用の軽量モックエンジン (実テンプレート・実タグ分離パーサを使用)。"""

    def __init__(self, avatar_bytes: bytes | None = None, avatar_mime: str | None = None) -> None:
        self.model_id = nozo_srv.kDefaultModelId
        self.max_ctx_len = nozo_srv.kDefaultMaxCtxLen
        self.started_at = 1765584000.0
        self.avatar_bytes = avatar_bytes
        self.avatar_mime = avatar_mime
        self.tok = _MockByteTokenizer({
            3001: "富士山の沸".encode("utf-8"),
            3002: b"\xe9\xa8",          # 「騰」前半 2 バイト
            3003: b"\xb0",              # 「騰」後半 1 バイト
            3004: "点は86°C".encode("utf-8"),
            3005: "だよ！".encode("utf-8"),
            3006: "STOP_".encode("utf-8"),
            3007: "HERE余剰".encode("utf-8"),
            3010: "標高3776mの気圧を確認".encode("utf-8"),
        })
        self.last_call_kwargs: dict[str, Any] = {}
        self.total_requests = 0

    def get_health_dict(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "ready": True,
            "model": self.model_id,
            "has_avatar": bool(self.avatar_bytes is not None),
            "moe_lru": {"enabled": True, "sq2_total_cap_experts": 11520, "cum_sq2_hit_pct": 99.4},
            "metrics": {"total_requests": self.total_requests, "last_tok_per_s": 8.5},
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
        prompt_ids = nozo_srv.encode_kimi_chat_messages(self.tok, messages, enable_thinking=enable_thinking)
        self.last_call_kwargs = {
            "prompt_len": len(prompt_ids),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stop": stop,
            "enable_thinking": enable_thinking,
            "repetition_penalty": repetition_penalty,
            "seed": seed,
        }
        self.total_requests += 1
        metrics = {"tok_per_s": 9.1, "elapsed_seconds": 0.55, "tau": 5.0, "round_lru_sq2_hit_pct": 99.5, "cum_lru_sq2_hit_pct": 99.4}

        if enable_thinking:
            seq = (
                [3010]
                + [163588] + self.tok.encode("think", add_bos=False) + [163589]
                + [163587] + self.tok.encode("response", add_bos=False) + [163589]
                + [3001, 3002, 3003, 3004, 3005]
                + [163588] + self.tok.encode("response", add_bos=False) + [163589]
                + [163586]
            )
            parser = nozo_srv.KimiThinkingStreamParser(self.tok, stop_strings=stop)
            comp = 0
            for tid in seq:
                if tid in nozo_srv.kKimiBaseEogTokenIds:
                    rt, ct = parser.flush()
                    yield {"delta": ct, "reasoning_delta": rt, "finish_reason": "stop", "prompt_tokens": len(prompt_ids), "completion_tokens": comp, "metrics": metrics}
                    return
                comp += 1
                rd, cd, hit_stop = parser.push_token(tid)
                if hit_stop:
                    rt, ct = parser.flush()
                    yield {"delta": cd + ct, "reasoning_delta": rd + rt, "finish_reason": "stop", "prompt_tokens": len(prompt_ids), "completion_tokens": comp, "metrics": metrics}
                    return
                if rd or cd:
                    yield {"delta": cd, "reasoning_delta": rd, "finish_reason": None, "prompt_tokens": len(prompt_ids), "completion_tokens": comp, "metrics": metrics}
            return

        # 即答モード: `<|close|>` (163588) + response + <|sep|> + <|end_of_msg|> が来ても最初の 163588 で即停止
        seq = [3001, 3002, 3003, 3004, 3005]
        if stop:
            seq.extend([3006, 3007])
        seq.extend([163588] + self.tok.encode("response", add_bos=False) + [163589, 163586])
        dec = nozo_srv.Utf8SafeTokenStreamDecoder(self.tok, stop_strings=stop)
        comp = 0
        for tid in seq:
            if cancel_event is not None and cancel_event.is_set():
                break
            if tid in nozo_srv.kKimiInstantReplyEogTokenIds:
                yield {"delta": dec.flush(), "reasoning_delta": "", "finish_reason": "stop", "prompt_tokens": len(prompt_ids), "completion_tokens": comp, "metrics": metrics}
                return
            comp += 1
            delta, hit_stop = dec.push_token(tid)
            if hit_stop:
                yield {"delta": delta, "reasoning_delta": "", "finish_reason": "stop", "prompt_tokens": len(prompt_ids), "completion_tokens": comp, "metrics": metrics}
                return
            if delta:
                yield {"delta": delta, "reasoning_delta": "", "finish_reason": None, "prompt_tokens": len(prompt_ids), "completion_tokens": comp, "metrics": metrics}


def test_http_server_integration_and_avatar_and_cli() -> None:
    """Test 4: 実 `ThreadingHTTPServer` 結合テスト (`/health`, `/v1/models`, `/`, `/avatar`, CORS, SSE, thinking, stop)。"""
    args = nozo_srv.build_arg_parser().parse_args([])
    assert args.host == "0.0.0.0" and args.port == 18450
    assert args.avatar_path is None
    assert args.nozo_active_experts == 8 and args.nozo_cache_bias == 0.25
    assert args.nozo_max_cold_experts == 1 and args.nozo_cold_anchor_only is True
    assert args.nozo_cold_score_margin == 0.35 and args.nozo_layer_m_schedule == "all:0"
    assert args.crossword_margin == 1.8 and args.crossword_min_prob_ratio == 0.12
    assert args.adaptive_tree is True and args.tree_budget == 16 and args.repetition_penalty == 1.05
    # Wave V6 CLI defaults
    assert args.hot_experts_snapshot == "" and args.prewarm_max_experts_per_layer == 120
    assert args.prewarm_prompts is False and args.prefix_cache is True
    args_no_pc = nozo_srv.build_arg_parser().parse_args(["--no-prefix-cache", "--prewarm-prompts"])
    assert args_no_pc.prefix_cache is False and args_no_pc.prewarm_prompts is True

    # `load_optional_avatar`: 未指定時は (None, None)、明示 PNG 指定時はバイト列 + image/png
    assert nozo_srv.load_optional_avatar(None) == (None, None)
    fake_png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
    with tempfile.TemporaryDirectory(prefix="kimi_av_test_") as td:
        av_p = Path(td) / "icon.png"
        av_p.write_bytes(fake_png)
        av_b, av_m = nozo_srv.load_optional_avatar(av_p)
        assert av_b == fake_png and av_m == "image/png"

    engine = _MockServerEngine(avatar_bytes=None, avatar_mime=None)
    server = nozo_srv.create_http_server(engine, host="127.0.0.1", port=0)
    port = int(server.server_address[1])
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()

    try:
        def _req(method: str, path: str, body: dict[str, Any] | None = None) -> tuple[int, dict[str, str], bytes]:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
            try:
                headers: dict[str, str] = {}
                raw = None
                if body is not None:
                    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
                    headers["Content-Type"] = "application/json"
                conn.request(method, path, body=raw, headers=headers)
                resp = conn.getresponse()
                data = resp.read()
                hdrs = {k.lower(): v for k, v in resp.getheaders()}
                return resp.status, hdrs, data
            finally:
                conn.close()

        # 4A) GET /health & /avatar (未指定時 404 -> 指定時 200 image/png)
        st, hdr, raw = _req("GET", "/health")
        assert st == 200 and hdr.get("access-control-allow-origin") == "*"
        health = json.loads(raw.decode("utf-8"))
        assert health["status"] == "ok" and health["has_avatar"] is False
        st_av0, _, _ = _req("GET", "/avatar")
        assert st_av0 == 404

        engine.avatar_bytes = fake_png
        engine.avatar_mime = "image/png"
        st_av1, hdr_av1, raw_av1 = _req("GET", "/avatar")
        assert st_av1 == 200 and hdr_av1.get("content-type") == "image/png" and raw_av1 == fake_png
        st_h2, _, raw_h2 = _req("GET", "/health")
        assert st_h2 == 200 and json.loads(raw_h2.decode("utf-8"))["has_avatar"] is True

        # 4B) GET /v1/models, GET /, OPTIONS CORS
        st, hdr, raw = _req("GET", "/v1/models")
        assert st == 200 and json.loads(raw.decode("utf-8"))["data"][0]["id"] == "kimi-3.1-pro-nozo"
        st, _, raw = _req("GET", "/")
        assert st == 200 and "/v1/chat/completions" in raw.decode("utf-8") and "/avatar" in raw.decode("utf-8")
        st_opt, hdr_opt, _ = _req("OPTIONS", "/v1/chat/completions")
        assert st_opt == 204 and hdr_opt.get("access-control-allow-origin") == "*"

        # 4C) POST /v1/chat/completions (即答 stream=false: `<|close|>` 厳密停止・タグ漏出 0)
        st, _, raw = _req(
            "POST",
            "/v1/chat/completions",
            {"model": "kimi-3.1-pro-nozo", "messages": [{"role": "user", "content": "富士山の沸点は？"}], "stream": False},
        )
        assert st == 200
        res_inst = json.loads(raw.decode("utf-8"))
        assert res_inst["choices"][0]["message"]["content"] == "富士山の沸騰点は86°Cだよ！"
        assert "reasoning_content" not in res_inst["choices"][0]["message"]
        assert res_inst["choices"][0]["finish_reason"] == "stop"

        # 4D) POST /v1/chat/completions (思考モード stream=false: reasoning_content / content 分離)
        st, _, raw = _req(
            "POST",
            "/v1/chat/completions",
            {
                "model": "kimi-3.1-pro-nozo",
                "messages": [{"role": "user", "content": "富士山の沸点は？"}],
                "stream": False,
                "extra_body": {"enable_thinking": True},
            },
        )
        assert st == 200
        res_th = json.loads(raw.decode("utf-8"))
        assert res_th["choices"][0]["message"]["reasoning_content"] == "標高3776mの気圧を確認"
        assert res_th["choices"][0]["message"]["content"] == "富士山の沸騰点は86°Cだよ！"

        # 4E) POST /v1/chat/completions (思考モード stream=true SSE: reasoning_content + content + 0 mojibake + [DONE])
        st, hdr, raw = _req(
            "POST",
            "/v1/chat/completions",
            {
                "model": "kimi-3.1-pro-nozo",
                "messages": [{"role": "user", "content": "思考ストリーミング"}],
                "stream": True,
                "extra_body": {"enable_thinking": True},
            },
        )
        assert st == 200 and "text/event-stream" in hdr.get("content-type", "")
        events = [blk.strip() for blk in raw.decode("utf-8").split("\n\n") if blk.strip()]
        assert events[-1] == "data: [DONE]"
        r_sse: list[str] = []
        c_sse: list[str] = []
        finish_seen: str | None = None
        for ev_line in events[:-1]:
            ev_obj = json.loads(ev_line[6:])
            ch = ev_obj["choices"][0]
            rd = ch.get("delta", {}).get("reasoning_content", "")
            cd = ch.get("delta", {}).get("content", "")
            assert "\ufffd" not in rd and "\ufffd" not in cd
            if rd:
                r_sse.append(rd)
            if cd:
                c_sse.append(cd)
            if ch.get("finish_reason") is not None:
                finish_seen = ch["finish_reason"]
        assert "".join(r_sse) == "標高3776mの気圧を確認"
        assert "".join(c_sse) == "富士山の沸騰点は86°Cだよ！"
        assert finish_seen == "stop"

        # 4F) `stop` 文字列境界切断 & 空 messages 400
        st, _, raw = _req(
            "POST",
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "stop test"}], "stream": False, "stop": ["STOP_HERE"]},
        )
        assert st == 200 and json.loads(raw.decode("utf-8"))["choices"][0]["message"]["content"] == "富士山の沸騰点は86°Cだよ！"
        st_bad, _, _ = _req("POST", "/v1/chat/completions", {"messages": []})
        assert st_bad == 400
    finally:
        server.shutdown()
        server.server_close()
        th.join(timeout=3.0)

    print("[TEST 4] PASS (Live ThreadingHTTPServer /health /avatar /v1/models / CORS thinking SSE stop & CLI)", flush=True)


def test_dspark_preallocated_kv_bit_exact_parity() -> None:
    """Test 5: `OfficialDSparkDrafter` 事前確保連続 KV + ゼロコピー GQA + 自動倍増 + O(1) rollback のビット同一性検証。"""
    rng = np.random.default_rng(2026121305)
    n_layers = 2
    hidden = 32
    aux_in = 64
    n_q_heads = 12
    n_kv_heads = 2
    head_dim = 8
    gqa_ratio = n_q_heads // n_kv_heads
    mlp_inter = 24
    vocab = 48
    block_size = 7

    # 決定的線形重み辞書 (高速経路と旧参照経路で完全共有)
    weights: dict[str, np.ndarray] = {
        "fc": rng.standard_normal((hidden, aux_in)).astype(np.float32) * 0.1,
        "language_model.lm_head": rng.standard_normal((vocab, hidden)).astype(np.float32) * 0.1,
    }
    small_1d: dict[str, np.ndarray] = {
        "hidden_norm.weight": rng.uniform(0.8, 1.2, size=(hidden,)).astype(np.float32),
        "norm.weight": rng.uniform(0.8, 1.2, size=(hidden,)).astype(np.float32),
    }
    for il in range(n_layers):
        lp = f"layers.{il}"
        sp = f"{lp}.self_attn"
        small_1d[f"{lp}.input_layernorm.weight"] = rng.uniform(0.8, 1.2, size=(hidden,)).astype(np.float32)
        small_1d[f"{sp}.q_norm.weight"] = rng.uniform(0.8, 1.2, size=(head_dim,)).astype(np.float32)
        small_1d[f"{sp}.k_norm.weight"] = rng.uniform(0.8, 1.2, size=(head_dim,)).astype(np.float32)
        small_1d[f"{lp}.post_attention_layernorm.weight"] = rng.uniform(0.8, 1.2, size=(hidden,)).astype(np.float32)
        weights[f"{sp}.q_proj"] = rng.standard_normal((n_q_heads * head_dim, hidden)).astype(np.float32) * 0.1
        weights[f"{sp}.k_proj"] = rng.standard_normal((n_kv_heads * head_dim, hidden)).astype(np.float32) * 0.1
        weights[f"{sp}.v_proj"] = rng.standard_normal((n_kv_heads * head_dim, hidden)).astype(np.float32) * 0.1
        weights[f"{sp}.o_proj"] = rng.standard_normal((hidden, n_q_heads * head_dim)).astype(np.float32) * 0.1
        weights[f"{lp}.mlp.gate_proj"] = rng.standard_normal((mlp_inter, hidden)).astype(np.float32) * 0.1
        weights[f"{lp}.mlp.up_proj"] = rng.standard_normal((mlp_inter, hidden)).astype(np.float32) * 0.1
        weights[f"{lp}.mlp.down_proj"] = rng.standard_normal((hidden, mlp_inter)).astype(np.float32) * 0.1

    embed_table = rng.standard_normal((vocab + 2, hidden)).astype(np.float32) * 0.1

    class _MockReader:
        def read_f32(self, key: str) -> np.ndarray:
            return small_1d[key]

        def read_bf16_rows_f32(self, key: str, row_ids: list[int]) -> np.ndarray:
            assert key == "language_model.model.embed_tokens.weight"
            return np.stack([embed_table[r % len(embed_table)] for r in row_ids], axis=0).astype(np.float32)

    class _MockFastBridge:
        def linear_f32(self, x: np.ndarray, _reader: Any, prefix: str) -> np.ndarray:
            return (x @ weights[prefix].T).astype(np.float32)

    # 新事前確保連続 KV 版 drafter を初期容量 16 (倍増テスト用)・sliding_window=20 で構築
    drafter = object.__new__(dspark_bridge.OfficialDSparkDrafter)
    drafter.reader = _MockReader()  # type: ignore[assignment]
    drafter.fast = _MockFastBridge()  # type: ignore[assignment]
    drafter.block_size = block_size
    drafter.mask_token_id = vocab
    drafter.sample_from_anchor = True
    drafter.n_layers = n_layers
    drafter.hidden_size = hidden
    drafter.n_q_heads = n_q_heads
    drafter.n_kv_heads = n_kv_heads
    drafter.head_dim = head_dim
    drafter.gqa_ratio = gqa_ratio
    drafter.rms_eps = 1e-5
    drafter.rope_theta = 10000.0
    drafter.sliding_window = 20
    drafter.kv_cap = 16
    drafter.kv_len = 0
    drafter.kv_k_buf = [np.empty((16, n_kv_heads, head_dim), dtype=np.float32) for _ in range(n_layers)]
    drafter.kv_v_buf = [np.empty((16, n_kv_heads, head_dim), dtype=np.float32) for _ in range(n_layers)]
    drafter.kv_pos_buf = np.empty((16,), dtype=np.int32)
    drafter.hidden_norm_w = small_1d["hidden_norm.weight"]
    drafter.final_norm_w = small_1d["norm.weight"]
    drafter._layer_in_norm_w = [small_1d[f"layers.{il}.input_layernorm.weight"] for il in range(n_layers)]
    drafter._layer_q_norm_w = [small_1d[f"layers.{il}.self_attn.q_norm.weight"][None, None, :] for il in range(n_layers)]
    drafter._layer_k_norm_w = [small_1d[f"layers.{il}.self_attn.k_norm.weight"][None, None, :] for il in range(n_layers)]
    drafter._layer_post_norm_w = [small_1d[f"layers.{il}.post_attention_layernorm.weight"] for il in range(n_layers)]

    # 旧 Python list 参照実装 (np.stack + np.concatenate + np.repeat) を並走比較
    ref_kv_k: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    ref_kv_v: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    ref_pos: list[int] = []

    def _ref_inject(aux_f32: np.ndarray, pos_start: int) -> None:
        n_t = aux_f32.shape[0]
        pos = np.arange(pos_start, pos_start + n_t, dtype=np.int32)
        inp = infer_proto.rms_norm((aux_f32 @ weights["fc"].T).astype(np.float32), small_1d["hidden_norm.weight"], eps=1e-5)
        for il in range(n_layers):
            sp = f"layers.{il}.self_attn"
            kc = (inp @ weights[f"{sp}.k_proj"].T).astype(np.float32).reshape(n_t, n_kv_heads, head_dim)
            vc = (inp @ weights[f"{sp}.v_proj"].T).astype(np.float32).reshape(n_t, n_kv_heads, head_dim)
            kc = infer_proto.rms_norm(kc, small_1d[f"{sp}.k_norm.weight"][None, None, :], eps=1e-5)
            kc = dspark_bridge.apply_neox_rope(kc, pos, theta=10000.0)
            for i in range(n_t):
                ref_kv_k[il].append(kc[i])
                ref_kv_v[il].append(vc[i])
        ref_pos.extend(int(p) for p in pos.tolist())

    def _ref_backbone(anchor_id: int, pos0: int, causal: bool) -> tuple[np.ndarray, np.ndarray, int]:
        blk_tokens = [anchor_id] + [vocab] * (block_size - 1)
        blk_pos = np.arange(pos0, pos0 + block_size, dtype=np.int32)
        h = drafter.reader.read_bf16_rows_f32("language_model.model.embed_tokens.weight", blk_tokens)
        min_pos = max(0, pos0 - drafter.sliding_window)
        ctx_idx = [i for i, p in enumerate(ref_pos) if p >= min_pos]
        n_ctx = len(ctx_idx)
        kq_scale = 1.0 / math.sqrt(float(head_dim))
        for il in range(n_layers):
            lp = f"layers.{il}"
            sp = f"{lp}.self_attn"
            xn = infer_proto.rms_norm(h, small_1d[f"{lp}.input_layernorm.weight"], eps=1e-5)
            q = (xn @ weights[f"{sp}.q_proj"].T).astype(np.float32).reshape(block_size, n_q_heads, head_dim)
            kb = (xn @ weights[f"{sp}.k_proj"].T).astype(np.float32).reshape(block_size, n_kv_heads, head_dim)
            vb = (xn @ weights[f"{sp}.v_proj"].T).astype(np.float32).reshape(block_size, n_kv_heads, head_dim)
            q = infer_proto.rms_norm(q, small_1d[f"{sp}.q_norm.weight"][None, None, :], eps=1e-5)
            kb = infer_proto.rms_norm(kb, small_1d[f"{sp}.k_norm.weight"][None, None, :], eps=1e-5)
            q = dspark_bridge.apply_neox_rope(q, blk_pos, theta=10000.0)
            kb = dspark_bridge.apply_neox_rope(kb, blk_pos, theta=10000.0)
            if n_ctx > 0:
                k_all = np.concatenate([np.stack([ref_kv_k[il][i] for i in ctx_idx], axis=0), kb], axis=0)
                v_all = np.concatenate([np.stack([ref_kv_v[il][i] for i in ctx_idx], axis=0), vb], axis=0)
            else:
                k_all, v_all = kb, vb
            k_rep = np.repeat(k_all, gqa_ratio, axis=1)
            v_rep = np.repeat(v_all, gqa_ratio, axis=1)
            scores = np.matmul(q.transpose(1, 0, 2), k_rep.transpose(1, 2, 0)) * kq_scale
            if causal:
                scores[:, :, n_ctx:] += np.triu(np.full((block_size, block_size), -1e9, dtype=np.float32), k=1)[None, :, :]
            scores = scores - np.max(scores, axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs /= np.sum(probs, axis=-1, keepdims=True)
            attn_out = np.matmul(probs, v_rep.transpose(1, 0, 2)).transpose(1, 0, 2).reshape(block_size, n_q_heads * head_dim)
            h = h + (attn_out @ weights[f"{sp}.o_proj"].T).astype(np.float32)
            fn = infer_proto.rms_norm(h, small_1d[f"{lp}.post_attention_layernorm.weight"], eps=1e-5)
            h = h + ((infer_proto.silu((fn @ weights[f"{lp}.mlp.gate_proj"].T).astype(np.float32)) * (fn @ weights[f"{lp}.mlp.up_proj"].T).astype(np.float32)) @ weights[f"{lp}.mlp.down_proj"].T).astype(np.float32)
        te = infer_proto.rms_norm(h, small_1d["norm.weight"], eps=1e-5)
        bl = (te @ weights["language_model.lm_head"].T).astype(np.float32)
        return te, bl, n_ctx

    # 1) 40 トークン注入 -> 容量 16 -> 32 -> 64 へ自動倍増リサイズ
    aux1 = rng.standard_normal((24, aux_in)).astype(np.float32) * 0.1
    aux2 = rng.standard_normal((16, aux_in)).astype(np.float32) * 0.1
    drafter.inject_target_aux_hidden(aux1, pos_start=0)
    drafter.inject_target_aux_hidden(aux2, pos_start=24)
    _ref_inject(aux1, 0)
    _ref_inject(aux2, 24)
    assert drafter.kv_len == 40 and drafter.kv_cap >= 64 and drafter.kv_positions == ref_pos

    # 2) O(1) rollback_kv(25) -> 再注入 10 トークン (kv_len=35, sliding_window=20 で窓切り詰め発動!)
    drafter.rollback_kv(25)
    ref_pos = ref_pos[:25]
    for il in range(n_layers):
        ref_kv_k[il] = ref_kv_k[il][:25]
        ref_kv_v[il] = ref_kv_v[il][:25]
    assert drafter.kv_len == 25 and drafter.kv_positions == ref_pos

    aux3 = rng.standard_normal((10, aux_in)).astype(np.float32) * 0.1
    drafter.inject_target_aux_hidden(aux3, pos_start=25)
    _ref_inject(aux3, 25)
    assert drafter.kv_len == 35 and drafter.kv_positions == ref_pos

    # 3) causal_in_block=False / True 両方で新 KV 実装 vs 旧 np.stack+np.repeat が 100% ビット同一!
    for causal in (False, True):
        te_new, bl_new, nctx_new = drafter._run_backbone_base_logits(7, pos0=35, global_reader=drafter.reader, causal_in_block=causal)
        te_ref, bl_ref, nctx_ref = _ref_backbone(7, pos0=35, causal=causal)
        assert nctx_new == nctx_ref == 20, f"Sliding window n_ctx mismatch: {nctx_new} vs {nctx_ref}"
        # スクラッチ領域書き込み後に kv_len が汚染されていないこと!
        assert drafter.kv_len == 35
        bit_diffs_te = int(np.count_nonzero(te_new.view(np.uint32) != te_ref.view(np.uint32)))
        bit_diffs_bl = int(np.count_nonzero(bl_new.view(np.uint32) != bl_ref.view(np.uint32)))
        assert bit_diffs_te == 0 and bit_diffs_bl == 0, (
            f"Expected 0 bit diffs (causal={causal}), got te={bit_diffs_te}, bl={bit_diffs_bl}, "
            f"max_diff={float(np.max(np.abs(bl_new - bl_ref))):.3e}"
        )

    # 4) reset_kv O(1) -> 空コンテキスト (n_ctx=0) もビット同一
    drafter.reset_kv()
    ref_pos.clear()
    for il in range(n_layers):
        ref_kv_k[il].clear()
        ref_kv_v[il].clear()
    assert drafter.kv_len == 0 and drafter.kv_positions == []
    te0, bl0, n0 = drafter._run_backbone_base_logits(3, pos0=0, global_reader=drafter.reader, causal_in_block=False)
    te0_r, bl0_r, n0_r = _ref_backbone(3, pos0=0, causal=False)
    assert n0 == n0_r == 0 and np.array_equal(te0.view(np.uint32), te0_r.view(np.uint32))
    assert np.array_equal(bl0.view(np.uint32), bl0_r.view(np.uint32))
    print("[TEST 5] PASS (OfficialDSparkDrafter pre-allocated KV + broadcast GQA: 0 bit diffs vs np.stack/np.repeat)", flush=True)


def test_hot_experts_snapshot_and_startup_prewarm() -> None:
    """Test 6 (Wave V6 Move #1): ホットエキスパート原子保存 -> 再読込 -> 10-GPU 並列プレウォーム + LRU 90% 上限 + /health。"""
    # 6A) LRU 90% 上限計算: requested=120, sq2_cap=9200 -> 9200*0.90/92 = 90
    assert nozo_srv.compute_effective_prewarm_cap_per_layer(120, 9200) == 90
    assert nozo_srv.compute_effective_prewarm_cap_per_layer(60, 9200) == 60
    assert nozo_srv.compute_effective_prewarm_cap_per_layer(120, 0) == 0
    assert nozo_srv.compute_effective_prewarm_cap_per_layer(0, 11520) == 0

    class _MockMoeForPrewarm:
        def __init__(self, sq2_cap: int = 9200) -> None:
            self.sq2_cap = sq2_cap
            self.hot_by_layer: dict[int, set[int]] = {
                1: set(range(10, 160)),   # 150 experts (> cap 90 -> must truncate to 90!)
                2: {3, 7, 15},            # 3 experts -> T=1, K=8 padded with 15
                92: set(range(200, 220)), # 20 experts -> T=3, K=8
            }
            self.forward_calls: list[dict[str, Any]] = []

        def get_layer_hot_bitmap(self, layer_idx: int) -> np.ndarray:
            bm = np.zeros(kNumExperts, dtype=np.bool_)
            for e in self.hot_by_layer.get(int(layer_idx), set()):
                bm[e] = True
            return bm

        def get_lru_summary(self) -> dict[str, Any]:
            return {
                "enabled": True,
                "gpu_count": 10,
                "sq2_total_cap_experts": self.sq2_cap,
                "fine_total_cap_neurons": 0,
                "sq2_hit_pct": 99.1,
                "fine_hit_pct": 0.0,
            }

        def forward_layer(
            self,
            sq2_path: Path,
            fine_path: Path,
            x_lat: np.ndarray,
            exp_ids: np.ndarray,
            route_w: np.ndarray,
            m_active: int,
        ) -> tuple[np.ndarray, dict[str, Any]]:
            assert x_lat.dtype == np.float32 and x_lat.shape[1] == nozo_srv.kMoeLatentDim
            assert exp_ids.dtype == np.int32 and exp_ids.shape[0] == x_lat.shape[0]
            assert exp_ids.shape[1] == nozo_srv.kPrewarmExpertsPerToken
            assert route_w.dtype == np.float32 and route_w.shape == exp_ids.shape
            assert x_lat.shape[0] <= nozo_srv.kPrewarmChunkTokens
            assert int(m_active) == 0
            self.forward_calls.append({
                "sq2_name": sq2_path.name,
                "fine_name": fine_path.name,
                "t_len": int(x_lat.shape[0]),
                "unique_exps": sorted(set(int(v) for v in exp_ids.ravel().tolist())),
                "m_active": int(m_active),
            })
            return np.zeros_like(x_lat), {"sq2_pread_ms": 0.1}

    with tempfile.TemporaryDirectory(prefix="kimi_nozo_snap_") as td:
        snap_path = Path(td) / "nozo_hot_experts.json"
        moe_src = _MockMoeForPrewarm(sq2_cap=9200)
        snap = nozo_srv.collect_hot_experts_snapshot(moe_src)
        assert snap["version"] == 1 and snap["num_layers"] == 92
        assert snap["total_experts"] == 150 + 3 + 20
        assert len(snap["layers"]["1"]) == 150 and snap["layers"]["2"] == [3, 7, 15]

        # 原子保存 (.tmp が残らないこと) & 再読込
        nozo_srv.save_hot_experts_snapshot(snap_path, snap)
        assert snap_path.is_file()
        assert list(Path(td).glob("*.tmp")) == []
        loaded = nozo_srv.load_hot_experts_snapshot(snap_path)
        assert loaded == snap

        # 起動時プレウォーム (KimiNozoEngine._run_startup_prewarm 経由 + /health 確認)
        moe_dst = _MockMoeForPrewarm(sq2_cap=9200)
        runner_mock = type("_R", (), {
            "moe": moe_dst,
            "moe_dir": Path(td) / "moe",
            "resident_spine": True,
            "spine_tp8": False,
            "resident_spine_summary": {"pinned_layers": 93},
            "spine_gpu_indices": [0],
            "nozo_active_experts": 8,
            "nozo_cache_bias": 0.25,
            "nozo_max_cold_experts_per_layer": 1,
            "nozo_cold_anchor_only": True,
            "nozo_cold_score_margin": 0.35,
        })()
        eng = object.__new__(nozo_srv.KimiNozoEngine)
        eng.model_id = nozo_srv.kDefaultModelId
        eng.max_ctx_len = 4096
        eng.started_at = 1765584000.0
        eng.startup_seconds = 12.3
        eng.ready = True
        eng.avatar_bytes = None
        eng.runner = runner_mock
        eng.moe_lru_init_summary = {"sq2_total_cap_experts": 9200}
        eng.hot_experts_snapshot_path = snap_path
        eng.prewarm_max_experts_per_layer = 120  # auto-capped to 90 by 90% rule!
        eng.prewarm_prompts_enabled = False
        eng.prefix_cache_enabled = True
        eng._cached_ctx_ids = []
        eng._cached_last_logits = None
        eng.prewarm_experts = 0
        eng.prewarm_seconds = 0.0
        eng.last_prefix_reused_tokens = 0
        eng.total_prefix_reused_tokens = 0
        eng.total_prefix_cache_hits = 0
        eng.crossword_margin = 1.8
        eng.crossword_min_prob_ratio = 0.12
        eng.adaptive_tree = True
        eng.tree_budget = 16
        eng.default_repetition_penalty = 1.05
        eng.total_requests = 0
        eng.last_tok_per_s = 0.0
        eng.last_elapsed_seconds = 0.0
        eng.last_completion_tokens = 0
        eng.last_lru_sq2_hit_pct = 0.0

        eng._run_startup_prewarm()
        # L1 は 150->90 へ安全キャップ、L2 は 3、L92 は 20 -> 合計 113 エキスパート
        assert eng.prewarm_experts == 90 + 3 + 20, f"Unexpected prewarm_experts={eng.prewarm_experts}"
        assert len(moe_dst.forward_calls) == 3
        assert moe_dst.forward_calls[0]["sq2_name"] == "layer_01_h64sq2.bin"
        assert len(moe_dst.forward_calls[0]["unique_exps"]) == 90 and moe_dst.forward_calls[0]["t_len"] == 12
        assert moe_dst.forward_calls[1]["sq2_name"] == "layer_02_h64sq2.bin"
        assert moe_dst.forward_calls[1]["unique_exps"] == [3, 7, 15] and moe_dst.forward_calls[1]["t_len"] == 1
        assert moe_dst.forward_calls[2]["sq2_name"] == "layer_92_h64sq2.bin"
        assert len(moe_dst.forward_calls[2]["unique_exps"]) == 20 and moe_dst.forward_calls[2]["t_len"] == 3

        health = eng.get_health_dict()
        assert health["moe_lru"]["prewarm_experts"] == 113
        assert health["metrics"]["prewarm_experts"] == 113
        assert health["moe_lru"]["hot_experts_snapshot"] == str(snap_path)
    print("[TEST 6] PASS (Hot-expert atomic snapshot save/load + 10-GPU parallel prewarm + 90% LRU cap + /health)", flush=True)


def test_multiturn_exact_prefix_cache_reuse_and_invalidation() -> None:
    """Test 7 (Wave V6 Move #2): マルチターン厳密接頭辞 KV/KDA/DSpark 再利用・新会話リセット・例外/キャンセル無効化。"""
    tok = _MockByteTokenizer({
        5001: "A".encode("utf-8"),
        5002: "B".encode("utf-8"),
        5003: "C".encode("utf-8"),
        5004: "D".encode("utf-8"),
    })
    vocab_size = 163600

    class _MockMoe:
        def __init__(self) -> None:
            self.hot_ids = {1: {5, 9}}

        def get_lru_summary(self) -> dict[str, Any]:
            return {"enabled": True, "sq2_hit_pct": 99.5, "cum_sq2_hit_pct": 99.5, "sq2_total_cap_experts": 11520}

        def get_layer_hot_bitmap(self, layer_idx: int) -> np.ndarray:
            bm = np.zeros(kNumExperts, dtype=np.bool_)
            for e in self.hot_ids.get(int(layer_idx), set()):
                bm[e] = True
            return bm

    class _MockRunner:
        def __init__(self) -> None:
            self.moe = _MockMoe()
            self._global_reader = None
            self.nozo_active_experts = 8
            self.nozo_cache_bias = 0.25
            self.nozo_max_cold_experts_per_layer = 1
            self.nozo_cold_anchor_only = True
            self.nozo_cold_score_margin = 0.35
            self.reset_calls: list[Any] = []
            self.prefill_chunks: list[list[int]] = []
            self.ctx_tokens: list[int] = []
            self.next_prefill_top1: int = ord("A")
            self.next_verify_winner_toks: list[int] = [ord("A"), ord("B")]
            self.next_verify_bonus: int = nozo_srv.kKimiCloseTagTokenId
            self.fail_on_verify = False

        def reset_cache(self, decay_moe_shift: int | None = None) -> None:
            self.reset_calls.append(decay_moe_shift)
            self.ctx_tokens.clear()

        def forward_step(
            self,
            token_ids: list[int],
            _layers: list[int],
            *,
            aux_layer_ids: tuple[int, ...] = (),
            tree_plan: Any = None,
            allow_cold_cap: bool | None = None,
            **_kw: Any,
        ) -> dict[str, Any]:
            _ = (aux_layer_ids, allow_cold_cap)
            if tree_plan is not None:
                if self.fail_on_verify:
                    raise RuntimeError("simulated GPU verify failure")
                # ツリー検証モック: node 0 -> node 1 の経路を厳密貪欲採択させ、bonus_tok を返す
                tids = tree_plan["token_ids"]
                n_nodes = len(tids)
                logits = np.full((n_nodes, vocab_size), -10.0, dtype=np.float32)
                for i in range(n_nodes - 1):
                    logits[i, tids[i + 1]] = 10.0
                logits[n_nodes - 1, self.next_verify_bonus] = 10.0
                self._pending_tree_tids = list(tids)
                return {"logits": logits}
            # 増分プリフィル
            self.prefill_chunks.append(list(token_ids))
            self.ctx_tokens.extend(int(t) for t in token_ids)
            logits = np.full((1, vocab_size), -10.0, dtype=np.float32)
            logits[0, self.next_prefill_top1] = 10.0
            return {"logits": logits}

        def copy_aux_hidden_host(self, _tok_index: int) -> np.ndarray:
            return np.zeros((5, 8), dtype=np.float32)

        def commit_tree_path(self, winner_nodes: list[int], new_anchor_token_id: int = -1) -> None:
            _ = new_anchor_token_id
            for w in winner_nodes:
                self.ctx_tokens.append(int(self._pending_tree_tids[w]))

    class _MockDrafter:
        def __init__(self) -> None:
            self.reset_calls = 0
            self.injected_ranges: list[tuple[int, int]] = []
            self.kv_len = 0
            self.next_draft_tail: list[int] = [ord("B")]

        def reset_kv(self) -> None:
            self.reset_calls += 1
            self.kv_len = 0

        def inject_target_aux_hidden(self, chunk_aux: np.ndarray, pos_start: int) -> float:
            n_t = int(chunk_aux.shape[0])
            assert int(pos_start) == self.kv_len, f"DSpark pos_start mismatch: got {pos_start}, expected {self.kv_len}"
            self.injected_ranges.append((int(pos_start), int(pos_start) + n_t))
            self.kv_len += n_t
            return 0.1

        def draft_adaptive_tree(
            self, anchor_tok: int, *, pos0: int, global_reader: Any, tree_budget: int, temperature: float
        ) -> dict[str, Any]:
            _ = (global_reader, tree_budget, temperature)
            assert int(pos0) == self.kv_len, f"Draft pos0 mismatch: got {pos0}, expected {self.kv_len}"
            tids = [int(anchor_tok)] + list(self.next_draft_tail)
            parents = [-1] + list(range(len(self.next_draft_tail)))
            return {
                "token_ids": tids,
                "parent_idx": parents,
                "node_draft_probs": [1.0] * len(tids),
                "plan": {"token_ids": tids},
            }

    with tempfile.TemporaryDirectory(prefix="kimi_nozo_pc_") as td:
        snap_path = Path(td) / "snap.json"
        runner = _MockRunner()
        drafter = _MockDrafter()

        eng = object.__new__(nozo_srv.KimiNozoEngine)
        eng.model_id = nozo_srv.kDefaultModelId
        eng.max_ctx_len = 4096
        eng.default_max_tokens = 64
        eng.default_repetition_penalty = 1.0
        eng.decay_moe_shift = 1
        eng.adaptive_tree = True
        eng.tree_budget = 8
        eng.p_min = 0.0
        eng.crossword_margin = 0.0
        eng.crossword_min_prob_ratio = 0.0
        eng.crossword_protect_digits = True
        eng.avatar_bytes = None
        eng.avatar_mime = None
        eng.hot_experts_snapshot_path = snap_path
        eng.prewarm_max_experts_per_layer = 120
        eng.prewarm_prompts_enabled = False
        eng.prefix_cache_enabled = True
        eng._cached_ctx_ids = []
        eng._cached_last_logits = None
        eng.prewarm_experts = 0
        eng.prewarm_seconds = 0.0
        eng.last_prefix_reused_tokens = 0
        eng.total_prefix_reused_tokens = 0
        eng.total_prefix_cache_hits = 0
        eng.lock = threading.Lock()
        eng.started_at = 1765584000.0
        eng.startup_seconds = 1.0
        eng.total_requests = 0
        eng.last_tok_per_s = 0.0
        eng.last_elapsed_seconds = 0.0
        eng.last_completion_tokens = 0
        eng.last_lru_sq2_hit_pct = 0.0
        eng.ready = True
        eng.tok = tok
        eng.runner = runner
        eng.drafter = drafter
        eng.avail_layers = list(range(nozo_srv.kNumLayersTotal))
        eng.moe_lru_init_summary = {"sq2_total_cap_experts": 11520}

        # ---- Turn 1: 初回会話 -> フルプリフィル & "AB" 生成後 `<|close|>` 停止 ----
        msgs_t1 = [{"role": "user", "content": "Hello"}]
        prompt_t1 = nozo_srv.encode_kimi_chat_messages(tok, msgs_t1, enable_thinking=False)
        evs_t1 = list(eng.generate_stream(msgs_t1, max_tokens=16, temperature=0.0))
        ans_t1 = "".join(e["delta"] for e in evs_t1)
        assert ans_t1 == "AB", f"Expected 'AB', got {ans_t1!r}"
        assert len(runner.reset_calls) == 1 and drafter.reset_calls == 1
        assert evs_t1[-1]["metrics"]["prefix_reused_tokens"] == 0
        # Turn 1 コミット列 = prompt_t1 + [ord('A'), ord('B')] であり runner & drafter と厳密一致
        expected_cached_t1 = prompt_t1 + [ord("A"), ord("B")]
        assert eng._cached_ctx_ids == expected_cached_t1
        assert runner.ctx_tokens == expected_cached_t1
        assert drafter.kv_len == len(expected_cached_t1)
        # 完了後にスナップショットも原子保存されていること
        assert snap_path.is_file() and json.loads(snap_path.read_text(encoding="utf-8"))["layers"]["1"] == [5, 9]

        # ---- Turn 2: 同一会話の続き -> 厳密接頭辞ヒット! reset_cache 呼ばずサフィックスのみプリフィル ----
        msgs_t2 = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "AB"},
            {"role": "user", "content": "Next?"},
        ]
        prompt_t2 = nozo_srv.encode_kimi_chat_messages(tok, msgs_t2, enable_thinking=False)
        assert prompt_t2[: len(expected_cached_t1)] == expected_cached_t1, (
            "encode_kimi_chat_messages(Turn 2) must strictly start with Turn 1 committed_ids!"
        )
        expected_suffix = prompt_t2[len(expected_cached_t1) :]
        runner.prefill_chunks.clear()
        runner.next_prefill_top1 = ord("C")
        drafter.next_draft_tail = [ord("D")]
        evs_t2 = list(eng.generate_stream(msgs_t2, max_tokens=16, temperature=0.0))
        ans_t2 = "".join(e["delta"] for e in evs_t2)
        assert ans_t2 == "CD", f"Expected 'CD', got {ans_t2!r}"
        # reset_cache / reset_kv が一切増えず、サフィックスのみが厳密にプリフィルされたこと!
        assert len(runner.reset_calls) == 1 and drafter.reset_calls == 1
        assert [t for ch in runner.prefill_chunks for t in ch] == expected_suffix
        assert evs_t2[-1]["metrics"]["prefix_reused_tokens"] == len(expected_cached_t1)
        assert runner.ctx_tokens == prompt_t2 + [ord("C"), ord("D")]
        assert drafter.kv_len == len(prompt_t2) + 2
        assert eng.total_prefix_cache_hits == 1
        assert eng.get_health_dict()["prefix_cache"]["last_reused_tokens"] == len(expected_cached_t1)

        # ---- Turn 3: 全く無関係な新会話 -> 接頭辞不一致 -> reset_cache + フルプリフィル ----
        msgs_new = [{"role": "user", "content": "Brand new topic"}]
        prompt_new = nozo_srv.encode_kimi_chat_messages(tok, msgs_new, enable_thinking=False)
        runner.prefill_chunks.clear()
        runner.next_prefill_top1 = ord("A")
        drafter.next_draft_tail = [ord("B")]
        evs_t3 = list(eng.generate_stream(msgs_new, max_tokens=16, temperature=0.0))
        assert "".join(e["delta"] for e in evs_t3) == "AB"
        assert len(runner.reset_calls) == 2 and drafter.reset_calls == 2
        assert [t for ch in runner.prefill_chunks for t in ch] == prompt_new
        assert evs_t3[-1]["metrics"]["prefix_reused_tokens"] == 0

        # ---- キャンセル時: キャッシュを安全無効化 ----
        cancel_ev = threading.Event()
        cancel_ev.set()
        _ = list(eng.generate_stream(msgs_t2, max_tokens=16, temperature=0.0, cancel_event=cancel_ev))
        assert eng._cached_ctx_ids == []

        # ---- 例外発生時: キャッシュを安全無効化 ----
        runner.fail_on_verify = True
        try:
            _ = list(eng.generate_stream(msgs_t1, max_tokens=16, temperature=0.0))
            raise AssertionError("Expected RuntimeError from simulated GPU verify failure")
        except RuntimeError as exc:
            assert "simulated GPU verify failure" in str(exc)
        assert eng._cached_ctx_ids == []
    print("[TEST 7] PASS (Exact multi-turn prefix KV/KDA/DSpark reuse + new-chat reset + cancel/error invalidation)", flush=True)


def test_wave_v7_integration_wiring() -> None:
    """TEST 8: Wave V7 統合配線 (#1 C++ 93L Loop / #2 TP8 Quant / V7-C DRAM SQ2 + Hybrid Prior / GB10 RDMA) 検証。"""
    import ctypes
    import inspect

    from kimi_v7_neural_scout import DecodeNeuralDriftTracker, NeuralScoutCollector, StatisticalScoutPrior
    from kimi_v7_tp8_loop_bridge import Tp8LoopScoutBuffer

    # 1) CLI 既定値 (全 Wave V7 機能がオプトイン既定 OFF) とオプトイン有効化パースを厳密検証
    ap = nozo_srv.build_arg_parser()
    def_args = ap.parse_args([])
    assert def_args.tp8_spine_quant_profile == "none"
    assert def_args.tp8_c_loop is False
    assert def_args.tp8_c_loop_lib == fast_proto.kDefaultTp8LoopLibPath
    assert def_args.spine_quant_profile == "none"
    assert def_args.gb10_l2_pin_mib == 0
    assert def_args.moe_dram_sq2_slots == 0
    assert def_args.scout_stats_path == ""
    assert def_args.moe_rdma_host == ""
    assert def_args.moe_rdma_port == nozo_srv.kDefaultMoeRdmaPort
    assert def_args.moe_rdma_dev == nozo_srv.kDefaultMoeRdmaDev
    assert def_args.moe_rdma_gid == nozo_srv.kDefaultMoeRdmaGidIndex
    assert def_args.moe_rdma_staging_mib == nozo_srv.kDefaultMoeRdmaStagingMib
    assert def_args.moe_rdma_tcp_only is False

    opt_args = ap.parse_args([
        "--spine-tp8",
        "--tp8-spine-quant-profile", "maxspeed",
        "--tp8-c-loop",
        "--tp8-c-loop-lib", "/tmp/custom_tp8_loop.so",
        "--spine-quant-profile", "balanced",
        "--gb10-l2-pin-mib", "16",
        "--moe-dram-sq2-slots", "4096",
        "--scout-stats-path", "/tmp/scout_stats.json",
        "--moe-rdma-host", "10.0.0.2",
        "--moe-rdma-port", "19900",
        "--moe-rdma-dev", "mlx5_0",
        "--moe-rdma-gid", "1",
        "--moe-rdma-staging-mib", "512",
        "--moe-rdma-tcp-only",
    ])
    assert opt_args.tp8_spine_quant_profile == "maxspeed"
    assert opt_args.tp8_c_loop is True
    assert opt_args.tp8_c_loop_lib == Path("/tmp/custom_tp8_loop.so")
    assert opt_args.spine_quant_profile == "balanced"
    assert opt_args.gb10_l2_pin_mib == 16
    assert opt_args.moe_dram_sq2_slots == 4096
    assert opt_args.scout_stats_path == "/tmp/scout_stats.json"
    assert opt_args.moe_rdma_host == "10.0.0.2"
    assert opt_args.moe_rdma_port == 19900
    assert opt_args.moe_rdma_dev == "mlx5_0"
    assert opt_args.moe_rdma_gid == 1
    assert opt_args.moe_rdma_staging_mib == 512
    assert opt_args.moe_rdma_tcp_only is True

    # 2) 単一 GPU (GB10) 量子化プロファイル変換マッピング
    assert nozo_srv.resolve_single_gpu_spine_quant_flags("none") == {
        "spine_bf16_as_int8": False,
        "spine_mxfp8_as_nvfp4": False,
        "spine_quant_profile": "balanced",
    }
    assert nozo_srv.resolve_single_gpu_spine_quant_flags("option_a") == {
        "spine_bf16_as_int8": True,
        "spine_mxfp8_as_nvfp4": False,
        "spine_quant_profile": "balanced",
    }
    assert nozo_srv.resolve_single_gpu_spine_quant_flags("balanced") == {
        "spine_bf16_as_int8": True,
        "spine_mxfp8_as_nvfp4": True,
        "spine_quant_profile": "balanced",
    }
    assert nozo_srv.resolve_single_gpu_spine_quant_flags("maxspeed") == {
        "spine_bf16_as_int8": True,
        "spine_mxfp8_as_nvfp4": True,
        "spine_quant_profile": "maxspeed",
    }
    try:
        nozo_srv.resolve_single_gpu_spine_quant_flags("invalid_profile")
        raise AssertionError("Expected ValueError for invalid spine_quant_profile")
    except ValueError:
        pass

    # 3) KimiV7FastRunner.__init__ シグネチャと 1-Call C++ 93L Loop 実行・Scout 合流・終了順序を検証
    sig = inspect.signature(fast_proto.KimiV7FastRunner.__init__)
    assert sig.parameters["tp8_spine_quant_profile"].default == "none"
    assert sig.parameters["tp8_c_loop"].default is False
    assert sig.parameters["tp8_c_loop_lib_path"].default is None

    close_order: list[str] = []

    class _FakeScoutLib:
        @staticmethod
        def kimi_tp8_loop_scout_stats_reset(stats_ptr: Any, min_margin: Any, n_exp: Any) -> None:
            st = stats_ptr._obj
            ctypes.memset(ctypes.byref(st), 0, ctypes.sizeof(st))
            st.min_score_margin = float(min_margin.value)
            st.n_experts = int(n_exp.value)

    class _MockCLoop:
        def __init__(self) -> None:
            self.run_calls: list[dict[str, Any]] = []
            self.sync_calls: list[dict[str, Any]] = []
            self.reset_prefetch_calls: int = 0
            self._fake_lib = _FakeScoutLib()

        def create_scout_buffer(self, min_score_margin: float = 0.15) -> Tp8LoopScoutBuffer:
            return Tp8LoopScoutBuffer(self._fake_lib, min_score_margin=min_score_margin)

        def run_step(
            self,
            h_embed: np.ndarray,
            layers: list[int],
            anchor_token_id: int,
            route_cfg: Any,
            *,
            tree_plan: Any = None,
            save_snapshot: bool = False,
            export_dsa_layer: int = -1,
            custom_aux_slots: Any = None,
            run_lm_head: bool = True,
            last_token_only: bool = True,
            scout_buffer: Tp8LoopScoutBuffer | None = None,
            out_h_normed: np.ndarray | None = None,
        ) -> tuple[np.ndarray | None, dict[str, Any]]:
            self.run_calls.append(
                {
                    "n_tok": int(h_embed.shape[0]),
                    "layers": list(layers),
                    "anchor": int(anchor_token_id),
                    "export_dsa": int(export_dsa_layer),
                    "max_cold": int(route_cfg.max_cold_experts),
                    "has_scout": scout_buffer is not None,
                    "run_lm_head": bool(run_lm_head),
                }
            )
            if out_h_normed is not None:
                out_h_normed[:] = 0.25
            if scout_buffer is not None:
                st = scout_buffer.struct
                st.observed_calls = 1
                st.total_mass = 1.0
                st.total_hot_mass = 0.58
                idx = 3 * 896 + 17
                st.layer_mass[idx] = 0.42
                st.layer_hits[idx] = 2
                st.layer_max_margin[idx] = 0.91
            return out_h_normed, {"total_ms": 145.0, "moe_ms": 58.0, "layers_executed": len(layers)}

        def sync_moe_pool(self, moe_pool: Any, *, moe_evict_pagecache: bool = False, spec_prefetch: bool = False) -> None:
            self.sync_calls.append(
                {"moe": moe_pool, "evict": bool(moe_evict_pagecache), "spec": bool(spec_prefetch)}
            )

        def reset_prefetch_history(self) -> None:
            self.reset_prefetch_calls += 1

        def close(self) -> None:
            close_order.append("c_loop")

    class _MockTp8:
        def begin_step(self, *_a: Any, **_k: Any) -> None:
            raise AssertionError("Python TP8 loop must NOT be entered when _tp8_c_loop is active")

        def get_dspark_export(self) -> tuple[dict[str, int], list[int]]:
            return {"kv_generation_id": 7}, [0, 1]

        def reset_cache(self) -> None:
            pass

        def close(self) -> None:
            close_order.append("tp8")

    class _MockDsparkFast:
        def linear_f32(self, x: np.ndarray, _reader: Any, key: str) -> np.ndarray:
            assert key == "language_model.lm_head"
            return np.full((int(x.shape[0]), 64), 1.5, dtype=np.float32)

        def close(self) -> None:
            close_order.append("dspark_fast")

    class _MockGlobalReader:
        def read_bf16_rows_f32(self, _key: str, token_ids: list[int]) -> np.ndarray:
            return np.ones((len(token_ids), fast_proto.kHiddenSize), dtype=np.float32)

        def close(self) -> None:
            close_order.append("global_reader")

    class _MockMoe:
        def __init__(self) -> None:
            self.decay_shifts: list[int] = []

        def decay_lru_freq(self, shift: int) -> None:
            self.decay_shifts.append(int(shift))

        def close(self) -> None:
            close_order.append("moe")

    mock_loop = _MockCLoop()
    mock_tp8 = _MockTp8()
    mock_moe = _MockMoe()
    runner = object.__new__(fast_proto.KimiV7FastRunner)
    runner.tp8 = mock_tp8
    runner.fast = mock_tp8
    runner.dspark_fast = _MockDsparkFast()
    runner._owns_dspark_fast = True
    runner._global_reader = _MockGlobalReader()
    runner._layer_readers = {}
    runner._small_f32_cache = {}
    runner._pinned_layers = set()
    runner.spine_bridges = []
    runner.aux_spine_fast = None
    runner._spine_executor = None
    runner._moe_executor = None
    runner.moe = mock_moe
    runner.spine_tp8 = True
    runner._tp8_c_loop = mock_loop
    runner._tp8_c_loop_scout_buf = None
    runner._tp8_r_logits_buf = np.empty((32, fast_proto.kNumExpertsTotal), dtype=np.float32)
    runner._tp8_x_lat_buf = np.empty((32, fast_proto.kLatentDim), dtype=np.float32)
    runner._tp8_h_normed_buf = np.empty((32, fast_proto.kHiddenSize), dtype=np.float32)
    runner.m_active = 0
    runner.nozo_active_experts = 8
    runner.nozo_cache_bias = 0.25
    runner.nozo_max_cold_experts_per_layer = 1
    runner.nozo_cold_anchor_only = True
    runner.nozo_cold_score_margin = 0.35
    runner.moe_evict_pagecache = True
    runner.spec_prefetch = False
    runner._forward_step_count = 0

    collector = NeuralScoutCollector(min_score_margin=0.2)
    res = runner._forward_step_tp8_chunk(
        [10, 20, 30],
        [0, 1, 2, 3],
        save_snapshot=False,
        compute_logits_all_tokens=False,
        aux_layer_ids=fast_proto.kOfficialDsparkAuxLayerIds,
        m_active_override=None,
        tree_plan=None,
        allow_cold_cap=True,
        return_layer_outputs=False,
        run_lm_head=True,
        neural_scout_collector=collector,
        max_cold_override=0,
    )
    assert len(mock_loop.run_calls) == 1
    assert mock_loop.run_calls[0]["max_cold"] == 0
    assert mock_loop.run_calls[0]["export_dsa"] == 3
    assert res["c_loop_stats"]["layers_executed"] == 4
    assert res["logits"].shape == (1, 64)
    assert abs(collector._layer_mass[3][17] - 0.42) < 1e-6
    assert abs(collector._layer_all_top_mass[3][17] - 0.42) < 1e-6
    assert abs(collector.hot_coverage_pct - 58.0) < 1e-4

    drift = DecodeNeuralDriftTracker()
    _ = runner._forward_step_tp8_chunk(
        [40],
        [0, 1, 2, 3],
        save_snapshot=False,
        compute_logits_all_tokens=False,
        aux_layer_ids=fast_proto.kOfficialDsparkAuxLayerIds,
        m_active_override=None,
        tree_plan=None,
        allow_cold_cap=True,
        return_layer_outputs=False,
        run_lm_head=False,
        neural_scout_collector=drift,
        max_cold_override=0,
    )
    assert (3, 17) in drift._round_seen
    assert abs(drift._mass_sum[(3, 17)] - 0.42) < 1e-6

    assert runner.sync_tp8_c_loop_moe_pool() is True
    assert len(mock_loop.sync_calls) == 1 and mock_loop.sync_calls[0]["moe"] is mock_moe
    runner.reset_cache(decay_moe_shift=1)
    assert mock_loop.reset_prefetch_calls == 1
    assert mock_moe.decay_shifts == [1]

    runner.close()
    assert close_order[0] == "c_loop", f"_tp8_c_loop must close FIRST before moe/tp8, got {close_order}"
    assert close_order.index("c_loop") < close_order.index("moe")
    assert close_order.index("c_loop") < close_order.index("tp8")

    # 4) KimiNozoEngine /health 新フィールド + StatisticalScoutPrior 原子保存 + DRAM SQ2 + RDMA close 検証
    with tempfile.TemporaryDirectory(prefix="kimi_nozo_v7_") as td:
        stat_path = Path(td) / "scout_stats.json"
        prior = StatisticalScoutPrior()
        prior.record_observation([1001, 2002], {1: [(12, 0.7), (34, 0.3)]})

        rdma_disconnected = {"count": 0}

        class _HealthMoe:
            def get_lru_summary(self) -> dict[str, Any]:
                return {"enabled": True, "gpu_count": 10, "sq2_total_cap_experts": 11520, "sq2_hit_pct": 99.1}

            def get_dram_sq2_stats(self) -> dict[str, Any]:
                return {"enabled": True, "cap_experts": 4096, "occupied_experts": 128, "hit_pct": 87.5}

            def get_rdma_stats(self) -> dict[str, Any]:
                return {"connected": True, "host": "10.0.0.2", "port": 19900, "bytes_transferred": 1048576}

            def disconnect_rdma(self) -> None:
                rdma_disconnected["count"] += 1

        class _HealthRunner:
            spine_tp8 = True
            tp8_spine_quant_profile = "maxspeed"
            gb10_l2_pin_mib = 16
            _tp8_c_loop = object()
            resident_spine = True
            resident_spine_summary = {"pinned_layers": 93, "p2p_pairs_enabled": 56}
            spine_gpu_indices = [0, 1, 2, 3, 5, 6, 7, 8]
            nozo_active_experts = 8
            nozo_cache_bias = 0.25
            nozo_max_cold_experts_per_layer = 1
            nozo_cold_anchor_only = True
            nozo_cold_score_margin = 0.35
            moe = _HealthMoe()
            closed = False

            def close(self) -> None:
                self.closed = True

        class _HealthDrafter:
            closed = False

            def close(self) -> None:
                self.closed = True

        eng = object.__new__(nozo_srv.KimiNozoEngine)
        eng.ready = True
        eng.model_id = nozo_srv.kDefaultModelId
        eng.avatar_bytes = None
        eng.max_ctx_len = 4096
        eng.started_at = 1765584000.0
        eng.startup_seconds = 18.5
        eng.runner = _HealthRunner()
        eng.drafter = _HealthDrafter()
        eng.crossword_margin = 1.8
        eng.crossword_min_prob_ratio = 0.12
        eng.adaptive_tree = True
        eng.tree_budget = 16
        eng.default_repetition_penalty = 1.05
        eng.total_requests = 3
        eng.last_tok_per_s = 18.4
        eng.last_elapsed_seconds = 2.1
        eng.last_completion_tokens = 38
        eng.last_lru_sq2_hit_pct = 99.1
        eng.scout_stats_path = stat_path
        eng.scout_stat_prior = prior
        eng._last_saved_stat_updates = 0
        eng.rdma_connected = True

        health = eng.get_health_dict()
        assert health["spine"]["mode"] == "tp8"
        assert health["spine"]["quant_profile"] == "maxspeed"
        assert health["spine"]["c_loop"] is True
        assert health["spine"]["gb10_l2_pin_mib"] == 16
        assert health["moe_lru"]["dram_sq2"]["enabled"] is True
        assert health["moe_lru"]["dram_sq2"]["cap_experts"] == 4096
        assert health["moe_lru"]["rdma"]["connected"] is True
        assert health["neural_scout"]["stat_prior_tokens"] == 2
        assert health["neural_scout"]["stat_prior_updates"] == 1

        eng.close()
        assert stat_path.is_file(), "close() must persist StatisticalScoutPrior atomically"
        reloaded = StatisticalScoutPrior.load_json(stat_path)
        assert reloaded.tracked_token_count == 2 and reloaded.total_updates == 1
        assert rdma_disconnected["count"] == 1 and eng.rdma_connected is False
        assert eng.runner.closed is True and eng.drafter.closed is True

    print("[TEST 8] PASS (Wave V7 wiring: CLI defaults/flags, TP8 C++ 93L loop + scout merge + close order, /health, DRAM SQ2, RDMA, StatPrior)", flush=True)


def test_wave_v73_prefix_cache_with_scout_and_prompt_lookup() -> None:
    """TEST 9 (Wave V7.3 Track 3):
    1) BUG #1 回帰検証: `--neural-scout` ON + `len(suffix_ids) > 16` の実マルチターン会話でも
       `reset_cache` / `reset_kv` を一切呼ばず Phase-0 ゼロリセット先読み + 差分プリフィルで
       接頭辞キャッシュを 100% 保持すること。
    2) `--prompt-lookup` CLI 既定値/有効化 + `validate_tree_budget(2..16)` + `generate_stream` 統合 +
       `/health` & `nozo_metrics` 出力 + `runner._tp8_c_loop.set_neural_link_csr` 防御同期。
    """
    from kimi_v7_neural_link_automaton import NeuralLinkAutomaton
    from kimi_v7_neural_scout import NeuralScoutConfig, StatisticalScoutPrior

    # 1) CLI 既定値 (Prompt Lookup はオプトイン既定 OFF) と --tree-budget 境界検査
    ap = nozo_srv.build_arg_parser()
    def_args = ap.parse_args([])
    assert def_args.prompt_lookup is False
    assert def_args.prompt_lookup_min_draft == nozo_srv.kDefaultPromptLookupMinDraftTokens
    assert def_args.tree_budget == 16

    opt_args = ap.parse_args(["--prompt-lookup", "--prompt-lookup-min-draft", "5", "--tree-budget", "16"])
    assert opt_args.prompt_lookup is True
    assert opt_args.prompt_lookup_min_draft == 5
    assert opt_args.tree_budget == 16

    assert nozo_srv.validate_tree_budget(2) == 2
    assert nozo_srv.validate_tree_budget(16) == 16
    for bad_b in (0, 1, 17, 32):
        try:
            nozo_srv.validate_tree_budget(bad_b)
            raise AssertionError(f"Expected ValueError for tree_budget={bad_b}")
        except ValueError:
            pass

    # 2) マルチターン接頭辞キャッシュ + Neural Scout ON (suffix > 16 tok) + Prompt Lookup + CSR 防御同期
    tok = _MockByteTokenizer({})
    vocab_size = 163600

    class _MockMoeV73:
        has_preload_hot_abi = True

        def __init__(self) -> None:
            self.hot_ids: dict[int, set[int]] = {1: {10}, 2: {20}}
            self.preload_calls: list[tuple[int, list[int]]] = []

        def get_lru_summary(self) -> dict[str, Any]:
            return {"enabled": True, "sq2_hit_pct": 99.0, "cum_sq2_hit_pct": 99.0, "sq2_total_cap_experts": 11520}

        def get_layer_hot_bitmap(self, layer_idx: int) -> np.ndarray:
            bm = np.zeros(kNumExperts, dtype=np.bool_)
            for e in self.hot_ids.get(int(layer_idx), set()):
                bm[e] = True
            return bm

        def preload_hot_experts(
            self, sq2_path: Path, layer_idx: int, exp_ids: list[int], min_admit_freq: int = 2
        ) -> dict[str, Any]:
            _ = (sq2_path, min_admit_freq)
            il = int(layer_idx)
            s = self.hot_ids.setdefault(il, set())
            new_exps = [int(e) for e in exp_ids if int(e) not in s]
            s.update(new_exps)
            if new_exps:
                self.preload_calls.append((il, new_exps))
            return {"loaded_count": len(new_exps), "elapsed_ms": 1.0}

    class _MockCLoopCsr:
        def __init__(self) -> None:
            self.csr_pushes: list[tuple[int, int]] = []

        def set_neural_link_csr(
            self,
            row_ptr: np.ndarray,
            dst_layer: np.ndarray,
            dst_exp: np.ndarray,
            weight_f32: np.ndarray,
        ) -> None:
            _ = (dst_layer, weight_f32)
            self.csr_pushes.append((int(row_ptr.size), int(dst_exp.size)))

    class _MockRunnerV73:
        def __init__(self, moe_dir: Path) -> None:
            self.moe = _MockMoeV73()
            self.moe_dir = moe_dir
            self._global_reader = None
            self._tp8_c_loop = _MockCLoopCsr()
            self.nozo_active_experts = 8
            self.nozo_cache_bias = 0.25
            self.nozo_max_cold_experts_per_layer = 1
            self.nozo_cold_anchor_only = True
            self.nozo_cold_score_margin = 0.35
            self.reset_calls: list[Any] = []
            self.prefill_chunks: list[list[int]] = []
            self.ctx_tokens: list[int] = []
            self.next_prefill_top1: int = ord("A")
            self.next_verify_bonus: int = nozo_srv.kKimiCloseTagTokenId
            self._pending_tree_tids: list[int] = []

        def reset_cache(self, decay_moe_shift: int | None = None) -> None:
            self.reset_calls.append(decay_moe_shift)
            self.ctx_tokens.clear()

        def forward_step(
            self,
            token_ids: list[int],
            _layers: list[int],
            *,
            aux_layer_ids: tuple[int, ...] = (),
            tree_plan: Any = None,
            allow_cold_cap: bool | None = None,
            neural_scout_collector: Any = None,
            **_kw: Any,
        ) -> dict[str, Any]:
            _ = (aux_layer_ids, allow_cold_cap)
            if tree_plan is not None:
                # KisnTreeVerifyPlan (ctypes struct) / dict 両対応
                tids = (
                    [int(tree_plan.token_ids[i]) for i in range(int(tree_plan.n_nodes))]
                    if hasattr(tree_plan, "token_ids")
                    else [int(x) for x in tree_plan["token_ids"]]
                )
                n_nodes = len(tids)
                logits = np.full((n_nodes, vocab_size), -10.0, dtype=np.float32)
                for i in range(n_nodes - 1):
                    logits[i, tids[i + 1]] = 10.0
                logits[n_nodes - 1, self.next_verify_bonus] = 10.0
                self._pending_tree_tids = tids
                return {"logits": logits}

            self.prefill_chunks.append(list(token_ids))
            self.ctx_tokens.extend(int(t) for t in token_ids)
            if neural_scout_collector is not None and hasattr(neural_scout_collector, "observe_layer"):
                # モック層観測 (L1: hot=10, L2: hot=20 -> 100% hot 観測 + 層間リンク学習)
                r_probs = np.zeros((len(token_ids), kNumExperts), dtype=np.float32)
                r_bias = np.zeros((kNumExperts,), dtype=np.float32)
                r_probs[:, 10] = 0.8
                neural_scout_collector.observe_layer(1, r_probs, r_bias, self.moe.get_layer_hot_bitmap(1), 8)
                r_probs2 = np.zeros((len(token_ids), kNumExperts), dtype=np.float32)
                r_probs2[:, 20] = 0.8
                neural_scout_collector.observe_layer(2, r_probs2, r_bias, self.moe.get_layer_hot_bitmap(2), 8)
            logits = np.full((1, vocab_size), -10.0, dtype=np.float32)
            logits[0, self.next_prefill_top1] = 10.0
            return {"logits": logits}

        def copy_aux_hidden_host(self, _tok_index: int) -> np.ndarray:
            return np.zeros((5, 8), dtype=np.float32)

        def commit_tree_path(self, winner_nodes: list[int], new_anchor_token_id: int = -1) -> None:
            _ = new_anchor_token_id
            for w in winner_nodes:
                self.ctx_tokens.append(int(self._pending_tree_tids[w]))

    class _MockDrafterV73:
        def __init__(self) -> None:
            self.reset_calls = 0
            self.kv_len = 0
            self.draft_calls = 0
            self.next_draft_tail: list[int] = [ord("B")]

        def reset_kv(self) -> None:
            self.reset_calls += 1
            self.kv_len = 0

        def inject_target_aux_hidden(self, chunk_aux: np.ndarray, pos_start: int) -> float:
            n_t = int(chunk_aux.shape[0])
            assert int(pos_start) == self.kv_len, f"pos_start={pos_start} != kv_len={self.kv_len}"
            self.kv_len += n_t
            return 0.1

        def draft_adaptive_tree(
            self, anchor_tok: int, *, pos0: int, global_reader: Any, tree_budget: int, temperature: float
        ) -> dict[str, Any]:
            _ = (global_reader, tree_budget, temperature)
            assert int(pos0) == self.kv_len
            self.draft_calls += 1
            tids = [int(anchor_tok)] + list(self.next_draft_tail)
            parents = [-1] + list(range(len(self.next_draft_tail)))
            return {
                "token_ids": tids,
                "parent_idx": parents,
                "node_draft_probs": {},
                "plan": fast_proto.build_tree_verify_plan(tids, parents),
                "source": "dspark_adaptive_tree",
            }

    with tempfile.TemporaryDirectory(prefix="kimi_nozo_v73_") as td:
        moe_dir = Path(td) / "moe"
        moe_dir.mkdir(parents=True, exist_ok=True)
        for il in range(1, 5):
            (moe_dir / f"layer_{il:02d}_h64sq2.bin").write_bytes(b"")

        runner = _MockRunnerV73(moe_dir)
        drafter = _MockDrafterV73()
        stat_prior = StatisticalScoutPrior()
        link_auto = NeuralLinkAutomaton()
        # Turn 2 のサフィックス単語 "Everest" のトークンに対し、未常駐エキスパート (L1: 77) と
        # 層間連鎖 (L1:77 -> L2:88) を事前登録しておく
        stat_prior.record_observation([ord("E"), ord("v"), ord("e")], {1: [(77, 0.9)]})
        link_auto.observe_layer_chain({1: [(77, 0.9)], 2: [(88, 0.9)]})

        eng = object.__new__(nozo_srv.KimiNozoEngine)
        eng.model_id = nozo_srv.kDefaultModelId
        eng.max_ctx_len = 4096
        eng.default_max_tokens = 64
        eng.default_repetition_penalty = 1.0
        eng.decay_moe_shift = 1
        eng.adaptive_tree = True
        eng.tree_budget = 16
        eng.prompt_lookup_enabled = True
        eng.prompt_lookup_min_draft_tokens = 4
        eng.prompt_lookup_drafter = nozo_srv.PromptLookupDrafter(min_draft_tokens=4)
        eng.total_prompt_lookup_hits = 0
        eng.total_prompt_lookup_draft_tokens = 0
        eng.p_min = 0.0
        eng.crossword_margin = 0.0
        eng.crossword_min_prob_ratio = 0.0
        eng.crossword_protect_digits = True
        eng.avatar_bytes = None
        eng.avatar_mime = None
        eng.hot_experts_snapshot_path = None
        eng.prewarm_max_experts_per_layer = 120
        eng.prewarm_prompts_enabled = False
        eng.prefix_cache_enabled = True
        eng.prefill_cold_cap = False
        eng.neural_scout_config = NeuralScoutConfig(enabled=True, max_experts_per_layer=4, max_total_experts=64)
        eng.scout_decode_drift_enabled = False
        eng.scout_stats_path = None
        eng.scout_stat_prior = stat_prior
        eng._last_saved_stat_updates = stat_prior.total_updates
        eng.neural_links_path = None
        eng.neural_link_automaton = link_auto
        eng._last_saved_link_updates = 0
        eng._cached_ctx_ids = []
        eng._cached_last_logits = None
        eng.prewarm_experts = 0
        eng.prewarm_seconds = 0.0
        eng.last_prefix_reused_tokens = 0
        eng.total_prefix_reused_tokens = 0
        eng.total_prefix_cache_hits = 0
        eng.total_scout_runs = 0
        eng.total_scout_short_circuits = 0
        eng.total_scout_preloaded_experts = 0
        eng.last_scout_seconds = 0.0
        eng.last_scout_preload_seconds = 0.0
        eng.last_scout_preloaded_experts = 0
        eng.last_scout_hot_coverage_pct = 0.0
        eng.lock = threading.Lock()
        eng.started_at = 1765584000.0
        eng.startup_seconds = 1.0
        eng.total_requests = 0
        eng.last_tok_per_s = 0.0
        eng.last_elapsed_seconds = 0.0
        eng.last_completion_tokens = 0
        eng.last_lru_sq2_hit_pct = 0.0
        eng.ready = True
        eng.tok = tok
        eng.runner = runner
        eng.drafter = drafter
        eng.avail_layers = [0, 1, 2]
        eng.moe_lru_init_summary = {"sq2_total_cap_experts": 11520}

        # Turn 1: 初回会話 (100% hot のため Scout Phase 1 再利用で完了)
        msgs_t1 = [{"role": "user", "content": "def is_prime(n): return n > 1"}]
        prompt_t1 = nozo_srv.encode_kimi_chat_messages(tok, msgs_t1, enable_thinking=False)
        runner.next_prefill_top1 = ord("d")
        drafter.next_draft_tail = [ord("e"), ord("f")]
        evs_t1 = list(eng.generate_stream(msgs_t1, max_tokens=16, temperature=0.0))
        assert "".join(e["delta"] for e in evs_t1) == "def"
        assert len(runner.reset_calls) == 1 and drafter.reset_calls == 1
        assert len(runner._tp8_c_loop.csr_pushes) >= 1, "Updated neural_link_csr must be defensively pushed to C++ loop"
        cached_t1_len = len(eng._cached_ctx_ids)
        assert cached_t1_len == len(prompt_t1) + 3

        # Turn 2: サフィックス > 16 トークン + Neural Scout ON!
        # かつ末尾が "def " のあと Prompt Lookup が Turn 1 の "def is_prime(n): return n > 1" にヒットするケースも検証!
        msgs_t2 = [
            {"role": "user", "content": "def is_prime(n): return n > 1"},
            {"role": "assistant", "content": "def"},
            {"role": "user", "content": "Explain Mount Everest altitude and repeat: def is_p"},
        ]
        prompt_t2 = nozo_srv.encode_kimi_chat_messages(tok, msgs_t2, enable_thinking=False)
        suffix_t2 = prompt_t2[cached_t1_len:]
        assert len(suffix_t2) > 32, f"Expected multi-turn suffix > 32 tokens, got {len(suffix_t2)}"

        runner.prefill_chunks.clear()
        runner.moe.preload_calls.clear()
        # まず Turn 1 の先頭パターン "def is_" を揃えるようにプリフィル結果の anchor_tok = 'd' -> DSpark 経由で
        # 2 ラウンド目に Prompt Lookup を発火させるのではなく、直接プロンプト末尾に一致する anchor を使って検証:
        # まず Turn 2 のプリフィルが Prefix Cache を 100% 保持し、Phase-0 で L1:77 & L2:88 を先読みすることを確認!
        runner.next_prefill_top1 = ord("O")
        drafter.next_draft_tail = [ord("K")]
        evs_t2 = list(eng.generate_stream(msgs_t2, max_tokens=16, temperature=0.0))
        m_t2 = evs_t2[-1]["metrics"]
        assert "".join(e["delta"] for e in evs_t2) == "OK"
        # BUG #1 修正の核心: reset_cache / reset_kv は一切増えず、サフィックスのみ増分プリフィル!
        assert len(runner.reset_calls) == 1, f"BUG #1 REGRESSION: Turn 2 wiped KV cache! reset_calls={runner.reset_calls}"
        assert drafter.reset_calls == 1, "BUG #1 REGRESSION: Turn 2 wiped DSpark KV!"
        assert [t for ch in runner.prefill_chunks for t in ch] == suffix_t2
        assert m_t2["prefix_reused_tokens"] == cached_t1_len
        assert m_t2["scout_rollback_mode"] == "prefix_cache_zero_reset"
        assert m_t2["scout_stat_preloaded_experts"] == 2, f"Expected L1:77 + L2:88 preloaded, got {m_t2}"
        assert 77 in runner.moe.hot_ids[1] and 88 in runner.moe.hot_ids[2]
        assert eng.total_prefix_cache_hits == 1

        # 3) Prompt Lookup ハイブリッド発火テスト (DSpark 呼出 0 回で 15 トークン一括ドラフト!)
        msgs_pl = [{"role": "user", "content": "repeat: ABCDEFGHIJKLMNOPQRSTUV | copy: ABC"}]
        # 応答開始タグ後に `A`, `B`, `C`, `D` が揃った状態で次ラウンドに Prompt Lookup を発火させるため、
        # `committed_ids` が末尾 `ABCD` で終わるように Turn 3 は 2 ラウンド構成にする
        runner.prefill_chunks.clear()
        runner.next_prefill_top1 = ord("A")
        drafter.next_draft_tail = [ord("B"), ord("C")]
        # 1 ラウンド目: DSpark が [A, B, C] を提案 -> bonus = 'D' -> 2 ラウンド目コンテキスト末尾は "...ABCD"
        # -> Prompt Lookup が "EFGHIJKLMNOPQRS" (15 tok, T=16!) を DSpark 呼出 0 回で提案!
        orig_forward = runner.forward_step
        verify_round_idx = {"n": 0}

        def _forward_two_round(*args: Any, **kwargs: Any) -> dict[str, Any]:
            if kwargs.get("tree_plan") is not None:
                verify_round_idx["n"] += 1
                runner.next_verify_bonus = ord("D") if verify_round_idx["n"] == 1 else nozo_srv.kKimiCloseTagTokenId
            return orig_forward(*args, **kwargs)

        runner.forward_step = _forward_two_round  # type: ignore[method-assign]
        dspark_calls_before = drafter.draft_calls
        evs_pl = list(eng.generate_stream(msgs_pl, max_tokens=32, temperature=0.0))
        m_pl = evs_pl[-1]["metrics"]
        ans_pl = "".join(e["delta"] for e in evs_pl)
        assert ans_pl == "ABCDEFGHIJKLMNOPQRS", f"Unexpected Prompt Lookup answer: {ans_pl!r}"
        # Round 1 のみ DSpark (+1)、Round 2 は Prompt Lookup (+0) で 15 トークン一括採択!
        assert drafter.draft_calls == dspark_calls_before + 1
        assert m_pl["prompt_lookup_hits"] == 1
        assert m_pl["prompt_lookup_draft_tokens"] == 15
        health = eng.get_health_dict()
        assert health["prefix_cache"]["total_hits"] == 1
        assert health["prompt_lookup"]["enabled"] is True
        assert health["prompt_lookup"]["total_hits"] == 1
        assert health["prompt_lookup"]["total_draft_tokens"] == 15

        # 4) 回帰検証: Crossword (margin=1.8, min_prob_ratio=0.18) 有効時でも、Prompt Lookup 由来ドラフトは
        #    `margin=0.0` かつ `min_prob_ratio=0.0` の完全厳密 Top-1 で検証し、オウム返し誤採択を完全阻止すること!
        eng.crossword_margin = 1.8
        eng.crossword_min_prob_ratio = 0.18
        verify_round_idx["n"] = 0

        def _forward_pl_strict_guard(*args: Any, **kwargs: Any) -> dict[str, Any]:
            plan = kwargs.get("tree_plan")
            if plan is not None:
                verify_round_idx["n"] += 1
                if verify_round_idx["n"] == 1:
                    runner.next_verify_bonus = ord("D")
                    return orig_forward(*args, **kwargs)
                # Round 2 は Prompt Lookup が [D, E, F, ...] をドラフト。Target は 'Z' (10.0) を Top-1、
                # オウム返し 'E' は近接ロジット 9.5 (gap=0.5 < 1.8, prob_ratio=0.61 > 0.18) を返す!
                res = orig_forward(*args, **kwargs)
                logits_mat = np.full((int(plan.n_nodes), 163600), -5.0, dtype=np.float32)
                logits_mat[0, ord("Z")] = 10.0
                logits_mat[0, ord("E")] = 9.5
                res["logits"] = logits_mat
                return res
            return orig_forward(*args, **kwargs)

        runner.forward_step = _forward_pl_strict_guard  # type: ignore[method-assign]
        evs_guard = list(eng.generate_stream(msgs_pl, max_tokens=5, temperature=0.0))
        ans_guard = "".join(e["delta"] for e in evs_guard)
        assert ans_guard == "ABCDZ", f"Prompt Lookup echo guard failed (expected 'ABCDZ', got {ans_guard!r})"

    print(
        "[TEST 9] PASS (Wave V7.3: Multi-turn Prefix Cache preserved under Neural Scout >16 tok suffix + "
        "Zero-Reset Phase-0 + Prompt Lookup T=16 hit + strict PL echo guard + CSR sync + /health)",
        flush=True,
    )


def test_wave_v73_part_de_single_pass_prefill_and_typing_preload() -> None:
    """TEST 10 (Wave V7.3 Part D & E):
    1) `--scout-single-pass-prefill` (既定 False) ON 時にコールドプロンプトでも 93 層本プリフィルが
       厳密 1 パスのみ実行され、Phase-0 先読み + BG プリロード + 統計/リンク学習が完結すること。
    2) `--prefill-max-cold-experts` (既定 -1) が `allow_cold_cap=True, max_cold_override=N` として
       `runner.forward_step` へ正確伝播すること。
    3) `POST /v1/nozo/preload` (`fast_phase0_only: true`) が 93 層ドライ GPU パスゼロ・KV/接頭辞
       キャッシュ無破壊で Phase-0 先読みのみ完了すること + WebUI 入力中先読み UI/JS 検証。
    """
    from kimi_v7_neural_link_automaton import NeuralLinkAutomaton
    from kimi_v7_neural_scout import NeuralScoutConfig, StatisticalScoutPrior

    # 1) CLI 既定値と有効化パース
    ap = nozo_srv.build_arg_parser()
    def_args = ap.parse_args([])
    assert def_args.scout_single_pass_prefill is False
    assert def_args.prefill_max_cold_experts == -1

    opt_args = ap.parse_args(["--scout-single-pass-prefill", "--prefill-max-cold-experts", "2"])
    assert opt_args.scout_single_pass_prefill is True
    assert opt_args.prefill_max_cold_experts == 2

    # 2) WebUI HTML に Part E 入力中先読み要素・デバウンス・Abort 処理が揃っていること
    assert 'id="enableTypingPreload" checked' in nozo_srv.kWebUiHtml
    assert "fast_phase0_only: true" in nozo_srv.kWebUiHtml
    assert "kTypingPreloadDebounceMs = 400" in nozo_srv.kWebUiHtml
    assert "cancelTypingPreload()" in nozo_srv.kWebUiHtml

    tok = _MockByteTokenizer({})
    vocab_size = 163600

    class _MockMoeDE:
        has_preload_hot_abi = True

        def __init__(self) -> None:
            self.hot_ids: dict[int, set[int]] = {1: {10}, 2: {20}}

        def get_lru_summary(self) -> dict[str, Any]:
            return {"enabled": True, "sq2_hit_pct": 98.5, "cum_sq2_hit_pct": 98.5, "sq2_total_cap_experts": 11520}

        def get_layer_hot_bitmap(self, layer_idx: int) -> np.ndarray:
            bm = np.zeros(kNumExperts, dtype=np.bool_)
            for e in self.hot_ids.get(int(layer_idx), set()):
                bm[e] = True
            return bm

        def preload_hot_experts(
            self, _sq2_path: Path, layer_idx: int, exp_ids: list[int], min_admit_freq: int = 2
        ) -> dict[str, Any]:
            _ = min_admit_freq
            s = self.hot_ids.setdefault(int(layer_idx), set())
            added = [int(e) for e in exp_ids if int(e) not in s]
            s.update(added)
            return {"loaded_count": len(added), "elapsed_ms": 2.0}

    class _MockCLoopBg:
        def __init__(self) -> None:
            self.bg_toggles: list[bool] = []
            self.flush_calls = 0
            self.csr_pushes = 0

        def set_scout_bg_preload(self, enabled: bool, **_kw: Any) -> None:
            self.bg_toggles.append(bool(enabled))

        def flush_bg_preload(self) -> dict[str, Any]:
            self.flush_calls += 1
            return {"enqueued": 3, "loaded": 2, "flush_wait_ms": 1.5}

        def set_neural_link_csr(self, *_args: Any) -> None:
            self.csr_pushes += 1

    class _MockRunnerDE:
        def __init__(self, moe_dir: Path) -> None:
            self.moe = _MockMoeDE()
            self.moe_dir = moe_dir
            self._global_reader = None
            self._tp8_c_loop = _MockCLoopBg()
            self.nozo_active_experts = 8
            self.nozo_cache_bias = 0.25
            self.nozo_max_cold_experts_per_layer = 1
            self.nozo_cold_anchor_only = True
            self.nozo_cold_score_margin = 0.35
            self.reset_calls: list[Any] = []
            self.prefill_calls: list[dict[str, Any]] = []
            self._pending_tree_tids: list[int] = []

        def reset_cache(self, decay_moe_shift: int | None = None) -> None:
            self.reset_calls.append(decay_moe_shift)

        def forward_step(
            self,
            token_ids: list[int],
            _layers: list[int],
            *,
            aux_layer_ids: tuple[int, ...] = (),
            tree_plan: Any = None,
            allow_cold_cap: bool | None = None,
            max_cold_override: int | None = None,
            neural_scout_collector: Any = None,
            **_kw: Any,
        ) -> dict[str, Any]:
            _ = aux_layer_ids
            if tree_plan is not None:
                tids = [int(tree_plan.token_ids[i]) for i in range(int(tree_plan.n_nodes))]
                logits = np.full((len(tids), vocab_size), -10.0, dtype=np.float32)
                for i in range(len(tids) - 1):
                    logits[i, tids[i + 1]] = 10.0
                logits[len(tids) - 1, nozo_srv.kKimiCloseTagTokenId] = 10.0
                self._pending_tree_tids = tids
                return {"logits": logits}

            self.prefill_calls.append(
                {
                    "n_tok": len(token_ids),
                    "allow_cold_cap": allow_cold_cap,
                    "max_cold_override": max_cold_override,
                    "has_collector": neural_scout_collector is not None,
                }
            )
            if neural_scout_collector is not None and hasattr(neural_scout_collector, "observe_layer"):
                # コールドエキスパート (L1: 55, L2: 66) を観測させても 1-pass で終わることを検証!
                r_bias = np.zeros((kNumExperts,), dtype=np.float32)
                r1 = np.zeros((len(token_ids), kNumExperts), dtype=np.float32)
                r1[:, 55] = 0.9
                neural_scout_collector.observe_layer(1, r1, r_bias, self.moe.get_layer_hot_bitmap(1), 8)
                r2 = np.zeros((len(token_ids), kNumExperts), dtype=np.float32)
                r2[:, 66] = 0.9
                neural_scout_collector.observe_layer(2, r2, r_bias, self.moe.get_layer_hot_bitmap(2), 8)
            logits = np.full((1, vocab_size), -10.0, dtype=np.float32)
            logits[0, ord("Z")] = 10.0
            return {"logits": logits}

        def copy_aux_hidden_host(self, _i: int) -> np.ndarray:
            return np.zeros((5, 8), dtype=np.float32)

        def commit_tree_path(self, _winners: list[int], new_anchor_token_id: int = -1) -> None:
            _ = new_anchor_token_id

    class _MockDrafterDE:
        def __init__(self) -> None:
            self.reset_calls = 0
            self.kv_len = 0

        def reset_kv(self) -> None:
            self.reset_calls += 1
            self.kv_len = 0

        def inject_target_aux_hidden(self, chunk_aux: np.ndarray, pos_start: int) -> float:
            assert int(pos_start) == self.kv_len
            self.kv_len += int(chunk_aux.shape[0])
            return 0.1

        def draft_adaptive_tree(
            self, anchor_tok: int, *, pos0: int, global_reader: Any, tree_budget: int, temperature: float
        ) -> dict[str, Any]:
            _ = (pos0, global_reader, tree_budget, temperature)
            tids = [int(anchor_tok), ord("!")]
            parents = [-1, 0]
            return {
                "token_ids": tids,
                "parent_idx": parents,
                "node_draft_probs": {},
                "plan": fast_proto.build_tree_verify_plan(tids, parents),
                "source": "dspark_adaptive_tree",
            }

    with tempfile.TemporaryDirectory(prefix="kimi_nozo_v73_de_") as td:
        moe_dir = Path(td) / "moe"
        moe_dir.mkdir(parents=True, exist_ok=True)
        for il in range(1, 5):
            (moe_dir / f"layer_{il:02d}_h64sq2.bin").write_bytes(b"")

        runner = _MockRunnerDE(moe_dir)
        drafter = _MockDrafterDE()
        stat_prior = StatisticalScoutPrior()
        link_auto = NeuralLinkAutomaton()
        stat_prior.record_observation([ord("Q"), ord("u"), ord("a")], {1: [(33, 0.9)]})
        link_auto.observe_layer_chain({1: [(33, 0.9)], 2: [(44, 0.9)]})

        eng = object.__new__(nozo_srv.KimiNozoEngine)
        eng.model_id = nozo_srv.kDefaultModelId
        eng.max_ctx_len = 4096
        eng.default_max_tokens = 64
        eng.default_repetition_penalty = 1.0
        eng.decay_moe_shift = 1
        eng.adaptive_tree = True
        eng.tree_budget = 16
        eng.prompt_lookup_enabled = False
        eng.prompt_lookup_min_draft_tokens = 4
        eng.prompt_lookup_drafter = nozo_srv.PromptLookupDrafter(min_draft_tokens=4)
        eng.total_prompt_lookup_hits = 0
        eng.total_prompt_lookup_draft_tokens = 0
        eng.p_min = 0.0
        eng.crossword_margin = 0.0
        eng.crossword_min_prob_ratio = 0.0
        eng.crossword_protect_digits = True
        eng.avatar_bytes = None
        eng.avatar_mime = None
        eng.hot_experts_snapshot_path = None
        eng.prewarm_max_experts_per_layer = 120
        eng.prewarm_prompts_enabled = False
        eng.prefix_cache_enabled = True
        eng.prefill_cold_cap = False
        eng.prefill_max_cold_experts = 2
        eng.scout_single_pass_prefill = True
        eng.neural_scout_config = NeuralScoutConfig(enabled=True, max_experts_per_layer=4, max_total_experts=64)
        eng.scout_decode_drift_enabled = False
        eng.scout_stats_path = None
        eng.scout_stat_prior = stat_prior
        eng._last_saved_stat_updates = stat_prior.total_updates
        eng.neural_links_path = None
        eng.neural_link_automaton = link_auto
        eng._last_saved_link_updates = 0
        eng._cached_ctx_ids = []
        eng._cached_last_logits = None
        eng.prewarm_experts = 0
        eng.prewarm_seconds = 0.0
        eng.last_prefix_reused_tokens = 0
        eng.total_prefix_reused_tokens = 0
        eng.total_prefix_cache_hits = 0
        eng.total_scout_runs = 0
        eng.total_scout_short_circuits = 0
        eng.total_scout_preloaded_experts = 0
        eng.last_scout_seconds = 0.0
        eng.last_scout_preload_seconds = 0.0
        eng.last_scout_preloaded_experts = 0
        eng.last_scout_hot_coverage_pct = 0.0
        eng.lock = threading.Lock()
        eng.started_at = 1765584000.0
        eng.startup_seconds = 1.0
        eng.total_requests = 0
        eng.last_tok_per_s = 0.0
        eng.last_elapsed_seconds = 0.0
        eng.last_completion_tokens = 0
        eng.last_lru_sq2_hit_pct = 0.0
        eng.ready = True
        eng.tok = tok
        eng.runner = runner
        eng.drafter = drafter
        eng.avail_layers = [0, 1, 2]
        eng.moe_lru_init_summary = {"sq2_total_cap_experts": 11520}

        # 3) Part D 検証: コールドプロンプトでも 1-Pass 本プリフィルのみ (2 回目パス・再 reset ゼロ!)
        msgs = [{"role": "user", "content": "Quantum physics"}]
        prompt_ids = nozo_srv.encode_kimi_chat_messages(tok, msgs, enable_thinking=False)
        expected_chunks_1pass = (len(prompt_ids) + nozo_srv.kPrefillChunkMaxTokens - 1) // nozo_srv.kPrefillChunkMaxTokens
        evs = list(eng.generate_stream(msgs, max_tokens=8, temperature=0.0))
        m = evs[-1]["metrics"]
        assert "".join(e["delta"] for e in evs) == "Z!"
        # 厳密 1 パスのみ (2 パス走らないこと!)、かつ --prefill-max-cold-experts=2 が全チャンクへ伝播
        assert len(runner.prefill_calls) == expected_chunks_1pass, (
            f"Expected 1 fused prefill pass ({expected_chunks_1pass} chunks), got {len(runner.prefill_calls)}"
        )
        assert sum(c["n_tok"] for c in runner.prefill_calls) == len(prompt_ids)
        assert all(c["allow_cold_cap"] is True for c in runner.prefill_calls)
        assert all(c["max_cold_override"] == 2 for c in runner.prefill_calls)
        assert all(c["has_collector"] is True for c in runner.prefill_calls)
        assert len(runner.reset_calls) == 1 and drafter.reset_calls == 1
        assert runner._tp8_c_loop.bg_toggles == [True, False]
        assert runner._tp8_c_loop.flush_calls == 1
        assert m["scout_rollback_mode"] == "single_pass_fused_prefill"
        assert m["scout_stat_preloaded_experts"] == 2  # L1:33 + L2:44
        assert 33 in runner.moe.hot_ids[1] and 44 in runner.moe.hot_ids[2]
        # 本プリフィル中に観測された (L1:55 -> L2:66) が直ちに統計/層間リンクへ学習されていること
        assert stat_prior.total_updates >= 2
        assert link_auto.total_observations >= 2

        # 4) Part E 検証: `POST /v1/nozo/preload` (`fast_phase0_only: true`) -> GPU パス 0 回・接頭辞キャッシュ無破壊!
        cached_before = list(eng._cached_ctx_ids)
        assert len(cached_before) > 0
        stat_prior.record_observation([ord("C"), ord("U"), ord("D")], {1: [(91, 0.9)]})
        link_auto.observe_layer_chain({1: [(91, 0.9)], 2: [(92, 0.9)]})

        srv = nozo_srv.create_http_server(eng, host="127.0.0.1", port=0)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            body_bytes = json.dumps(
                {"topic_hint": "CUDA WMMA kernel", "fast_phase0_only": True}
            ).encode("utf-8")
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                conn.request(
                    "POST",
                    "/v1/nozo/preload",
                    body=body_bytes,
                    headers={"Content-Type": "application/json"},
                )
                resp = conn.getresponse()
                raw_resp = resp.read().decode("utf-8")
                assert resp.status == 200, f"Unexpected status={resp.status}, body={raw_resp}"
                p0_json = json.loads(raw_resp)
            finally:
                conn.close()
            assert p0_json["status"] == "ok"
            assert p0_json["fast_phase0_only"] is True
            assert p0_json["scout_seconds"] == 0.0
            assert p0_json["passes_executed"] == 0
            assert p0_json["preloaded_experts"] >= 2  # L1:91 + L2:92 (+ 1-pass で学習済みの L1:55, L2:66)
            assert 91 in runner.moe.hot_ids[1] and 92 in runner.moe.hot_ids[2]
            assert 55 in runner.moe.hot_ids[1] and 66 in runner.moe.hot_ids[2]
            # GPU forward パスも reset_cache も一切増えておらず、接頭辞キャッシュも完全保持!
            assert len(runner.prefill_calls) == expected_chunks_1pass
            assert len(runner.reset_calls) == 1
            assert eng._cached_ctx_ids == cached_before
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=2)

        health = eng.get_health_dict()
        assert health["neural_scout"]["single_pass_prefill"] is True
        assert health["routing_preset"]["prefill_max_cold_experts"] == 2

    print(
        "[TEST 10] PASS (Wave V7.3 Part D+E: 1-Pass Fused Prefill + prefill_max_cold_experts + "
        "POST /v1/nozo/preload fast_phase0_only + WebUI typing preload)",
        flush=True,
    )


def main() -> int:
    for p in (
        kScriptDir / "kimi_v7_fast_proto.py",
        kScriptDir / "kimi_v7_dspark_bridge.py",
        kScriptDir / "kimi_v7_prompt_lookup.py",
        kScriptDir / "kimi_nozo_server.py",
        Path(__file__).resolve(),
    ):
        py_compile.compile(str(p), doraise=True)
    print(
        "[PY-COMPILE] PASS (kimi_v7_fast_proto, kimi_v7_dspark_bridge, kimi_v7_prompt_lookup, "
        "kimi_nozo_server, test_kimi_nozo_server_cpu)",
        flush=True,
    )

    test_anchor_only_score_gated_cold_and_decay()
    test_encode_kimi_chat_messages_gguf_official()
    test_utf8_stream_decoder_thinking_parser_and_rep_penalty()
    test_http_server_integration_and_avatar_and_cli()
    test_dspark_preallocated_kv_bit_exact_parity()
    test_hot_experts_snapshot_and_startup_prewarm()
    test_multiturn_exact_prefix_cache_reuse_and_invalidation()
    test_wave_v7_integration_wiring()
    test_wave_v73_prefix_cache_with_scout_and_prompt_lookup()
    test_wave_v73_part_de_single_pass_prefill_and_typing_preload()
    print("[ALL PASS] Kimi-Nozo Official Template, Server, Prewarm, Prefix Cache & Wave V7.3 Gate-1 CPU suite (10/10 + py_compile)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
