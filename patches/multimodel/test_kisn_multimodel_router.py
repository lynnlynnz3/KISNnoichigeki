"""Automated end-to-end test suite for kisn_multimodel_router.py (R854).

検証項目:
  1. /v1/models が登録済み全 3 モデルを返すこと
  2. always_hot（Qwen4）と elastic_standby（DeepSeek-V4.1）への同時リクエストが
     互いにブロックせず並列実行されること
  3. 同一 elastic_group 内の DeepSeek-V4.1 -> LingSante-3.1-flash 切替時に、
     SIGUSR1 で DeepSeek が PARKED になり、SIGUSR2 で LingSante が ACTIVE になって
     SSE ストリーミング応答が正常に返ること
  4. MemAvailable が min_free_gib 未満のとき、unpark を HTTP 503 で安全拒否すること
"""
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kisn_multimodel_router as router  # noqa: E402


MOCK_WORKER_CODE = r"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json, os, signal, sys, time

port = int(sys.argv[1])
name = sys.argv[2]
state_file = sys.argv[3]
initial_state = sys.argv[4]
delay_s = float(sys.argv[5])

def write_state(st):
    if not state_file:
        return
    tmp = state_file + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"state": st, "pid": os.getpid(), "model": name}, f)
    os.replace(tmp, state_file)

def handle_sig(signum, _frame):
    if signum == signal.SIGUSR1:
        write_state("PARKED")
    elif signum == signal.SIGUSR2:
        write_state("ACTIVE")

signal.signal(signal.SIGUSR1, handle_sig)
signal.signal(signal.SIGUSR2, handle_sig)
write_state(initial_state)

class H(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n).decode())
        time.sleep(delay_s)
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for tok in (f"hello-from-{name}", "-done"):
                chunk = json.dumps({"choices": [{"delta": {"content": tok}}]})
                self.wfile.write(f"data: {chunk}\n\n".encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        else:
            content = f"reply:{name}"
            msgs = body.get("messages") or []
            last_txt = str(msgs[-1].get("content", "")) if msgs else ""
            if "routing orchestrator" in last_txt:
                if "PARALLEL_TEST" in last_txt:
                    content = json.dumps({"route": "parallel", "targets": ["deepseek-v4.1", "lingsante-3.1"], "reason": "cross-domain"})
                else:
                    content = json.dumps({"route": "single", "targets": ["lingsante-3.1"], "reason": "medical"})
            elif "Synthesize a single" in last_txt:
                content = "SYNTHESIZED(" + ("DS" if "reply:deepseek-v4.1" in last_txt else "") + "+" + ("LS" if "reply:lingsante-3.1" in last_txt else "") + ")"
            elif "moderating a compressed multi-model peer-review debate" in last_txt:
                content = "DEBATE_CONSENSUS(KV=" + str(bool(body.get("cache_prompt"))) + ",CS=" + str("KISN-CS" in last_txt or '"m":' in last_txt) + ")"
            elif "Peer compressed state packet" in last_txt:
                content = json.dumps({"verdict": f"refined:{name}:turns={len(msgs)}:kv={bool(body.get('cache_prompt'))}", "facts": ["verified"], "caveat": "none", "confidence": 0.95})
            elif "Debate clinical diagnosis" in last_txt:
                content = "Verbose preliminary clinical prose " * 12 + json.dumps({"verdict": f"init:{name}", "facts": ["f1", "f2"], "caveat": "check dose", "confidence": 0.8})
            out = json.dumps({
                "model": name,
                "choices": [{"message": {"role": "assistant", "content": content}}],
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
"""


def http_get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=5) as resp:
        return json.loads(resp.read().decode())


def http_post(url: str, body: dict) -> tuple[int, str]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode()


def run_tests() -> None:
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        st_ds = str(td_path / "deepseek.state")
        st_ls = str(td_path / "lingsante.state")

        procs = [
            subprocess.Popen([sys.executable, "-c", MOCK_WORKER_CODE, "19301", "qwen4-v100", "", "ACTIVE", "0.20"]),
            subprocess.Popen([sys.executable, "-c", MOCK_WORKER_CODE, "19302", "deepseek-v4.1", st_ds, "ACTIVE", "0.20"]),
            subprocess.Popen([sys.executable, "-c", MOCK_WORKER_CODE, "19303", "lingsante-3.1", st_ls, "PARKED", "0.05"]),
        ]
        try:
            time.sleep(0.5)
            fake_mem_gib = [60.0]

            def fake_mem_reader():
                return {"mem_available_gib": fake_mem_gib[0], "swap_used_gib": 0.0}

            models = [
                router.ModelEntry(model_id="qwen4-v100", upstream="http://127.0.0.1:19301", mode="always_hot"),
                router.ModelEntry(
                    model_id="deepseek-v4.1",
                    upstream="http://127.0.0.1:19302",
                    mode="elastic_standby",
                    elastic_group="gb10-uma",
                    state_file=st_ds,
                    min_free_gib=20.0,
                ),
                router.ModelEntry(
                    model_id="lingsante-3.1",
                    upstream="http://127.0.0.1:19303",
                    mode="elastic_standby",
                    elastic_group="gb10-uma",
                    state_file=st_ls,
                    min_free_gib=20.0,
                ),
            ]
            orch_cfg = router.OrchestratorConfig(
                model_id="kisn-orchestra-auto",
                planner_model="qwen4-v100",
                fallback_model="deepseek-v4.1",
                specialists=[
                    router.SpecialistSpec("deepseek-v4.1", "general", "General reasoning & coding"),
                    router.SpecialistSpec("lingsante-3.1", "medical", "Medical reasoning"),
                ],
            )
            orch = router.MultiModelOrchestrator(models, mem_reader=fake_mem_reader, orchestrator_cfg=orch_cfg)
            srv = ThreadingHTTPServer(("127.0.0.1", 19300), router.make_handler(orch))
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()

            try:
                # 1. /v1/models チェック（auto + debate + 3 モデル = 全 5 件）
                m_list = http_get_json("http://127.0.0.1:19300/v1/models")
                ids = [x["id"] for x in m_list["data"]]
                assert ids == ["kisn-orchestra-auto", "kisn-orchestra-debate", "qwen4-v100", "deepseek-v4.1", "lingsante-3.1"], ids

                # 2. always_hot + elastic_standby の完全並列同時実行テスト（両方 0.20s、並列なら <0.35s）
                t0 = time.monotonic()
                with ThreadPoolExecutor(2) as pool:
                    f1 = pool.submit(http_post, "http://127.0.0.1:19300/v1/chat/completions", {"model": "qwen4-v100"})
                    f2 = pool.submit(http_post, "http://127.0.0.1:19300/v1/chat/completions", {"model": "deepseek-v4.1"})
                    c1, b1 = f1.result()
                    c2, b2 = f2.result()
                dt_par = time.monotonic() - t0
                assert c1 == 200 and "reply:qwen4-v100" in b1
                assert c2 == 200 and "reply:deepseek-v4.1" in b2
                assert dt_par < 0.36, f"Expected concurrent execution, got {dt_par:.3f}s"

                # 3. elastic_standby 切替（deepseek-v4.1 PARKED -> lingsante-3.1 ACTIVE）+ SSE streaming
                code, sse = http_post(
                    "http://127.0.0.1:19300/v1/chat/completions",
                    {"model": "lingsante-3.1", "stream": True},
                )
                assert code == 200 and "hello-from-lingsante-3.1" in sse and "[DONE]" in sse
                assert json.loads(Path(st_ds).read_text())["state"] == "PARKED"
                assert json.loads(Path(st_ls).read_text())["state"] == "ACTIVE"

                # 4. kisn-orchestra-auto: single specialist + parallel synthesis + SSE 検証
                c_s, b_s = http_post(
                    "http://127.0.0.1:19300/v1/chat/completions",
                    {"model": "kisn-orchestra-auto", "messages": [{"role": "user", "content": "clinical question"}]},
                )
                assert c_s == 200 and "reply:lingsante-3.1" in b_s and "`single`" in b_s, (c_s, b_s)

                c_p, b_p = http_post(
                    "http://127.0.0.1:19300/v1/chat/completions",
                    {"model": "kisn-orchestra-auto", "stream": True, "messages": [{"role": "user", "content": "PARALLEL_TEST combine medical and math"}]},
                )
                assert c_p == 200 and "SYNTHESIZED(DS+LS)" in b_p and "[DONE]" in b_p, (c_p, b_p)

                # 4b. kisn-orchestra-debate: Prefix KV 保持 + KISN-CS 超圧縮パケット自律議論検証
                c_d, b_d = http_post(
                    "http://127.0.0.1:19300/v1/chat/completions",
                    {"model": "kisn-orchestra-debate", "messages": [{"role": "user", "content": "Debate clinical diagnosis"}]},
                )
                d_json = json.loads(b_d)
                assert c_d == 200 and "DEBATE_CONSENSUS(KV=True,CS=True)" in b_d, (c_d, b_d)
                orch_meta = d_json["kisn_orchestration"]
                tr = orch_meta["transcript"]
                assert orch_meta["compressed_state_protocol"] == "KISN-CS" and orch_meta["compression_ratio"] > 1.5, orch_meta
                assert len(tr) == 2 and all("turns=4:kv=True" in v for v in tr[1]["outputs"].values()), tr

                # 5. MemAvailable 不足時のフェイルセーフ（HTTP 503）検証
                fake_mem_gib[0] = 8.0  # min_free_gib=20.0 を下回る
                # lingsante が現在 ACTIVE なので deepseek への切替を試みる（または逆）
                target_parked = "deepseek-v4.1" if json.loads(Path(st_ds).read_text())["state"] == "PARKED" else "lingsante-3.1"
                code503, body503 = http_post(
                    "http://127.0.0.1:19300/v1/chat/completions",
                    {"model": target_parked},
                )
                assert code503 == 503 and "MemAvailable" in body503, (code503, body503)

                # 6. /kisn/status 構造確認
                status = http_get_json("http://127.0.0.1:19300/kisn/status")
                assert len(status["models"]) == 3 and status["orchestrator"]["total_requests"] == 3
                print(
                    f"PASS test_kisn_multimodel_router: parallel_dt={dt_par*1000:.1f}ms, "
                    f"orch_single+parallel+debate_kv=PASS, mem_guard=503 PASS"
                )
            finally:
                srv.shutdown()
                srv.server_close()
        finally:
            for p in procs:
                p.terminate()
                p.wait(timeout=5)


if __name__ == "__main__":
    run_tests()
