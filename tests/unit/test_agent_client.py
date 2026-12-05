"""GroqTransport against a local stub HTTP server: real urllib code path, no internet."""
import http.server
import json
import threading
import time

import pytest

from voiceguard.agent.groq_client import AgentConfig, AgentError, GroqTransport

OK = {"choices": [{"message": {"role": "assistant", "content": "hi"}}], "usage": {"prompt_tokens": 1}}


@pytest.fixture
def stub():
    state = {"script": [], "seen": [], "delay": 0.0}

    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            state["seen"].append((self.path, dict(self.headers), json.loads(self.rfile.read(n))))
            if state["delay"]:
                time.sleep(state["delay"])
            status, body, hdrs = state["script"].pop(0) if state["script"] else (200, OK, {})
            raw = body if isinstance(body, bytes) else json.dumps(body).encode()
            try:
                self.send_response(status)
                for k, v in hdrs.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except OSError:                                   # client timed out and hung up (Windows: ConnectionAborted)
                pass

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{srv.server_address[1]}/openai/v1"
    yield state
    srv.shutdown()
    srv.server_close()


def client(stub, **kw):
    slept = []
    kw.setdefault("max_retries", 3)
    t = GroqTransport("sk-test-KEY", stub["url"], timeout=kw.pop("timeout", 5), sleep=slept.append, **kw)
    t.slept = slept
    return t


def test_success_path_headers_and_body(stub):
    t = client(stub)
    assert t({"model": "m", "messages": []}) == OK
    path, headers, body = stub["seen"][0]
    assert path == "/openai/v1/chat/completions" and body["model"] == "m"
    assert headers["Authorization"] == "Bearer sk-test-KEY"
    assert headers["Content-Type"] == "application/json" and "voiceguard" in headers["User-Agent"]


def test_retries_429_honouring_retry_after_then_succeeds(stub):
    stub["script"] = [(429, {"error": {"message": "slow down"}}, {"Retry-After": "2"}), (200, OK, {})]
    t = client(stub)
    assert t({}) == OK and t.slept == [2.0] and len(stub["seen"]) == 2


def test_retries_5xx_with_backoff_then_succeeds(stub):
    stub["script"] = [(500, {}, {}), (503, {}, {}), (200, OK, {})]
    t = client(stub)
    assert t({}) == OK and t.slept == [0.5, 1.0]


def test_retry_after_is_capped(stub):
    stub["script"] = [(429, {}, {"Retry-After": "9999"}), (200, OK, {})]
    t = client(stub)
    t({})
    assert t.slept == [30.0]


def test_retries_exhausted_raises_server(stub):
    stub["script"] = [(500, {"e": 1}, {})] * 5
    t = client(stub, max_retries=1)
    with pytest.raises(AgentError) as e:
        t({})
    assert e.value.kind == "server" and len(stub["seen"]) == 2


def test_auth_errors_are_not_retried(stub):
    stub["script"] = [(401, {"error": {"message": "bad key"}}, {})]
    with pytest.raises(AgentError) as e:
        client(stub)({})
    assert e.value.kind == "auth" and len(stub["seen"]) == 1


@pytest.mark.parametrize("status,body,kind", [
    (400, {"error": {"code": "tool_use_failed", "message": "bad tool call"}}, "tool_use_failed"),
    (404, {"error": {"message": "nope"}}, "model"),
    (400, {"error": {"code": "model_decommissioned", "message": "gone"}}, "model"),
    (400, {"error": {"message": "other"}}, "http"),
])
def test_error_classification(stub, status, body, kind):
    stub["script"] = [(status, body, {})]
    with pytest.raises(AgentError) as e:
        client(stub)({})
    assert e.value.kind == kind and len(stub["seen"]) == 1


def test_non_json_and_non_object_bodies(stub):
    stub["script"] = [(200, b"<html>gateway</html>", {})]
    with pytest.raises(AgentError) as e:
        client(stub)({})
    assert e.value.kind == "bad_response"
    stub["script"] = [(200, b"[1,2]", {})]
    with pytest.raises(AgentError) as e:
        client(stub)({})
    assert e.value.kind == "bad_response"


def test_connection_refused_is_network_error():
    t = GroqTransport("k", "http://127.0.0.1:9/openai/v1", timeout=1, max_retries=1, sleep=lambda s: None)
    with pytest.raises(AgentError) as e:
        t({})
    assert e.value.kind in ("network", "timeout")       # Windows can take >1 s to report a refused connection


def test_timeout_kind(stub):
    stub["delay"] = 0.8
    t = client(stub, timeout=0.2, max_retries=0)
    with pytest.raises(AgentError) as e:
        t({})
    assert e.value.kind == "timeout"


def test_api_key_never_leaks(stub):
    stub["script"] = [(500, {"error": "echoed sk-test-KEY in body"}, {})]
    t = client(stub, max_retries=0)
    with pytest.raises(AgentError) as e:
        t({})
    assert "sk-test-KEY" not in str(e.value) and "sk-test-KEY" not in repr(t)


def test_missing_key_is_an_auth_error():
    with pytest.raises(AgentError) as e:
        GroqTransport("")
    assert e.value.kind == "auth"


def test_config_model_and_reasoning_effort(monkeypatch):
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    cfg = AgentConfig.from_env()
    assert cfg.model == "openai/gpt-oss-120b" and cfg.supports_reasoning_effort()
    monkeypatch.setenv("GROQ_MODEL", "some/other-model")
    cfg = AgentConfig.from_env()
    assert cfg.model == "some/other-model" and not cfg.supports_reasoning_effort()
    assert AgentConfig.from_env("x/y").model == "x/y"
    assert "llama-3.3-70b-versatile" not in AgentConfig().model            # retired by Groq on 2026-08-16
