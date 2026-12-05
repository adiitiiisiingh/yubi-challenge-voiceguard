import json
import os

import pytest

from voiceguard.agent.groq_client import AgentError
from voiceguard.agent.mock import MockTransport
from voiceguard.agent.runner import ReviewParams, run_review
from voiceguard.audit_log import AuditLog, ChainError, Outcome, verify
from voiceguard.cli import main
from voiceguard.pipeline import run_pipeline
from voiceguard.simulator import Simulator


def build(tmp_path, n=700, seed=21, name="a.log"):
    lines = list(Simulator(seed).stream(n))
    inp = tmp_path / "calls.jsonl"
    inp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log = str(tmp_path / name)
    with AuditLog(log) as lg:
        run_pipeline(lines, lg)
    return str(inp), log


def agent_records(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if '"type":"agent"' in l]


# ------------------------------------------------------------------ audit log records
def test_agent_records_exactly_once_and_failures_repeatable(tmp_path):
    p = str(tmp_path / "a.log")
    with AuditLog(p) as log:
        log.append_verdict("c", "h", "rs", [])
        assert log.append_agent("c", "h", {"status": "failed", "error": "timeout"}) is Outcome.APPENDED
        assert log.append_agent("c", "h", {"status": "failed", "error": "timeout"}) is Outcome.APPENDED
        assert not log.agent_done("c")
        assert log.append_agent("c", "h", {"status": "ok", "findings": []}) is Outcome.APPENDED
        assert log.agent_done("c")
        n = log.records
        assert log.append_agent("c", "h", {"status": "ok", "findings": []}) is Outcome.DUPLICATE
        assert log.records == n
        assert log.append_agent("c", "OTHER", {"status": "ok"}) is Outcome.CONFLICT
        with pytest.raises(ValueError):
            log.append_agent("unknown", "h", {"status": "ok"})
        with pytest.raises(ValueError):
            log.append_agent("c", "h", {"status": "ok", "call_id": "evil"})
    with AuditLog(p) as log:                                                # survives restart
        assert log.agent_done("c") and log.known_hash("c") == "h"
        assert log.append_agent("c", "h", {"status": "ok"}) is Outcome.DUPLICATE
    assert verify(p).ok


def test_tampering_with_an_agent_record_is_detected(tmp_path):
    p = str(tmp_path / "a.log")
    with AuditLog(p) as log:
        log.append_verdict("c", "h", "rs", [])
        log.append_agent("c", "h", {"status": "ok", "findings": [["AGT-INV-06", 1, "x"]]})
    lines = open(p).read().splitlines()
    rec = json.loads(lines[1])
    rec["findings"] = []                                                    # hide the agent's finding
    lines[1] = json.dumps(rec, sort_keys=True, separators=(",", ":"))
    open(p, "w").write("\n".join(lines) + "\n")
    assert not verify(p).ok
    with pytest.raises(ChainError):
        AuditLog(p)


# ------------------------------------------------------------------ runner
def test_review_end_to_end_with_mock_model(tmp_path, capsys):
    inp, log = build(tmp_path)
    out = []
    rc = run_review(ReviewParams(input=inp, log=log, cache=str(tmp_path / "c.jsonl"), mock=True, max_calls=300), out=out.append)
    text = "\n".join(out)
    assert rc == 0 and "MOCK" in text and "reviewed ok=" in text
    recs = agent_records(log)
    assert recs and all(r["status"] == "ok" for r in recs)
    assert verify(log).ok
    unique = [r["call_id"] for r in recs]
    assert len(unique) == len(set(unique))                                  # one successful review per call
    assert any(r["findings"] for r in recs)                                 # the agent added something
    assert all(f[0].startswith("AGT-") for r in recs for f in r["findings"])


def test_second_run_is_idempotent(tmp_path):
    inp, log = build(tmp_path)
    kw = dict(input=inp, log=log, cache=str(tmp_path / "c.jsonl"), mock=True, max_calls=40)
    run_review(ReviewParams(**kw), out=lambda s: None)
    first = [(r["call_id"], r["status"]) for r in agent_records(log)]
    assert first and all(st == "ok" for _, st in first)
    out = []
    run_review(ReviewParams(**kw), out=out.append)
    again = agent_records(log)
    assert "already_reviewed=%d" % len(first) in "\n".join(out)              # earlier calls are skipped, not redone
    assert [(r["call_id"], r["status"]) for r in again[:len(first)]] == first
    ids = [r["call_id"] for r in again]
    assert len(ids) == len(set(ids)) and len(ids) > len(first)                # only NEW calls were added


def test_workers_do_not_change_the_log(tmp_path):
    results = []
    for w, sub in ((1, "w1"), (4, "w4")):
        d = tmp_path / sub
        d.mkdir()
        inp, log = build(d)
        run_review(ReviewParams(input=inp, log=log, cache=str(d / "c.jsonl"), mock=True, workers=w, max_calls=250),
                   out=lambda s: None)
        results.append(open(log).read())
    assert results[0] == results[1]


def test_replay_reproduces_findings_without_a_model(tmp_path):
    d1, d2 = tmp_path / "one", tmp_path / "two"
    d1.mkdir(), d2.mkdir()
    inp1, log1 = build(d1)
    cache = str(tmp_path / "shared.jsonl")
    run_review(ReviewParams(input=inp1, log=log1, cache=cache, mock=True, max_calls=250), out=lambda s: None)
    inp2, log2 = build(d2)
    out = []
    rc = run_review(ReviewParams(input=inp2, log=log2, cache=cache, replay=True, max_calls=250), out=out.append)
    assert rc == 0
    a = [(r["call_id"], r["findings"], r["rejected"]) for r in agent_records(log1)]
    b = [(r["call_id"], r["findings"], r["rejected"]) for r in agent_records(log2)]
    assert a == b and a


def test_outage_fails_closed_then_a_later_run_recovers(tmp_path):
    inp, log = build(tmp_path)

    def down(payload):
        raise AgentError("timeout", "network down")

    out = []
    rc = run_review(ReviewParams(input=inp, log=log, cache=None, max_calls=20, workers=2), transport=down, out=out.append)
    assert rc == 1 and "failed(flagged SYS-06" in "\n".join(out)
    recs = agent_records(log)
    assert recs and all(r["status"] == "failed" and r["findings"][0][0] == "SYS-06" for r in recs)
    rc = run_review(ReviewParams(input=inp, log=log, cache=None, max_calls=20, mock=True), out=lambda s: None)
    assert rc == 0
    ok = [r for r in agent_records(log) if r["status"] == "ok"]
    assert ok and len({r["call_id"] for r in ok}) == len(ok)                  # failures never blocked a success
    assert verify(log).ok


def test_dry_run_missing_log_missing_key(tmp_path, monkeypatch):
    inp, log = build(tmp_path, n=200)
    before = open(log).read()
    out = []
    assert run_review(ReviewParams(input=inp, log=log, dry_run=True), out=out.append) == 0
    assert open(log).read() == before and "dry run" in "\n".join(out)
    assert run_review(ReviewParams(input=inp, log=str(tmp_path / "nope.log")), out=out.append) == 2
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    out = []
    assert run_review(ReviewParams(input=inp, log=log), out=out.append) == 2
    assert "GROQ_API_KEY" in out[0] and open(log).read() == before


def test_max_calls_caps_cost(tmp_path):
    inp, log = build(tmp_path)
    run_review(ReviewParams(input=inp, log=log, cache=None, mock=True, max_calls=7), out=lambda s: None)
    assert len(agent_records(log)) <= 7


def test_cli_wiring(tmp_path, capsys, monkeypatch):
    inp, log = build(tmp_path, n=300)
    assert main(["review", inp, "--log", log, "--cache", str(tmp_path / "c.jsonl"), "--mock", "--max-calls", "20"]) == 0
    assert "agent review" in capsys.readouterr().out
    assert main(["agent-check", "--mock"]) == 0 and "OK" in capsys.readouterr().out
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert main(["agent-check"]) == 2
    assert "GROQ_API_KEY" in capsys.readouterr().out

    def broken(payload):
        return {"choices": [{"message": {"role": "assistant", "content": "no tools here"}}]}

    assert main(["agent-check"], transport=broken) == 1 and "FAIL" in capsys.readouterr().out
    assert main(["agent-check"], transport=MockTransport()) == 0


def test_mock_is_labelled_and_never_claims_accuracy(tmp_path):
    inp, log = build(tmp_path)
    out = []
    run_review(ReviewParams(input=inp, log=log, cache=None, mock=True, max_calls=100), out=out.append)
    assert "not a language model" in out[0] and "means nothing for accuracy" in "\n".join(out)
