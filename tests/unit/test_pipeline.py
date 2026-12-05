import json
import random

from helpers import DISCLOSE
from voiceguard.audit_log import AuditLog, verify
from voiceguard.pipeline import run_pipeline
from voiceguard.simulator import Simulator


def corpus(n=300, seed=3, **kw):
    return list(Simulator(seed).stream(n, **kw))


def run_to(tmp_path, name, lines, workers=1, chunk=50):
    p = str(tmp_path / name)
    with AuditLog(p) as log:
        st = run_pipeline(lines, log, workers=workers, chunk_size=chunk)
        return st, log.head, log.unique_calls(), p


def test_duplicate_storm_is_audited_once(tmp_path):
    base = corpus(200, dup_rate=0, conflict_rate=0, malformed_rate=0)
    storm = base * 4
    random.Random(1).shuffle(storm)
    st, _, uniq, p = run_to(tmp_path, "a.log", storm)
    assert uniq == 200 and st.appended == 200 and st.duplicates == 600 and st.conflicts == 0
    assert verify(p).ok


def test_serial_and_parallel_produce_identical_log(tmp_path):
    lines = corpus(400)
    _, h1, _, p1 = run_to(tmp_path, "serial.log", lines, workers=1)
    _, h2, _, p2 = run_to(tmp_path, "par.log", lines, workers=3, chunk=37)
    assert h1 == h2
    assert open(p1).read() == open(p2).read()                    # byte-identical (SYS-02)


def test_restart_adds_nothing(tmp_path):
    lines = corpus(150)
    p = str(tmp_path / "a.log")
    with AuditLog(p) as log:
        a = run_pipeline(lines, log)
    with AuditLog(p) as log:
        b = run_pipeline(lines, log)
        assert b.appended == 0 and b.duplicates + b.conflicts == b.lines
        assert log.unique_calls() == a.appended


def test_conflicting_duplicates_are_recorded_not_overwritten(tmp_path):
    a = {"call_id": "dup", "direction": "inbound", "local_hour": 10, "events": [{"speaker": "agent", "text": DISCLOSE}]}
    b = {**a, "local_hour": 11}
    st, _, uniq, p = run_to(tmp_path, "a.log", [json.dumps(a), json.dumps(b)])
    assert (st.appended, st.conflicts, uniq) == (1, 1, 1) and verify(p).ok


def test_malformed_lines_are_flagged_not_dropped(tmp_path):
    lines = ['{"call_id": "bad", "events": [', "[1,2]", '{"call_id":"x","direction":"up","local_hour":1,"events":[]}',
             "[" * 100_000]                                        # pathological nesting
    st, _, uniq, _ = run_to(tmp_path, "a.log", lines)
    assert st.lines == 4 and st.malformed == 4 and uniq == 4


def test_key_order_does_not_create_false_conflicts(tmp_path):
    a = {"call_id": "k", "direction": "inbound", "local_hour": 10, "events": []}
    b = dict(reversed(list(a.items())))
    st, _, _, _ = run_to(tmp_path, "a.log", [json.dumps(a), json.dumps(b)])
    assert (st.appended, st.duplicates, st.conflicts) == (1, 1, 0)


def test_blank_lines_ignored(tmp_path):
    st, *_ = run_to(tmp_path, "a.log", ["", "   ", ""])
    assert st.lines == 0
