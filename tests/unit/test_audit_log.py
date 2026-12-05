import json

import pytest

from voiceguard.audit_log import AuditLog, ChainError, Outcome, verify


def fill(path, n=5):
    with AuditLog(path) as log:
        for i in range(n):
            assert log.append_verdict(f"c{i}", f"h{i}", "rs", [["INV-01", 1, "x"]]) is Outcome.APPENDED
        return log.head


def lines(path):
    return open(path).read().splitlines()


def write(path, ls):
    open(path, "w").write("\n".join(ls) + "\n")


def test_chain_verifies(tmp_path):
    p = str(tmp_path / "a.log")
    head = fill(p)
    rep = verify(p, expect_head=head)
    assert rep.ok and rep.records == 5 and rep.head == head


def test_exactly_once_duplicate_and_conflict(tmp_path):
    with AuditLog(str(tmp_path / "a.log")) as log:
        assert log.append_verdict("c", "h1", "rs", []) is Outcome.APPENDED
        assert log.append_verdict("c", "h1", "rs", []) is Outcome.DUPLICATE
        n = log.records
        assert log.append_verdict("c", "h2", "rs", []) is Outcome.CONFLICT      # recorded once
        assert log.append_verdict("c", "h2", "rs", []) is Outcome.CONFLICT
        assert log.records == n + 1 and log.unique_calls() == 1


def test_exactly_once_survives_restart(tmp_path):
    p = str(tmp_path / "a.log")
    fill(p, 3)
    with AuditLog(p) as log:
        assert log.append_verdict("c1", "h1", "rs", []) is Outcome.DUPLICATE
        assert log.append_verdict("c9", "h9", "rs", []) is Outcome.APPENDED
        assert log.records == 4


def test_single_writer_lock(tmp_path):
    p = str(tmp_path / "a.log")
    with AuditLog(p):
        with pytest.raises(ChainError):
            AuditLog(p)


@pytest.mark.parametrize("mutate", ["edit", "delete_middle", "reorder", "insert", "garbage"])
def test_tamper_detection(tmp_path, mutate):
    p = str(tmp_path / "a.log")
    fill(p)
    ls = lines(p)
    if mutate == "edit":
        rec = json.loads(ls[2])
        rec["violations"] = []                                  # "cover up" a violation
        ls[2] = json.dumps(rec, sort_keys=True, separators=(",", ":"))
    elif mutate == "delete_middle":
        del ls[2]
    elif mutate == "reorder":
        ls[1], ls[2] = ls[2], ls[1]
    elif mutate == "insert":
        ls.insert(2, ls[1])
    else:
        ls[3] = "{not json"
    write(p, ls)
    rep = verify(p)
    assert not rep.ok and rep.error
    with pytest.raises(ChainError):
        AuditLog(p)


def test_tail_truncation_needs_anchor(tmp_path):
    p = str(tmp_path / "a.log")
    head = fill(p)
    write(p, lines(p)[:-1])
    assert verify(p).ok                                         # documented limit of a bare chain ...
    assert not verify(p, expect_head=head).ok                   # ... closed by anchoring the head
