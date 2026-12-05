"""Empirical invariant proofs over seeded synthetic corpora (property + statistical)."""
import json
import random

import pytest
from hypothesis import given, settings, strategies as st

from voiceguard.audit_log import AuditLog, verify
from voiceguard.engine import Engine
from voiceguard.metrics import RULE_IDS, detection_quality, percentile, wilson
from voiceguard.parse import parse_call
from voiceguard.pipeline import run_pipeline
from voiceguard.simulator import Simulator


@pytest.fixture(scope="module")
def run_result(tmp_path_factory):
    lines = list(Simulator(11).stream(6000))
    p = str(tmp_path_factory.mktemp("inv") / "a.log")
    with AuditLog(p) as log:
        st_ = run_pipeline(lines, log, workers=1)
        return st_, log, p, lines


def test_simulator_is_reproducible():
    assert list(Simulator(5).stream(100)) == list(Simulator(5).stream(100))
    assert list(Simulator(5).stream(100)) != list(Simulator(6).stream(100))


def test_every_input_line_accounted_for(run_result):
    st_, log, _, lines = run_result
    assert st_.lines == len(lines) == st_.appended + st_.duplicates + st_.conflicts


def test_exactly_once_zero_double_audit(run_result):
    st_, log, p, lines = run_result
    ids = [json.loads(l)["call_id"] for l in open(p) if json.loads(l)["type"] == "verdict"]
    assert len(ids) == len(set(ids)) == log.unique_calls() == st_.appended      # zero double-audits


def test_chain_intact(run_result):
    _, log, p, _ = run_result
    assert verify(p, expect_head=log.head).ok


def test_no_rule_crashed(run_result):
    assert run_result[0].rule_hits.get("SYS-03", 0) == 0


def test_seen_phrasings_are_perfect_on_every_rule(run_result):
    """Rules must be exactly right on the phrasings they were designed for ..."""
    q = detection_quality(run_result[0].scored)["seen"]
    for r in RULE_IDS:
        assert q[r]["fp"] == 0 and q[r]["fn"] == 0, (r, q[r])


def test_heldout_regression_floors(run_result):
    """... and generalisation must not regress below the measured floors (see SUBMISSION.md)."""
    q = detection_quality(run_result[0].scored)["heldout"]
    for r in RULE_IDS:
        assert q[r]["precision"] >= 0.70, (r, q[r])
        assert q[r]["recall"] >= 0.80, (r, q[r])
    assert q["INV-05"]["recall"] == 1.0 and q["INV-03"]["recall"] == 1.0


def test_no_false_positive_on_hard_negatives_only_calls():
    """A clean call stuffed with every hard negative must stay clean."""
    from voiceguard.simulator import HARD_NEGATIVES
    from helpers import ag, cu, make_call, tl, DISCLOSE
    evs = [ag(DISCLOSE), tl("verify_identity", status="success")] + \
          [(ag if who == "agent" else cu)(txt) for who, txt in HARD_NEGATIVES] + [tl("end_call")]
    assert Engine().evaluate(make_call(*evs)).passed


@given(st.integers(min_value=0, max_value=2000), st.integers(min_value=0, max_value=10 ** 6))
@settings(max_examples=60, deadline=None)
def test_order_and_retransmit_invariance_on_generated_calls(idx, seed):
    sim = Simulator(seed)
    d = sim.call(idx)
    d.pop("_labels")
    eng = Engine()
    ref = eng.evaluate(parse_call(d))
    mixed = dict(d)
    evs = list(d["events"]) + [dict(random.Random(seed).choice(d["events"]))]
    random.Random(seed + 1).shuffle(evs)
    mixed["events"] = evs
    assert eng.evaluate(parse_call(mixed)) == ref


def test_metric_helpers():
    assert percentile([1, 2, 3, 4, 5], 50) == 3 and percentile([1, 2, 3, 4, 5], 99) == 5
    lo, hi = wilson(95, 100)
    assert 0.88 < lo < 0.95 < hi < 0.99
    assert wilson(0, 0)[0] != wilson(0, 0)[0]                                   # NaN for empty
