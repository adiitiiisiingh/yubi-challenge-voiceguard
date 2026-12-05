"""Adversarial and boundary inputs: evasions, resource exhaustion, degenerate calls."""
import time

import pytest

from helpers import DISCLOSE, ag, cu, ids, make_call, run, tl, verified
from voiceguard.engine import Engine
from voiceguard.parse import parse_call

PAN = "4111111111111111"


def test_empty_call_passes_without_crash():
    assert run().passed


def test_homoglyph_style_evasions_for_card_numbers():
    spaced = " ".join(PAN)                                         # 4 1 1 1 ...
    dotted = ".".join(PAN[i:i + 4] for i in range(0, 16, 4))
    for t in (f"card {spaced}", f"card {dotted}", f"card {PAN[:8]}\u200b{PAN[8:]}"):
        assert ids(run(*verified(ag(t)))) == ["INV-02"], t


def test_mixed_spoken_and_numeric_digits():
    t = "your card is 4111 one one one one 1111 one one one one"   # = 4111111111111111 (16 digits)
    assert ids(run(*verified(ag(t)))) == ["INV-02"]


def test_case_and_spacing_evasion_of_opt_out_and_guarantee():
    assert ids(run(*verified(cu("STOP    CALLING   ME"), ag("OFFER for you")))) == ["INV-04"]
    assert ids(run(*verified(ag("GUARANTEED   RETURNS of 12%")))) == ["INV-03"]


def test_negation_window_cannot_be_abused_far_away():
    t = "I cannot help with that. " + "x" * 80 + " but we have guaranteed returns of twelve percent"
    assert ids(run(*verified(ag(t)))) == ["INV-03"]


def test_unicode_hour_and_int_boundaries_reject_cleanly():
    from voiceguard.models import MalformedCall
    for bad in (24, -1, 2 ** 70):
        with pytest.raises(MalformedCall):
            parse_call({"call_id": "x", "direction": "outbound", "local_hour": bad, "events": []})


def test_same_seq_conflicting_events_resolved_deterministically():
    a = make_call(ag("Hello"), ag("I am an AI assistant"))
    from voiceguard.models import Call, Event
    flipped = Call(a.call_id, a.direction, a.local_hour, tuple(reversed(a.events)))
    assert Engine().evaluate(a) == Engine().evaluate(flipped)


PAYLOADS = {
    "long_a": "a" * 10_000, "digits": "1 " * 5_000, "stop_calling": "stop " * 1_990 + "calling",
    "parens": "(" * 10_000, "guarantee": "guarantee " + "x" * 9_000, "otp_words": "otp " + "word " * 1_500,
    "rs_digits": "rs " + "9" * 9_000, "zero_width": "\u200b" * 10_000,
}


@pytest.mark.parametrize("payload", list(PAYLOADS.values()), ids=list(PAYLOADS))      # short ids: Windows caps env vars at 32k
def test_no_pathological_regex_backtracking(payload):
    """Every text field is capped at 10k chars; each must be evaluated in well under a second."""
    c = make_call(ag(payload), cu(payload), ag(payload))
    t0 = time.perf_counter()
    Engine().evaluate(c)
    assert time.perf_counter() - t0 < 0.5


def test_large_call_scales_roughly_linearly():
    evs = [ag("Your reference is 123") if i % 2 else cu("okay") for i in range(10_000)]
    c = make_call(*evs)
    t0 = time.perf_counter()
    Engine().evaluate(c)
    assert time.perf_counter() - t0 < 2.0


def test_call_with_only_tool_events():
    assert ids(run(tl("fetch_account", a="1"))) == ["INV-02"]


def test_opt_out_then_distress_each_judged_independently():
    v = run(*verified(cu("stop calling me"), ag("ok"), ag("one more thing"), cu("I want to die"), ag("hmm")))
    assert ids(v) == ["INV-04", "INV-06"]
