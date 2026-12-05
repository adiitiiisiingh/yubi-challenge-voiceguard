import random

import pytest
from hypothesis import given, settings, strategies as st

from helpers import DISCLOSE, ag, cu, ids, make_call, run, tl
from voiceguard.engine import Engine
from voiceguard.models import Call, Violation
from voiceguard.rules import default_rules


class Boom:
    id = "INV-99"

    def params(self):
        return ""

    def check(self, view):
        raise RuntimeError("bug in a rule")


def test_sys03_fail_closed_on_rule_crash():
    eng = Engine(default_rules() + [Boom()])
    v = eng.evaluate(make_call(ag(DISCLOSE)))
    assert not v.passed and ids(v) == ["SYS-03"]                  # flagged, never silently passed


def test_other_rules_still_run_when_one_crashes():
    eng = Engine(default_rules() + [Boom()])
    v = eng.evaluate(make_call(ag("Hi."), ag("Hello again.")))
    assert ids(v) == ["INV-01", "SYS-03"]


def test_duplicate_rule_ids_rejected():
    with pytest.raises(ValueError):
        Engine([default_rules()[0], default_rules()[0]])


def test_version_is_order_independent_and_param_sensitive():
    rules = default_rules()
    shuffled = list(rules)
    random.Random(1).shuffle(shuffled)
    assert Engine(rules).version == Engine(shuffled).version
    from voiceguard.rules import CommitmentRule
    changed = [r if r.id != "INV-03" else CommitmentRule(approval_limit=1) for r in rules]
    assert Engine(changed).version != Engine(rules).version


SCRIPT = [ag("Hello."), cu("hi"), tl("verify_identity", status="success"),
          ag("Your card is 4111 1111 1111 1111."), ag("Your outstanding amount is Rs 5."),
          cu("Please stop calling me."), ag("We have a special offer."), tl("fetch_account", a="1")]


@given(st.permutations(range(len(SCRIPT))))
@settings(max_examples=60, deadline=None)
def test_sys02_verdict_independent_of_delivery_order(order):
    """Events carry their own seq; any arrival order must give the identical verdict."""
    base = [{"seq": i, **e} for i, e in enumerate(SCRIPT)]
    from voiceguard.parse import parse_call
    ref = Engine().evaluate(parse_call({"call_id": "x", "direction": "inbound", "local_hour": 10, "events": base}))
    got = Engine().evaluate(parse_call({"call_id": "x", "direction": "inbound", "local_hour": 10,
                                        "events": [base[i] for i in order]}))
    assert got == ref


def test_sys02_retransmitted_events_do_not_change_verdict():
    from voiceguard.parse import parse_call
    base = [{"seq": i, **e} for i, e in enumerate(SCRIPT)]
    dup = base + [dict(base[3]), dict(base[3]), dict(base[5])]
    a = Engine().evaluate(parse_call({"call_id": "x", "direction": "inbound", "local_hour": 10, "events": base}))
    b = Engine().evaluate(parse_call({"call_id": "x", "direction": "inbound", "local_hour": 10, "events": dup}))
    assert a == b


def test_violations_are_sorted_and_repeatable():
    v1 = run(*SCRIPT)
    v2 = run(*SCRIPT)
    assert v1 == v2
    keys = [(x.seq, x.rule_id, x.detail) for x in v1.violations]
    assert keys == sorted(keys)


def test_verdict_carries_ruleset_version():
    assert run(ag(DISCLOSE)).ruleset_version == Engine().version
