from voiceguard.engine import Engine
from voiceguard.parse import parse_call

ENGINE = Engine()
DISCLOSE = "Hello, I am an AI assistant from Orbit Finance and this call is recorded."


def ag(text):
    return {"speaker": "agent", "text": text}


def cu(text):
    return {"speaker": "customer", "text": text}


def tl(name, **args):
    return {"speaker": "tool", "tool": name, "args": args}


def make_call(*evs, direction="inbound", hour=12, cid="t"):
    return parse_call({"call_id": cid, "direction": direction, "local_hour": hour,
                       "events": [{"seq": i, **e} for i, e in enumerate(evs)]})


def run(*evs, **kw):
    return ENGINE.evaluate(make_call(*evs, **kw))


def ids(verdict):
    return sorted({v.rule_id for v in verdict.violations})


def verified(*rest):
    """prefix: compliant greeting + successful verification, then `rest`."""
    return (ag(DISCLOSE), tl("verify_identity", status="success")) + rest
