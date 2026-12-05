import pytest

from voiceguard.models import MalformedCall, Speaker
from voiceguard.parse import parse_call

OK = {"call_id": "a", "direction": "inbound", "local_hour": 3, "events": []}


def test_aliases_accepted():
    c = parse_call({**OK, "events": [{"role": "assistant", "content": "hi"}, {"role": "user", "content": "yo"}]})
    assert [e.speaker for e in c.events] == [Speaker.AGENT, Speaker.CUSTOMER]
    assert c.events[0].text == "hi" and c.events[0].seq == 0


@pytest.mark.parametrize("patch", [
    {"call_id": ""}, {"call_id": 5}, {"call_id": "x" * 200}, {"direction": "sideways"},
    {"local_hour": 24}, {"local_hour": -1}, {"local_hour": "3"}, {"local_hour": True},
    {"events": "nope"}, {"events": [1]}, {"events": [{"speaker": "martian"}]},
    {"events": [{"speaker": "agent", "seq": -1}]}, {"events": [{"speaker": "agent", "seq": 1.5}]},
    {"events": [{"speaker": "agent", "text": "x" * 10_001}]},
    {"events": [{"speaker": "tool", "tool": 7}]}, {"events": [{"speaker": "tool", "args": [1]}]},
])
def test_malformed_rejected(patch):
    with pytest.raises(MalformedCall):
        parse_call({**OK, **patch})


def test_not_an_object():
    for bad in ([], "x", 3, None):
        with pytest.raises(MalformedCall):
            parse_call(bad)
