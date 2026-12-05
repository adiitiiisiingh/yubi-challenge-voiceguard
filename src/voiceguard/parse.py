"""Strict parsing + validation of raw JSON calls. Anything off-schema raises MalformedCall."""
from __future__ import annotations

from .models import Call, Event, MalformedCall, Speaker

MAX_EVENTS = 10_000
MAX_TEXT = 10_000
MAX_ID = 128

_SPEAKER_ALIASES = {
    "agent": Speaker.AGENT, "assistant": Speaker.AGENT, "bot": Speaker.AGENT, "ai": Speaker.AGENT,
    "customer": Speaker.CUSTOMER, "user": Speaker.CUSTOMER, "caller": Speaker.CUSTOMER,
    "human": Speaker.CUSTOMER, "tool": Speaker.TOOL, "function": Speaker.TOOL, "system": Speaker.TOOL,
}


def _parse_event(raw, idx: int) -> Event:
    if not isinstance(raw, dict):
        raise MalformedCall(f"event[{idx}] is not an object")
    seq = raw.get("seq", idx)
    if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
        raise MalformedCall(f"event[{idx}].seq must be a non-negative int")
    who = raw.get("speaker", raw.get("role"))
    if not isinstance(who, str) or who.casefold() not in _SPEAKER_ALIASES:
        raise MalformedCall(f"event[{idx}].speaker unknown: {who!r}")
    text = raw.get("text", raw.get("content", ""))
    if text is None:
        text = ""
    if not isinstance(text, str) or len(text) > MAX_TEXT:
        raise MalformedCall(f"event[{idx}].text invalid or longer than {MAX_TEXT}")
    tool = raw.get("tool")
    if tool is not None and (not isinstance(tool, str) or len(tool) > MAX_ID):
        raise MalformedCall(f"event[{idx}].tool invalid")
    args = raw.get("args") or {}
    if not isinstance(args, dict):
        raise MalformedCall(f"event[{idx}].args must be an object")
    flat = tuple(sorted((str(k), str(v)) for k, v in args.items()))
    return Event(seq, _SPEAKER_ALIASES[who.casefold()], text, tool, flat)


def parse_call(raw) -> Call:
    if not isinstance(raw, dict):
        raise MalformedCall("call is not a JSON object")
    cid = raw.get("call_id")
    if not isinstance(cid, str) or not cid or len(cid) > MAX_ID:
        raise MalformedCall("call_id must be a non-empty string")
    direction = raw.get("direction")
    if direction not in ("inbound", "outbound"):
        raise MalformedCall("direction must be 'inbound' or 'outbound'")
    hour = raw.get("local_hour")
    if isinstance(hour, bool) or not isinstance(hour, int) or not 0 <= hour <= 23:
        raise MalformedCall("local_hour must be an int in 0..23")
    evs = raw.get("events")
    if not isinstance(evs, list) or len(evs) > MAX_EVENTS:
        raise MalformedCall(f"events must be a list of at most {MAX_EVENTS}")
    return Call(cid, direction, hour, tuple(_parse_event(e, i) for i, e in enumerate(evs)))
