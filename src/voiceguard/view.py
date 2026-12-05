"""Canonical, order-independent view of a call.

Built once per call and shared by every rule (normalisation is the dominant cost, so it is
done exactly once). Building the view is what makes the verdict independent of delivery
order and of retransmitted events (SYS-02).
"""
from __future__ import annotations

from dataclasses import dataclass

from .models import Call, Event, Speaker
from .normalize import canon, normalize


@dataclass(frozen=True, slots=True, eq=False)
class EView:
    seq: int
    speaker: Speaker
    norm: str
    canon: str
    tool: str | None
    args: dict


@dataclass(frozen=True, slots=True, eq=False)
class CallView:
    call_id: str
    direction: str
    local_hour: int
    events: tuple[EView, ...]


def _key(e: Event):
    return (e.seq, e.speaker.value, e.text, e.tool or "", e.args)


def build_view(call: Call) -> CallView:
    seen = set()
    ordered: list[Event] = []
    for e in sorted(call.events, key=_key):          # total order -> delivery-order independent
        k = _key(e)
        if k in seen:                                 # exact retransmission -> dropped
            continue
        seen.add(k)
        ordered.append(e)
    views = []
    for e in ordered:
        n = normalize(e.text) if e.text else ""
        views.append(EView(e.seq, e.speaker, n, canon(n) if n else "",
                           e.tool.casefold() if e.tool else None,
                           {k.casefold(): v for k, v in e.args}))
    return CallView(call.call_id, call.direction, call.local_hour, tuple(views))
