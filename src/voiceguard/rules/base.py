from __future__ import annotations

from typing import Protocol

from ..models import Violation
from ..view import CallView, EView
from ..models import Speaker


class Rule(Protocol):
    """A rule is a PURE function of the canonical call view: no I/O, clock, randomness or
    shared state. That purity is what makes SYS-02 (determinism) provable and rules safe to
    run on any worker process."""
    id: str

    def params(self) -> str: ...
    def check(self, view: CallView) -> list[Violation]: ...


def tool_event(e: EView, name: str) -> bool:
    return e.speaker is Speaker.TOOL and e.tool == name


def arg_is(e: EView, key: str, value: str) -> bool:
    return str(e.args.get(key, "")).casefold() == value


def verified_at(view: CallView) -> int | None:
    """seq of the first successful identity verification, else None."""
    for e in view.events:
        if tool_event(e, "verify_identity") and arg_is(e, "status", "success"):
            return e.seq
    return None
