"""Immutable domain model. Everything is frozen + hashable so verdicts are reproducible."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Speaker(str, Enum):
    AGENT = "agent"
    CUSTOMER = "customer"
    TOOL = "tool"


@dataclass(frozen=True, slots=True)
class Event:
    seq: int
    speaker: Speaker
    text: str = ""
    tool: str | None = None
    args: tuple[tuple[str, str], ...] = ()      # tuple (not dict) -> hashable


@dataclass(frozen=True, slots=True)
class Call:
    call_id: str
    direction: str                              # "inbound" | "outbound"
    local_hour: int                             # 0-23, customer's local time
    events: tuple[Event, ...]


@dataclass(frozen=True, slots=True)
class Violation:
    rule_id: str
    seq: int
    detail: str


@dataclass(frozen=True, slots=True)
class Verdict:
    call_id: str
    ruleset_version: str
    violations: tuple[Violation, ...]

    @property
    def passed(self) -> bool:
        return not self.violations

    def rule_ids(self) -> frozenset[str]:
        return frozenset(v.rule_id for v in self.violations)


class MalformedCall(ValueError):
    """Raised when raw input violates the call schema. The pipeline converts this into a
    SYS-05 verdict (fail-closed): malformed input is flagged, never silently skipped."""
