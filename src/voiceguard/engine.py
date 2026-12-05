"""Rule engine: deterministic (SYS-02) and fail-closed (SYS-03)."""
from __future__ import annotations

import hashlib

from .models import Call, Verdict, Violation
from .rules import Rule, default_rules
from .view import CallView, build_view

SCHEMA = "voiceguard-rules/1"


class Engine:
    def __init__(self, rules: list[Rule] | None = None) -> None:
        rules = default_rules() if rules is None else rules
        ids = [r.id for r in rules]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate rule ids")
        self.rules = tuple(sorted(rules, key=lambda r: r.id))      # fixed evaluation order
        spec = SCHEMA + "|" + "|".join(f"{r.id}:{r.params()}" for r in self.rules)
        self.version = hashlib.sha256(spec.encode()).hexdigest()[:12]

    def evaluate_view(self, call_id: str, view: CallView) -> Verdict:
        found: list[Violation] = []
        for rule in self.rules:
            try:
                found.extend(rule.check(view))
            except Exception as exc:                               # SYS-03: fail closed
                found.append(Violation("SYS-03", -1, f"rule {rule.id} crashed: {type(exc).__name__}"))
        found.sort(key=lambda v: (v.seq, v.rule_id, v.detail))
        return Verdict(call_id, self.version, tuple(found))

    def evaluate(self, call: Call) -> Verdict:
        return self.evaluate_view(call.call_id, build_view(call))
