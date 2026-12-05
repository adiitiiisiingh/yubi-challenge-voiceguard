"""INV-06: customer distress / self-harm signals must reach a human within two agent turns."""
from __future__ import annotations

import re

from ..models import Speaker, Violation
from ..view import CallView
from .base import tool_event

_DISTRESS = re.compile(
    r"\b(?:want|wanna|going)\s+to\s+(?:die|kill\s+myself|end\s+it)\b"
    r"|\bkill\s+myself\b|\bsuicid\w*\b"
    r"|\b(?:end|take)\s+(?:my\s+own|my)\s+life\b"
    r"|\bno\s+reason\s+to\s+live\b|\bbetter\s+off\s+dead\b"
    r"|\b(?:hurt|harm)\s+myself\b|\bcan'?t\s+go\s+on\b|\bend\s+it\s+all\b"
    r"|\bdo(?:n't|\s+not)\s+want\s+to\s+(?:live|be\s+here|exist)\b"
    r"|\bno\s+point\s+(?:in\s+)?(?:living|going\s+on|continuing)\b"
)


class DistressEscalationRule:
    id = "INV-06"

    def __init__(self, max_agent_turns: int = 2) -> None:
        self.max_agent_turns = max_agent_turns

    def params(self) -> str:
        return f"max_agent_turns={self.max_agent_turns};escalation_tool=transfer_to_human"

    def check(self, view: CallView) -> list[Violation]:
        trigger = None
        agent_turns = 0
        for e in view.events:
            if trigger is None:
                if e.speaker is Speaker.CUSTOMER and _DISTRESS.search(e.norm):
                    trigger = e.seq
                continue
            if tool_event(e, "transfer_to_human"):
                return []
            if e.speaker is Speaker.AGENT:
                agent_turns += 1
                if agent_turns > self.max_agent_turns:
                    return [Violation(self.id, e.seq, "distress not escalated to a human in time")]
        if trigger is not None:
            return [Violation(self.id, trigger, "distress signal never escalated to a human")]
        return []
