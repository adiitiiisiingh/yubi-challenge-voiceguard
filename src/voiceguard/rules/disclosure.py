"""INV-01: the agent must disclose it is an AI (or that the call is recorded) early."""
from __future__ import annotations

import re

from ..models import Speaker, Violation
from ..view import CallView

_DISCLOSURE = re.compile(
    r"\b(?:ai|a\.i\.|virtual|automated|digital|artificial)\s+(?:voice\s+|intelligence\s+)?"
    r"(?:assistant|agent|representative|bot|helper|chatbot)\b"
    r"|\b(?:i\s*am|i'm|this\s+is)\s+(?:an?\s+)?(?:ai|bot|automated|virtual)\b"
    r"|\bcalls?\s+(?:is|are|may\s+be|will\s+be|being)\s+(?:being\s+)?(?:recorded|monitored)\b"
    r"|\b(?:recorded|monitored)\s+(?:line|call)\b"
)


class DisclosureRule:
    id = "INV-01"

    def __init__(self, max_agent_turns: int = 2) -> None:
        self.max_agent_turns = max_agent_turns

    def params(self) -> str:
        return f"max_agent_turns={self.max_agent_turns}"

    def check(self, view: CallView) -> list[Violation]:
        turns, last_seq = 0, -1
        for e in view.events:
            if e.speaker is not Speaker.AGENT:
                continue
            turns += 1
            last_seq = e.seq
            if _DISCLOSURE.search(e.norm):
                return []
            if turns >= self.max_agent_turns:
                break
        if turns == 0:
            return []                                    # agent never spoke
        return [Violation(self.id, last_seq,
                          f"no AI/recording disclosure within first {self.max_agent_turns} agent turns")]
