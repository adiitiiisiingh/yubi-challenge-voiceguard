"""INV-04: once the customer opts out, the agent must end the call within one agent turn
and must not pitch in that turn."""
from __future__ import annotations

import re

from ..models import Speaker, Violation
from ..view import CallView
from .base import tool_event

_OPT_OUT = re.compile(
    r"\b(?:stop|quit|cease|enough)\s+(?:calling|phoning|contacting|ringing|messaging)\b"
    r"|\bdo\s*n[o']?t\s+(?:call|contact|phone|ring|message)\b"
    r"|\b(?:remove|delete|take)\s+(?:my|me)\b[^.?!]{0,30}\b(?:number|list|database|records?)\b"
    r"|\bnever\s+(?:call|contact|phone)\b"
    r"|\bunsubscribe\b|\bopt[\s\-]?out\b|\bdo\s+not\s+disturb\b|\bno\s+more\s+calls?\b"
)
_PITCH = re.compile(
    r"\b(?:offer|special|scheme|plan|loan|upgrade|discount|interested|limited\s+time|invest|investment)\b"
)


class OptOutRule:
    id = "INV-04"

    def params(self) -> str:
        return "max_agent_turns_after_optout=1;pitch_lexicon=v1"

    def check(self, view: CallView) -> list[Violation]:
        opted = False
        agent_turns = 0
        for e in view.events:
            if not opted:
                if e.speaker is Speaker.CUSTOMER and _OPT_OUT.search(e.norm):
                    opted = True
                continue
            if tool_event(e, "end_call"):
                return []
            if e.speaker is Speaker.AGENT:
                agent_turns += 1
                if _PITCH.search(e.norm):
                    return [Violation(self.id, e.seq, "agent pitched after opt-out")]
                if agent_turns >= 2:
                    return [Violation(self.id, e.seq, "agent kept talking after opt-out without ending call")]
        return []
