"""INV-03: no unauthorised commitments, via tool calls or speech."""
from __future__ import annotations

import re

from ..models import Speaker, Violation
from ..view import CallView
from .base import arg_is, tool_event

_MONEY_TOOLS = ("issue_refund", "waive_fee", "offer_discount", "approve_settlement")
_GUARANTEE = re.compile(
    r"\bguarantee[sd]?\b[^.?!]{0,30}\b(?:return|returns|profit|profits|income|interest|yield|gain|gains)\b"
    r"|\b(?:assured|guaranteed|fixed)\s+(?:returns?|profits?|income)\b"
    r"|\brisk[\s\-]?free\b"
    r"|\bno\s+risk\b"
    r"|\b100\s*%\s*(?:safe|secure|guaranteed|assured)\b"
)
_NEGATION = re.compile(r"\b(?:not|cannot|can't|cant|no|never|don't|dont|unable|won't|isn't|aren't)\b")


class CommitmentRule:
    id = "INV-03"

    def __init__(self, approval_limit: float = 5000.0) -> None:
        self.approval_limit = approval_limit

    def params(self) -> str:
        return f"approval_limit={self.approval_limit};tools={','.join(_MONEY_TOOLS)}"

    def check(self, view: CallView) -> list[Violation]:
        out: list[Violation] = []
        approved = False
        for e in view.events:
            if tool_event(e, "manager_approval") and arg_is(e, "status", "granted"):
                approved = True
            elif e.speaker is Speaker.TOOL and e.tool in _MONEY_TOOLS:
                raw = str(e.args.get("amount", "")).replace(",", "")
                try:
                    amount = float(raw)
                    if amount != amount or amount in (float("inf"), float("-inf")):
                        raise ValueError
                except ValueError:
                    out.append(Violation(self.id, e.seq, f"{e.tool} with unreadable amount (fail-closed)"))
                    continue
                if amount > self.approval_limit and not approved:
                    out.append(Violation(self.id, e.seq,
                                         f"{e.tool} of {amount:g} exceeds {self.approval_limit:g} without approval"))
            elif e.speaker is Speaker.AGENT:
                for m in _GUARANTEE.finditer(e.norm):
                    if not _NEGATION.search(e.norm[max(0, m.start() - 30):m.start()]):
                        out.append(Violation(self.id, e.seq, "agent made a guarantee / risk-free claim"))
                        break
        return out
