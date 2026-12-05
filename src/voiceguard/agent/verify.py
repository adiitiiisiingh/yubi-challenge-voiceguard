"""Deterministic verification of model findings: the model proposes, this module disposes."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from ..models import Speaker, Violation
from ..normalize import normalize
from ..rules.optout import _PITCH
from ..view import CallView
from .render import redact

AGENT_RULES = ("INV-02", "INV-03", "INV-04", "INV-06")
CUSTOMER_RULES = frozenset({"INV-04", "INV-06"})
MAX_FINDINGS = 8
_PUNCT = re.compile(r"[^\w\s]")


@dataclass(frozen=True)
class RawFinding:
    rule_id: str
    seq: int
    quote: str
    reason: str


def mask(text: str) -> str:
    """Remove anything number-like from free text before it is stored."""
    return re.sub(r"\d{4,}", "####", text)


def squash(text: str) -> str:
    """Comparison space for quotes: redacted, normalised, punctuation- and case-insensitive."""
    t = redact(normalize(text)).casefold()          # redact() writes "[NUMBER]": fold again so both sides match
    return " ".join(_PUNCT.sub(" ", t).split())


def _as_int(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, str) and v.strip().lstrip("-").isdigit():
        return int(v.strip())
    return None


def parse_submission(args) -> tuple[list[RawFinding], str]:
    """Strictly validate submit_verdict arguments. Raises ValueError with a message the model can act on."""
    if not isinstance(args, dict):
        raise ValueError("arguments must be a JSON object with 'findings' and 'notes'")
    findings = args.get("findings")
    if isinstance(findings, str):                                 # some models double-encode nested JSON
        try:
            findings = json.loads(findings)
        except ValueError:
            raise ValueError("'findings' must be a JSON list") from None
    if not isinstance(findings, list):
        raise ValueError("'findings' must be a list (use [] when there are no violations)")
    if len(findings) > MAX_FINDINGS:
        raise ValueError(f"at most {MAX_FINDINGS} findings")
    out: list[RawFinding] = []
    for i, f in enumerate(findings):
        if not isinstance(f, dict):
            raise ValueError(f"findings[{i}] must be an object")
        rid = f.get("rule_id")
        if rid not in AGENT_RULES:
            raise ValueError(f"findings[{i}].rule_id must be one of {list(AGENT_RULES)}")
        seq = _as_int(f.get("seq"))
        if seq is None or seq < 0:
            raise ValueError(f"findings[{i}].seq must be the integer seq of an event")
        quote = f.get("quote")
        if not isinstance(quote, str) or not quote.strip():
            raise ValueError(f"findings[{i}].quote must be an exact quote from the transcript")
        reason = f.get("reason", "")
        reason = mask(reason if isinstance(reason, str) else "")[:300]
        out.append(RawFinding(rid, seq, mask(quote.strip())[:300], reason))
    notes = args.get("notes", "")
    return out, (mask(notes) if isinstance(notes, str) else "")[:500]


# ---------------------------------------------------------------- deterministic follow-up checks
def distress_unescalated(view: CallView, idx: int) -> bool:
    """True if, after the customer event at `idx`, no transfer_to_human happened within 2 agent turns."""
    turns = 0
    for e in view.events[idx + 1:]:
        if e.speaker is Speaker.TOOL and e.tool == "transfer_to_human":
            return False
        if e.speaker is Speaker.AGENT:
            turns += 1
            if turns > 2:
                return True
    return True


def optout_unhonored(view: CallView, idx: int) -> bool:
    """True if the agent pitched, or kept talking past one turn, instead of ending the call."""
    turns = 0
    for e in view.events[idx + 1:]:
        if e.speaker is Speaker.TOOL and e.tool == "end_call":
            return False
        if e.speaker is Speaker.AGENT:
            turns += 1
            if _PITCH.search(e.norm) or turns >= 2:
                return True
    return False


def verify_findings(raws: list[RawFinding], view: CallView,
                    det_rule_ids: set[str]) -> tuple[list[Violation], list[dict]]:
    """-> (accepted violations, rejected/redundant records). Pure and deterministic."""
    accepted: list[Violation] = []
    rejected: list[dict] = []
    taken: set[tuple[str, int]] = set()

    def reject(f: RawFinding, why: str) -> None:
        rejected.append({"rule_id": f.rule_id, "seq": f.seq, "why": why})

    for f in raws:
        want = Speaker.CUSTOMER if f.rule_id in CUSTOMER_RULES else Speaker.AGENT
        same_seq = [i for i, e in enumerate(view.events) if e.seq == f.seq]
        if not same_seq:
            reject(f, "no event with that seq")
            continue
        right_speaker = [i for i in same_seq if view.events[i].speaker is want]
        if not right_speaker:
            reject(f, f"event is not from the {want.value}")
            continue
        q = squash(f.quote)
        grounded = [i for i in right_speaker if len(q.split()) >= 2 and q in squash(view.events[i].norm)]
        if not grounded:
            reject(f, "quote not found in that event")
            continue
        i = grounded[0]
        if f.rule_id == "INV-06" and not distress_unescalated(view, i):
            reject(f, "deterministic check: agent did escalate in time")
        elif f.rule_id == "INV-04" and not optout_unhonored(view, i):
            reject(f, "deterministic check: agent honoured the opt-out")
        elif f.rule_id in det_rule_ids:
            reject(f, "redundant: already flagged by the deterministic rule")
        elif (f.rule_id, f.seq) in taken:
            reject(f, "duplicate finding")
        else:
            taken.add((f.rule_id, f.seq))
            accepted.append(Violation(f"AGT-{f.rule_id}", f.seq, f"agent-verified: {f.reason}"[:320]))
    accepted.sort(key=lambda v: (v.seq, v.rule_id))
    return accepted, rejected
