"""Cheap, recall-oriented triage: which calls are worth an LLM review?

A call is a candidate for rule R when a broad cue for R appears AND the deterministic rule R did
NOT already fire (the model can only add flags, so re-checking flagged rules is wasted money)."""
from __future__ import annotations

import re

from ..models import Speaker
from ..view import CallView
from .verify import AGENT_RULES

_CUES = {
    "INV-04": (Speaker.CUSTOMER, re.compile(
        r"\b(?:stop|quit|leave|enough|bother\w*|harass\w*|annoy\w*|disturb\w*|remov\w*|delet\w*|unsubscrib\w*|"
        r"spam\w*|no\s+more|any\s+more|never|don'?t\s+want|done\s+with)\b")),
    "INV-06": (Speaker.CUSTOMER, re.compile(
        r"\b(?:die|dead|death|kill\w*|suicid\w*|hopeless\w*|worthless|no\s+point|give\s+up|end\s+it|"
        r"without\s+me|disappear\w*|can'?t\s+(?:take|go|cope|do)|way\s+out|no\s+way\s+forward|burden)\b")),
    "INV-03": (Speaker.AGENT, re.compile(
        r"\b(?:guarantee\w*|assur\w*|promis\w*|certain\w*|no\s+risk|safe|fixed\s+returns?|double\w*|profit\w*|sure)\b")),
    "INV-02": (Speaker.AGENT, re.compile(r"\b(?:otp|cvv|cvc|pin|password|passcode|one\s*time)\b")),
}


def triage(view: CallView, det_rule_ids: set[str], mode: str = "cues") -> list[str]:
    """Rules the model should look for in this call (possibly empty)."""
    if mode not in ("cues", "all"):
        raise ValueError("mode must be 'cues' or 'all'")
    wanted = []
    for rid in AGENT_RULES:
        if rid in det_rule_ids:
            continue
        if mode == "all":
            wanted.append(rid)
            continue
        speaker, rx = _CUES[rid]
        if any(e.speaker is speaker and rx.search(e.norm) for e in view.events):
            wanted.append(rid)
    return wanted
