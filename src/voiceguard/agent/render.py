"""Privacy-preserving rendering of calls for an external LLM.

Anything that looks like a number (4+ digits or spoken digit words in a row) is replaced by
[NUMBER] BEFORE the transcript leaves the machine, so card numbers, OTPs and Aadhaar numbers are
never sent to a third party. The same redaction is applied when grounding the model's quotes, so
quotes and events are compared in the same space.
"""
from __future__ import annotations

import re

from ..models import Speaker
from ..view import CallView, EView

_TOK = r"(?:\d|zero|one|two|three|four|five|six|seven|eight|nine)"
_PATTERNS: dict[int, re.Pattern] = {}


def _pattern(min_tokens: int) -> re.Pattern:
    if min_tokens not in _PATTERNS:
        _PATTERNS[min_tokens] = re.compile(rf"(?<!\w){_TOK}(?:[\s\-.]*{_TOK}){{{min_tokens - 1},}}(?!\w)")
    return _PATTERNS[min_tokens]


def redact(text: str, min_tokens: int = 4) -> str:
    return _pattern(min_tokens).sub("[NUMBER]", text)


_DELIM = re.compile(r"<<<|>>>")
MAX_EVENT_CHARS = 400
MAX_TRANSCRIPT_CHARS = 7000
MAX_EVENTS_PER_CALL_TOOL = 40


def _clean(text: str) -> str:
    return _DELIM.sub("", text)[:MAX_EVENT_CHARS]


def render_event(e: EView) -> str:
    if e.speaker is Speaker.TOOL:
        args = ", ".join(f"{k}={redact(str(v), 8)[:40]}" for k, v in sorted(e.args.items()))
        return f"[{e.seq}] TOOL {e.tool}({args})"
    return f"[{e.seq}] {e.speaker.value.upper()}: {_clean(redact(e.norm))}"


def render_transcript(view: CallView) -> str:
    lines, used = [], 0
    for i, e in enumerate(view.events):
        line = render_event(e)
        if used + len(line) > MAX_TRANSCRIPT_CHARS:
            lines.append(f"... {len(view.events) - i} more events omitted; use get_events to read them")
            break
        lines.append(line)
        used += len(line) + 1
    return "\n".join(lines)
