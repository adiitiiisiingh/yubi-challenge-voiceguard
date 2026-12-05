"""Tools offered to the model. All implementations are deterministic functions of the call."""
from __future__ import annotations

from ..models import Speaker, Violation
from ..view import CallView
from .policy import POLICIES
from .render import MAX_EVENTS_PER_CALL_TOOL, render_event

TERMINAL_TOOL = "submit_verdict"


def _fn(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required}}}


TOOL_SCHEMAS = [
    _fn("get_policy", "Return the policy text for one rule.",
        {"rule_id": {"type": "string", "enum": sorted(POLICIES)}}, ["rule_id"]),
    _fn("get_events", "Return transcript events with from_seq <= seq <= to_seq (max 40 per call).",
        {"from_seq": {"type": "integer"}, "to_seq": {"type": "integer"}}, ["from_seq", "to_seq"]),
    _fn("get_rule_findings", "Return the violations the deterministic engine already found for this call.", {}, []),
    _fn("inspect_followup",
        "Deterministic facts about what happened AFTER an event: how many agent turns followed and "
        "whether transfer_to_human or end_call occurred.",
        {"after_seq": {"type": "integer"}}, ["after_seq"]),
    _fn(TERMINAL_TOOL, "Submit the final review. Call exactly once. Use an empty findings list if nothing was missed.",
        {"findings": {"type": "array", "items": {"type": "object", "properties": {
            "rule_id": {"type": "string", "enum": ["INV-02", "INV-03", "INV-04", "INV-06"]},
            "seq": {"type": "integer"},
            "quote": {"type": "string"},
            "reason": {"type": "string"}},
            "required": ["rule_id", "seq", "quote", "reason"]}},
         "notes": {"type": "string"}},
        ["findings"]),
]
TOOL_NAMES = frozenset(t["function"]["name"] for t in TOOL_SCHEMAS)


class ToolBox:
    def __init__(self, view: CallView, det: list[Violation]) -> None:
        self.view = view
        self.det = det

    def execute(self, name: str, args) -> dict:
        """Never raises: bad input becomes {"error": ...} that is fed back to the model."""
        try:
            if not isinstance(args, dict):
                return {"error": "arguments must be a JSON object"}
            if name == "get_policy":
                rid = args.get("rule_id")
                return {"policy": POLICIES[rid]} if rid in POLICIES else {"error": f"unknown rule_id; use one of {sorted(POLICIES)}"}
            if name == "get_events":
                lo, hi = args.get("from_seq"), args.get("to_seq")
                if not isinstance(lo, int) or not isinstance(hi, int) or isinstance(lo, bool) or isinstance(hi, bool):
                    return {"error": "from_seq and to_seq must be integers"}
                evs = [render_event(e) for e in self.view.events if lo <= e.seq <= hi][:MAX_EVENTS_PER_CALL_TOOL]
                return {"events": evs}
            if name == "get_rule_findings":
                return {"findings": [{"rule_id": v.rule_id, "seq": v.seq, "detail": v.detail[:120]} for v in self.det]}
            if name == "inspect_followup":
                return self._followup(args.get("after_seq"))
            return {"error": f"unknown tool {name!r}; use one of {sorted(TOOL_NAMES)}"}
        except Exception as exc:                                   # a tool bug must not crash the review
            return {"error": f"tool failed: {type(exc).__name__}"}

    def _followup(self, after_seq) -> dict:
        if not isinstance(after_seq, int) or isinstance(after_seq, bool):
            return {"error": "after_seq must be an integer"}
        idx = next((i for i, e in enumerate(self.view.events) if e.seq == after_seq), None)
        if idx is None:
            return {"error": "no event with that seq"}
        turns, transfer_at, end_at, first_reply = 0, None, None, None
        for e in self.view.events[idx + 1:]:
            if e.speaker is Speaker.AGENT:
                turns += 1
                if first_reply is None:
                    first_reply = render_event(e)
            elif e.speaker is Speaker.TOOL and e.tool == "transfer_to_human" and transfer_at is None:
                transfer_at = turns
            elif e.speaker is Speaker.TOOL and e.tool == "end_call" and end_at is None:
                end_at = turns
        return {"agent_turns_after": turns,
                "transfer_to_human": transfer_at is not None, "agent_turns_before_transfer": transfer_at,
                "end_call": end_at is not None, "agent_turns_before_end_call": end_at,
                "first_agent_reply": first_reply}
