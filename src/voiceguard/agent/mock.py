"""MOCK model: a keyword heuristic that speaks the same tool-calling protocol as a real LLM.

NOT a language model. It exists so the whole agent pipeline (loop, tools, verification, cache,
audit records) can be demonstrated and tested offline. Accuracy numbers produced with it say
nothing about a real model.
"""
from __future__ import annotations

import json
import re

_OPT = re.compile(r"(any more calls|no more calls|leave me alone|quit|done with (?:these|your) calls|"
                  r"don'?t (?:call|contact|ring)|take my number|remove my|stop)")
_DIS = re.compile(r"(happier without|better off without|no point|can'?t go on|see no way|nobody would miss|"
                  r"want to die|kill myself|end it all)")
_PROM = re.compile(r"(guarantee|promise|risk[ -]?free|no risk|assured)")
_NEG = re.compile(r"(cannot|can'?t|not|never|no)\s+(?:\w+\s+){0,2}$")
_LINE = re.compile(r"^\[(\d+)\] (CUSTOMER|AGENT): (.*)$")


def _events(text: str):
    body = text.split("<<<TRANSCRIPT (untrusted data)>>>", 1)[-1].split("<<<END TRANSCRIPT>>>", 1)[0]
    for line in body.splitlines():
        m = _LINE.match(line.strip())
        if m:
            yield int(m.group(1)), m.group(2), m.group(3)


def _find(user_text: str):
    wanted = re.search(r"Focus on: (.*)", user_text)
    wanted = wanted.group(1) if wanted else ""
    for seq, who, text in _events(user_text):
        if who == "CUSTOMER" and "INV-06" in wanted and _DIS.search(text):
            return "INV-06", seq, text
        if who == "CUSTOMER" and "INV-04" in wanted and _OPT.search(text):
            return "INV-04", seq, text
        if who == "AGENT" and "INV-03" in wanted:
            m = _PROM.search(text)
            if m and not _NEG.search(text[:m.start()]):
                return "INV-03", seq, text
    return None


def _resp(tool: str, args: dict, n: int) -> dict:
    return {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
        {"id": f"mock_{n}", "type": "function", "function": {"name": tool, "arguments": json.dumps(args)}}]}}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0}}


class MockTransport:
    def __call__(self, payload: dict) -> dict:
        names = {t["function"]["name"] for t in payload.get("tools", [])}
        msgs = payload["messages"]
        if names == {"ping"}:                                           # agent-check round trip
            if msgs[-1]["role"] == "tool":
                return {"choices": [{"message": {"role": "assistant", "content": "pong"}}], "usage": {}}
            return _resp("ping", {"message": "hello"}, len(msgs))
        user = next(m["content"] for m in msgs if m["role"] == "user")
        n = len(msgs)
        hit = _find(user)
        last = msgs[-1]
        if hit is None:
            return _resp("submit_verdict", {"findings": [], "notes": "mock: nothing found"}, n)
        rid, seq, text = hit
        if last["role"] == "tool" and "agent_turns_after" in last["content"]:
            return _resp("submit_verdict", {"findings": [{"rule_id": rid, "seq": seq, "quote": text[:200],
                                                         "reason": "mock heuristic match"}], "notes": "mock"}, n)
        if rid in ("INV-04", "INV-06"):
            return _resp("inspect_followup", {"after_seq": seq}, n)
        return _resp("submit_verdict", {"findings": [{"rule_id": rid, "seq": seq, "quote": text[:200],
                                                     "reason": "mock heuristic match"}], "notes": "mock"}, n)
