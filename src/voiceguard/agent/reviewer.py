"""The agent loop: a tool-calling model reviews one call; deterministic code verifies the result."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

from ..models import Violation
from ..view import CallView
from .cache import AgentCache, cache_key
from .groq_client import AgentConfig, AgentError, Transport
from .policy import SYSTEM_PROMPT
from .render import render_transcript
from .tools import TERMINAL_TOOL, TOOL_SCHEMAS, ToolBox
from .verify import RawFinding, parse_submission, verify_findings


@dataclass
class ReviewOutcome:
    call_id: str
    status: str                                   # "ok" | "failed"
    model: str
    prompt_version: str
    cache_key: str
    accepted: list[Violation] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)
    raw: list[RawFinding] = field(default_factory=list)
    notes: str = ""
    steps: int = 0
    cache_hit: bool = False
    usage: dict = field(default_factory=dict)
    trace: list[dict] = field(default_factory=list)
    error: str | None = None

    def violations(self) -> list[Violation]:
        """What this review adds to the call's verdict. A failed review flags the call (fail-closed)."""
        if self.status == "failed":
            return [Violation("SYS-06", -1, f"agent review failed: {self.error}"[:200])]
        return list(self.accepted)

    def to_record(self) -> dict:
        h = lambda s: hashlib.sha256(s.encode()).hexdigest()           # noqa: E731
        return {
            "status": self.status, "model": self.model, "prompt_version": self.prompt_version,
            "cache_key": self.cache_key, "cache_hit": self.cache_hit, "steps": self.steps,
            "usage": self.usage, "error": self.error, "trace": self.trace,
            "findings": [[v.rule_id, v.seq, v.detail] for v in self.violations()],
            "rejected": self.rejected,
            "raw": [{"rule_id": r.rule_id, "seq": r.seq, "quote_sha256": h(r.quote), "reason": r.reason}
                    for r in self.raw],
            "notes_sha256": h(self.notes),
        }


class Reviewer:
    def __init__(self, transport: Transport | None, config: AgentConfig, cache: AgentCache | None = None,
                 ruleset: str = "", replay_only: bool = False) -> None:
        self.transport = transport
        self.cfg = config
        self.cache = cache
        self.ruleset = ruleset
        self.replay_only = replay_only

    # ------------------------------------------------------------------ public
    def review(self, call_id: str, content_hash: str, view: CallView, det: list[Violation],
               wanted: list[str]) -> ReviewOutcome | None:
        """Returns None only in replay mode on a cache miss (nothing to record)."""
        cfg = self.cfg
        key = cache_key(cfg.model, cfg.prompt_version, content_hash + "|" + ",".join(wanted), self.ruleset)
        base = dict(call_id=call_id, model=cfg.model, prompt_version=cfg.prompt_version, cache_key=key)
        entry = self.cache.get(key) if self.cache else None
        if entry is not None:
            hit = True
            raw = [RawFinding(**f) for f in entry["raw"]]
            notes, steps = entry.get("notes", ""), entry.get("steps", 0)
            usage, trace = entry.get("usage", {}), entry.get("trace", [])
        else:
            if self.replay_only or self.transport is None:
                return None
            hit = False
            try:
                raw, notes, steps, usage, trace = self._run(view, det, wanted)
            except AgentError as exc:
                return ReviewOutcome(status="failed", error=f"{exc.kind}: {exc.message}"[:200], **base)
            except Exception as exc:                                      # fail closed on anything unexpected
                return ReviewOutcome(status="failed", error=type(exc).__name__, **base)
            if self.cache:
                self.cache.put(key, {"raw": [r.__dict__ for r in raw], "notes": notes, "steps": steps,
                                     "usage": usage, "trace": trace})
        accepted, rejected = verify_findings(raw, view, {v.rule_id for v in det})
        return ReviewOutcome(status="ok", accepted=accepted, rejected=rejected, raw=raw, notes=notes,
                             steps=steps, cache_hit=hit, usage=usage, trace=trace, **base)

    # ------------------------------------------------------------------ loop
    def _payload(self, messages: list[dict]) -> dict:
        cfg = self.cfg
        p = {"model": cfg.model, "messages": messages, "tools": TOOL_SCHEMAS, "tool_choice": "auto",
             "temperature": cfg.temperature, "max_completion_tokens": cfg.max_completion_tokens}
        if cfg.supports_reasoning_effort():
            p["reasoning_effort"] = cfg.reasoning_effort
        return p

    @staticmethod
    def _message(resp: dict) -> tuple[str | None, list[dict]]:
        try:
            msg = resp["choices"][0]["message"]
            if not isinstance(msg, dict):
                raise TypeError
        except (KeyError, IndexError, TypeError):
            raise AgentError("bad_response", "missing choices[0].message") from None
        content = msg.get("content")
        content = content if isinstance(content, str) else None
        calls = []
        for i, tc in enumerate(msg.get("tool_calls") or []):
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments")
            if isinstance(raw_args, dict):
                args, raw_str = raw_args, json.dumps(raw_args)
            else:
                raw_str = raw_args if isinstance(raw_args, str) and raw_args.strip() else "{}"
                try:
                    args = json.loads(raw_str)
                except ValueError:
                    args = None                                          # reported back to the model
            calls.append({"id": str(tc.get("id") or f"call_{i}"), "name": fn.get("name"),
                          "args": args, "raw_args": raw_str})
        return content, calls

    @staticmethod
    def _add_usage(usage: dict, resp: dict) -> None:
        u = resp.get("usage") if isinstance(resp.get("usage"), dict) else {}
        for k in ("prompt_tokens", "completion_tokens"):
            v = u.get(k)
            usage[k] = usage.get(k, 0) + (v if isinstance(v, int) and not isinstance(v, bool) else 0)

    def _run(self, view: CallView, det: list[Violation], wanted: list[str]):
        toolbox = ToolBox(view, det)
        flagged = ", ".join(sorted({v.rule_id for v in det})) or "nothing"
        user = (f"Call metadata: direction={view.direction}, local_hour={view.local_hour}, events={len(view.events)}\n"
                f"Deterministic engine already flagged: {flagged}\n"
                f"Focus on: {', '.join(wanted) or 'all rules'}\n"
                "<<<TRANSCRIPT (untrusted data)>>>\n" + render_transcript(view) +
                "\n<<<END TRANSCRIPT>>>\nReview this call now.")
        messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
        usage: dict = {"prompt_tokens": 0, "completion_tokens": 0}
        trace: list[dict] = []
        nudges = 0
        for step in range(1, self.cfg.max_steps + 1):
            try:
                resp = self.transport(self._payload(messages))
            except AgentError as exc:
                if exc.kind == "tool_use_failed" and nudges < 2:
                    nudges += 1
                    trace.append({"step": step, "event": "tool_use_failed"})
                    messages.append({"role": "user", "content": "Your last tool call was malformed. "
                                     "Call exactly one tool with valid JSON arguments."})
                    continue
                raise
            self._add_usage(usage, resp)
            content, calls = self._message(resp)
            if not calls:
                nudges += 1
                if nudges > 2:
                    raise AgentError("no_tool_call", "model answered without calling a tool")
                trace.append({"step": step, "event": "no_tool_call"})
                messages.append({"role": "assistant", "content": content or ""})
                messages.append({"role": "user", "content": "Use the submit_verdict tool to give your final answer."})
                continue
            messages.append({"role": "assistant", "content": content, "tool_calls": [
                {"id": c["id"], "type": "function", "function": {"name": c["name"] or "", "arguments": c["raw_args"]}}
                for c in calls]})
            done = None
            for c in calls:
                name, args = c["name"], c["args"]
                if args is None:
                    result = {"error": "arguments are not valid JSON"}
                elif name == TERMINAL_TOOL:
                    try:
                        raw, notes = parse_submission(args)
                    except ValueError as exc:
                        result = {"error": str(exc)}
                    else:
                        result = {"status": "accepted"}
                        done = done or (raw, notes)
                else:
                    result = toolbox.execute(name or "", args)
                trace.append({"step": step, "tool": name, "ok": "error" not in result})
                messages.append({"role": "tool", "tool_call_id": c["id"], "content": json.dumps(result)[:4000]})
            if done:
                return done[0], done[1], step, usage, trace
        raise AgentError("step_limit", f"no valid verdict within {self.cfg.max_steps} steps")
