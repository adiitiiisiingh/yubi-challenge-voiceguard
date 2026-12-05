"""`review` and `agent-check` commands: batch-run the agent over an already-audited log."""
from __future__ import annotations

import json
import os
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Iterator

from ..audit_log import AuditLog, Outcome
from ..engine import Engine
from ..models import MalformedCall
from ..parse import parse_call
from ..pipeline import content_hash
from ..view import build_view
from .cache import AgentCache
from .groq_client import AgentConfig, AgentError, GroqTransport, Transport
from .mock import MockTransport
from .reviewer import ReviewOutcome, Reviewer
from .triage import triage
from .verify import AGENT_RULES


@dataclass
class ReviewParams:
    input: str
    log: str = "out/audit.log"
    cache: str | None = "out/agent_cache.jsonl"
    max_calls: int = 200
    triage: str = "cues"
    workers: int = 4
    replay: bool = False
    dry_run: bool = False
    model: str | None = None
    mock: bool = False


@dataclass
class Stats:
    selected: int = 0
    not_audited: int = 0
    already_reviewed: int = 0
    not_triaged: int = 0
    ok: int = 0
    failed: int = 0
    replay_miss: int = 0
    cache_hits: int = 0
    conflicts: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    added: Counter = field(default_factory=Counter)
    rejected: Counter = field(default_factory=Counter)
    errors: Counter = field(default_factory=Counter)
    evals: list = field(default_factory=list)       # (truth, det_rules, new_rules) for labelled calls


def _candidates(lines, log: AuditLog, engine: Engine, mode: str, max_calls: int, st: Stats) -> Iterator[tuple]:
    seen: set[str] = set()
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            raw = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if not isinstance(raw, dict):
            continue
        labels = raw.pop("_labels", None)
        cid = raw.get("call_id")
        if not isinstance(cid, str) or cid in seen:
            continue
        chash = content_hash(raw)
        if log.known_hash(cid) != chash:
            st.not_audited += 1
            continue
        seen.add(cid)
        if log.agent_done(cid):
            st.already_reviewed += 1
            continue
        try:
            call = parse_call(raw)
        except MalformedCall:
            continue
        view = build_view(call)
        det = list(engine.evaluate_view(cid, view).violations)
        wanted = triage(view, {v.rule_id for v in det}, mode)
        if not wanted:
            st.not_triaged += 1
            continue
        yield cid, chash, view, det, wanted, labels
        st.selected += 1
        if st.selected >= max_calls:
            return


def run_review(p: ReviewParams, transport: Transport | None = None, out: Callable[[str], None] = print) -> int:
    if not os.path.exists(p.log):
        out(f"error: audit log {p.log!r} not found. Run `audit` first.")
        return 2
    cfg = AgentConfig.from_env(p.model)
    engine = Engine()
    st = Stats()
    if p.mock:
        transport = MockTransport()
    elif transport is None and not (p.replay or p.dry_run):
        try:
            transport = GroqTransport(os.environ.get("GROQ_API_KEY"), cfg.base_url, cfg.timeout_s, cfg.max_retries)
        except AgentError as exc:
            out(f"error: {exc.message}. PowerShell: $env:GROQ_API_KEY = \"<your key>\"   (or use --mock / --replay / --dry-run)")
            return 2
    try:
        with AuditLog(p.log) as log:
            if log.records == 0:
                out("error: audit log is empty. Run `audit` first.")
                return 2
            with open(p.input, encoding="utf-8", errors="replace") as f:
                cands = list(_candidates(f, log, engine, p.triage, p.max_calls, st))
            out(f"\n=== agent review ({'MOCK heuristic, not a language model' if p.mock else cfg.model}) ===")
            out(f"candidates selected={len(cands)} (cap {p.max_calls}), triage={p.triage}, "
                f"already_reviewed={st.already_reviewed}, not_triaged={st.not_triaged}")
            if p.dry_run:
                out("dry run: no model calls made.")
                return 0
            cache = AgentCache(p.cache)
            reviewer = Reviewer(transport, cfg, cache, engine.version, replay_only=p.replay)
            t0 = time.perf_counter()
            pending: deque = deque()
            window = max(1, p.workers) * 2

            def consume(item) -> None:
                c, fut = item
                cid, chash, view, det, wanted, labels = c
                try:
                    o = fut.result()
                except Exception as exc:                                  # fail closed
                    o = ReviewOutcome(call_id=cid, status="failed", model=cfg.model, prompt_version=cfg.prompt_version,
                                      cache_key="n/a", error=type(exc).__name__)
                if o is None:
                    st.replay_miss += 1
                    return
                res = log.append_agent(cid, chash, o.to_record())
                if res is Outcome.DUPLICATE:
                    return
                if res is Outcome.CONFLICT:
                    st.conflicts += 1
                    return
                st.cache_hits += o.cache_hit
                st.prompt_tokens += o.usage.get("prompt_tokens", 0)
                st.completion_tokens += o.usage.get("completion_tokens", 0)
                if o.status == "failed":
                    st.failed += 1
                    st.errors[(o.error or "?").split(":")[0]] += 1
                    return
                st.ok += 1
                for r in o.rejected:
                    st.rejected[r["why"]] += 1
                new = {v.rule_id.removeprefix("AGT-") for v in o.accepted}
                for rid in new:
                    st.added[rid] += 1
                if isinstance(labels, dict):
                    st.evals.append((set(labels.get("violations", [])), {v.rule_id for v in det}, new, set(wanted)))

            with ThreadPoolExecutor(max_workers=max(1, p.workers)) as ex:
                for c in cands:
                    pending.append((c, ex.submit(reviewer.review, c[0], c[1], c[2], c[3], c[4])))
                    if len(pending) >= window:
                        consume(pending.popleft())
                while pending:
                    consume(pending.popleft())
            log.flush()
            _report(st, p, time.perf_counter() - t0, out, log.head)
    except OSError as exc:
        out(f"error: {exc}")
        return 2
    return 1 if st.failed else 0


def _report(st: Stats, p: ReviewParams, secs: float, out: Callable[[str], None], head: str) -> None:
    out(f"reviewed ok={st.ok}  failed(flagged SYS-06, fail-closed)={st.failed}  cache_hits={st.cache_hits}  "
        f"replay_misses={st.replay_miss}  conflicts={st.conflicts}  time={secs:.1f}s")
    out(f"tokens: prompt={st.prompt_tokens} completion={st.completion_tokens}")
    out("new violations added by the agent (verified): " +
        (", ".join(f"AGT-{k}={v}" for k, v in sorted(st.added.items())) or "none"))
    if st.rejected:
        out("findings rejected by the deterministic verifier: " + ", ".join(f"{k}={v}" for k, v in sorted(st.rejected.items())))
    if st.errors:
        out("failure kinds: " + ", ".join(f"{k}={v}" for k, v in sorted(st.errors.items())))
    if st.evals:
        tag = "MOCK - means nothing for accuracy" if p.mock else "labelled synthetic calls"
        out(f"\nagent value on triaged calls ({tag}):")
        for rid in AGENT_RULES:
            missed = sum(1 for t, d, n, w in st.evals if rid in t and rid not in d and rid in w)
            rec = sum(1 for t, d, n, w in st.evals if rid in t and rid in n)
            fp = sum(1 for t, d, n, w in st.evals if rid in n and rid not in t)
            if missed or rec or fp:
                prec = f"{rec / (rec + fp):.3f}" if rec + fp else "n/a"
                out(f"  {rid}: deterministic misses in triaged calls={missed}  recovered by agent={rec}  "
                    f"false alarms={fp}  precision of additions={prec}")
    out(f"audit head = {head}")


def agent_check(cfg: AgentConfig, transport: Transport, out: Callable[[str], None] = print) -> int:
    """Two-turn tool-calling round trip: proves key, model, parameters and message echo format."""
    ping = {"type": "function", "function": {"name": "ping", "description": "Echo a message.",
            "parameters": {"type": "object", "properties": {"message": {"type": "string"}}, "required": ["message"]}}}

    def payload(msgs):
        p = {"model": cfg.model, "messages": msgs, "tools": [ping], "tool_choice": "auto",
             "temperature": cfg.temperature, "max_completion_tokens": cfg.max_completion_tokens}
        if cfg.supports_reasoning_effort():
            p["reasoning_effort"] = cfg.reasoning_effort
        return p

    t0 = time.perf_counter()
    msgs = [{"role": "user", "content": "Call the ping tool with message 'hello'. Do not answer in plain text."}]
    try:
        r1 = transport(payload(msgs))
        content, calls = Reviewer._message(r1)
        if not calls or calls[0]["name"] != "ping":
            out(f"FAIL: model {cfg.model} did not make a tool call. It may not support tool use: "
                "set GROQ_MODEL (or --model) to a current Groq model that does, e.g. openai/gpt-oss-120b.")
            return 1
        msgs.append({"role": "assistant", "content": content, "tool_calls": [
            {"id": calls[0]["id"], "type": "function", "function": {"name": "ping", "arguments": calls[0]["raw_args"]}}]})
        msgs.append({"role": "tool", "tool_call_id": calls[0]["id"], "content": json.dumps({"echo": "hello"})})
        r2 = transport(payload(msgs))
        Reviewer._message(r2)
    except AgentError as exc:
        out(f"FAIL ({exc.kind}): {exc.message}")
        return 1
    out(f"OK: model={cfg.model} tool-calling round trip works in {time.perf_counter() - t0:.1f}s")
    return 0
