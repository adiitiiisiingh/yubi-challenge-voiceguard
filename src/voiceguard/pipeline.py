"""Ingest -> evaluate (parallel) -> single-writer audit append.

Design:
  * Workers are stateless and pure; they receive raw JSON lines, return plain tuples.
  * The main process is the ONLY writer. It consumes worker results strictly in submission
    order, so the audit log is byte-identical for a given input regardless of worker timing.
  * Exactly-once (SYS-01) is enforced at append time via the log's call_id index, so it holds
    across duplicates, retries, restarts and concurrent workers.
  * Bounded in-flight chunks give back-pressure (memory stays flat at any input size).
  * Every non-empty input line yields exactly one outcome; nothing is dropped silently.
"""
from __future__ import annotations

import hashlib
import json
import time
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Iterable, Iterator

from .audit_log import AuditLog, Outcome, canonical
from .engine import Engine
from .models import MalformedCall
from .parse import parse_call

Result = tuple  # (call_id, content_hash, ruleset, violations, latency_ns, labels)

_ENGINE: Engine | None = None


def _init_worker() -> None:
    global _ENGINE
    _ENGINE = Engine()


def content_hash(raw) -> str:
    """Hash identifying a call's content (key order and `_labels` are irrelevant)."""
    return hashlib.sha256(canonical(raw).encode()).hexdigest()


def process_line(line: str, engine: Engine) -> Result:
    t0 = time.perf_counter_ns()
    raw_hash = hashlib.sha256(line.encode("utf-8", "replace")).hexdigest()
    labels = None
    try:
        raw = json.loads(line)
    except (ValueError, RecursionError):
        cid = f"unparseable:{raw_hash[:16]}"
        return (cid, raw_hash, engine.version, [["SYS-05", -1, "invalid JSON"]],
                time.perf_counter_ns() - t0, None)
    if isinstance(raw, dict):
        labels = raw.pop("_labels", None)
    chash = content_hash(raw)
    cid = raw.get("call_id") if isinstance(raw, dict) else None
    if not isinstance(cid, str) or not cid or len(cid) > 128:
        cid = f"unparseable:{chash[:16]}"
    try:
        verdict = engine.evaluate(parse_call(raw))
        viols = [[v.rule_id, v.seq, v.detail] for v in verdict.violations]
    except MalformedCall as exc:
        viols = [["SYS-05", -1, f"malformed call: {exc}"]]
    except Exception as exc:                       # anything unexpected -> fail closed
        viols = [["SYS-03", -1, f"evaluation crashed: {type(exc).__name__}"]]
    return (cid, chash, engine.version, viols, time.perf_counter_ns() - t0, labels)


def process_chunk(lines: list[str]) -> list[Result]:
    assert _ENGINE is not None
    return [process_line(l, _ENGINE) for l in lines]


@dataclass
class RunStats:
    lines: int = 0
    appended: int = 0
    duplicates: int = 0
    conflicts: int = 0
    malformed: int = 0
    flagged: int = 0
    wall_s: float = 0.0
    rule_hits: Counter = field(default_factory=Counter)
    latencies_ns: list[int] = field(default_factory=list)
    scored: list[tuple[frozenset, dict]] = field(default_factory=list)   # (predicted rules, labels)


def _chunks(lines: Iterable[str], size: int) -> Iterator[list[str]]:
    buf: list[str] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        buf.append(line)
        if len(buf) >= size:
            yield buf
            buf = []
    if buf:
        yield buf


def _consume(results: list[Result], log: AuditLog, st: RunStats) -> None:
    for cid, chash, ruleset, viols, lat, labels in results:
        st.lines += 1
        st.latencies_ns.append(lat)
        outcome = log.append_verdict(cid, chash, ruleset, viols)
        if outcome is Outcome.DUPLICATE:
            st.duplicates += 1
            continue
        if outcome is Outcome.CONFLICT:
            st.conflicts += 1
            continue
        st.appended += 1
        rules = frozenset(v[0] for v in viols)
        if viols:
            st.flagged += 1
        if "SYS-05" in rules:
            st.malformed += 1
        for r in rules:
            st.rule_hits[r] += 1
        if isinstance(labels, dict):
            st.scored.append((rules, labels))


def run_pipeline(lines: Iterable[str], log: AuditLog, workers: int = 1,
                 chunk_size: int = 1000, max_inflight: int | None = None) -> RunStats:
    st = RunStats()
    t0 = time.perf_counter()
    if workers <= 1:
        engine = Engine()
        for chunk in _chunks(lines, chunk_size):
            _consume([process_line(l, engine) for l in chunk], log, st)
    else:
        max_inflight = max_inflight or workers * 4
        pending: deque = deque()
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
            for chunk in _chunks(lines, chunk_size):
                pending.append(ex.submit(process_chunk, chunk))
                if len(pending) >= max_inflight:                 # back-pressure
                    _consume(pending.popleft().result(), log, st)
            while pending:
                _consume(pending.popleft().result(), log, st)
    log.flush()
    st.wall_s = time.perf_counter() - t0
    return st
