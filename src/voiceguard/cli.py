"""Command line interface.

  python -m voiceguard.cli demo      end-to-end demo + self-verification (what `make run` does)
  python -m voiceguard.cli audit     evaluate a JSONL file into a hash-chained audit log
  python -m voiceguard.cli verify    re-verify an audit log's hash chain
  python -m voiceguard.cli generate  write a synthetic labelled JSONL corpus
  python -m voiceguard.cli review    OPTIONAL: Groq tool-calling agent re-reviews audited calls
  python -m voiceguard.cli agent-check  OPTIONAL: verify your GROQ_API_KEY and model in ~10 s
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

from . import __version__
from .audit_log import AuditLog, verify
from .engine import Engine
from .metrics import RULE_IDS, detection_quality, latency_summary_us
from .pipeline import RunStats, run_pipeline
from .simulator import Simulator


def _fmt(x: float) -> str:
    return "  n/a " if x != x else f"{x:6.3f}"


def print_report(title: str, st: RunStats, log: AuditLog, workers: int) -> dict:
    lat = latency_summary_us(st.latencies_ns)
    thr = st.lines / st.wall_s if st.wall_s else 0.0
    print(f"\n=== {title} ===")
    print(f"ruleset={Engine().version}  workers={workers}  lines={st.lines}  unique audited={log.unique_calls()}")
    print(f"appended={st.appended}  duplicates_ignored={st.duplicates}  conflicts={st.conflicts}  "
          f"malformed(flagged SYS-05)={st.malformed}  flagged_calls={st.flagged}")
    print(f"throughput={thr:,.0f} calls/s  (a 100,000-call day takes {100_000 / thr if thr else float('nan'):.1f}s)")
    print("per-call latency (us): " + "  ".join(f"{k}={v}" for k, v in lat.items()))
    print("violations by rule: " + ", ".join(f"{k}={v}" for k, v in sorted(st.rule_hits.items())))
    q = detection_quality(st.scored) if st.scored else {}
    for split in ("seen", "heldout"):
        if split not in q:
            continue
        print(f"\ndetection vs ground truth [{split} phrasings]   (precision / recall, 95% Wilson CI on recall)")
        for r in RULE_IDS:
            c = q[split].get(r)
            if not c:
                continue
            lo, hi = c["recall_ci95"]
            print(f"  {r}  tp={c['tp']:5d} fp={c['fp']:4d} fn={c['fn']:4d}   "
                  f"P={_fmt(c['precision'])}  R={_fmt(c['recall'])}  [{_fmt(lo)},{_fmt(hi)}]")
    return {"throughput_cps": thr, "latency_us": lat, "quality": q}


def self_check(label: str, st: RunStats, log: AuditLog, path: str, unique_ids: int | None = None) -> bool:
    """Machine-checked invariants for a finished run. Returns True iff all hold."""
    rep = verify(path, expect_head=log.head)
    checks = {
        "SYS-01 exactly-once: one verdict record per unique call_id":
            log.unique_calls() == st.appended and (unique_ids is None or log.unique_calls() == unique_ids),
        "SYS-01 every input line accounted for": st.lines == st.appended + st.duplicates + st.conflicts,
        "SYS-04 hash chain verifies and matches the live head": rep.ok,
        "SYS-05 malformed input flagged, never dropped": st.malformed == st.rule_hits.get("SYS-05", 0),
        "SYS-03 no rule crashes on the corpus": st.rule_hits.get("SYS-03", 0) == 0,
    }
    print(f"\n--- invariant self-check: {label} ---")
    for name, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    print(f"  audit head = {log.head}")
    return all(checks.values())


def _lines(path: str):
    with open(path, encoding="utf-8", errors="replace") as f:
        yield from f


def cmd_generate(a) -> int:
    n = 0
    with open(a.out, "w", encoding="utf-8") as f:
        for line in Simulator(a.seed).stream(a.calls):
            f.write(line + "\n")
            n += 1
    print(f"wrote {n} lines to {a.out}")
    return 0


def cmd_audit(a) -> int:
    with AuditLog(a.log) as log:
        st = run_pipeline(_lines(a.input), log, workers=a.workers)
        print_report(f"audit {a.input}", st, log, a.workers)
        ok = self_check("audit", st, log, a.log)
    return 0 if ok else 1


def cmd_verify(a) -> int:
    rep = verify(a.log, a.expect_head)
    print(f"ok={rep.ok} records={rep.records} head={rep.head}" + (f" error={rep.error}" if rep.error else ""))
    return 0 if rep.ok else 1


def cmd_demo(a) -> int:
    print(f"VoiceGuard {__version__} - invariant verification for autonomous voice agents")
    os.makedirs(a.out, exist_ok=True)
    ok = True
    workers = a.workers or (os.cpu_count() or 1)

    # 1) the committed sample file (what a reviewer can read and diff by hand)
    sample = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "sample_calls.jsonl")
    sample = os.path.normpath(sample if os.path.exists(sample) else "data/sample_calls.jsonl")
    log_path = os.path.join(a.out, "audit_sample.log")
    if os.path.exists(log_path):
        os.remove(log_path)
    with AuditLog(log_path) as log:
        st = run_pipeline(_lines(sample), log, workers=1)
        print_report("committed sample data", st, log, 1)
        ok &= self_check("sample", st, log, log_path)

    # 2) a full production day of synthetic traffic (100k calls) incl. duplicates/malformed/out-of-order
    corpus = os.path.join(a.out, "day.jsonl")
    t0 = time.perf_counter()
    with open(corpus, "w", encoding="utf-8") as f:
        for line in Simulator(a.seed).stream(a.calls):
            f.write(line + "\n")
    print(f"\n(generated {a.calls:,} calls in {time.perf_counter() - t0:.1f}s)")
    log_path = os.path.join(a.out, "audit_day.log")
    if os.path.exists(log_path):
        os.remove(log_path)
    with AuditLog(log_path) as log:
        st = run_pipeline(_lines(corpus), log, workers=workers)
        summary = print_report(f"{a.calls:,}-call day (seed={a.seed})", st, log, workers)
        ok &= self_check("day", st, log, log_path)
    with open(os.path.join(a.out, "report.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print("\nRESULT:", "ALL INVARIANTS HELD" if ok else "INVARIANT VIOLATION - see FAIL lines above")
    return 0 if ok else 1


def cmd_review(a) -> int:
    from .agent.runner import ReviewParams, run_review
    return run_review(ReviewParams(input=a.input, log=a.log, cache=a.cache, max_calls=a.max_calls, triage=a.triage,
                                   workers=a.workers, replay=a.replay, dry_run=a.dry_run, model=a.model, mock=a.mock),
                      transport=getattr(a, "transport", None))


def cmd_agent_check(a) -> int:
    import os
    from .agent.groq_client import AgentConfig, AgentError, GroqTransport
    from .agent.mock import MockTransport
    from .agent.runner import agent_check
    cfg = AgentConfig.from_env(a.model)
    transport = getattr(a, "transport", None)
    if a.mock:
        transport = MockTransport()
    if transport is None:
        try:
            transport = GroqTransport(os.environ.get("GROQ_API_KEY"), cfg.base_url, cfg.timeout_s, cfg.max_retries)
        except AgentError as exc:
            print(f'error: {exc.message}. PowerShell: $env:GROQ_API_KEY = "<your key>"')
            return 2
    return agent_check(cfg, transport)


def main(argv: list[str] | None = None, transport=None) -> int:
    p = argparse.ArgumentParser(prog="voiceguard")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo")
    d.add_argument("--calls", type=int, default=100_000)
    d.add_argument("--seed", type=int, default=7)
    d.add_argument("--workers", type=int, default=0, help="0 = all CPUs")
    d.add_argument("--out", default="out")
    d.set_defaults(fn=cmd_demo)
    g = sub.add_parser("generate")
    g.add_argument("--calls", type=int, default=2000)
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--out", required=True)
    g.set_defaults(fn=cmd_generate)
    au = sub.add_parser("audit")
    au.add_argument("input")
    au.add_argument("--log", default="out/audit.log")
    au.add_argument("--workers", type=int, default=1)
    au.set_defaults(fn=cmd_audit)
    v = sub.add_parser("verify")
    v.add_argument("log")
    v.add_argument("--expect-head")
    v.set_defaults(fn=cmd_verify)
    rv = sub.add_parser("review", help="optional Groq agent review of audited calls")
    rv.add_argument("input")
    rv.add_argument("--log", default="out/audit.log")
    rv.add_argument("--cache", default="out/agent_cache.jsonl")
    rv.add_argument("--max-calls", type=int, default=200, help="cost cap: max calls sent to the model")
    rv.add_argument("--triage", choices=["cues", "all"], default="cues")
    rv.add_argument("--workers", type=int, default=4)
    rv.add_argument("--model", default=None, help="default: $GROQ_MODEL or openai/gpt-oss-120b")
    rv.add_argument("--replay", action="store_true", help="use the cache only; no network")
    rv.add_argument("--dry-run", action="store_true", help="show what would be reviewed; no model calls")
    rv.add_argument("--mock", action="store_true", help="offline keyword stand-in for the model (demo/tests)")
    rv.set_defaults(fn=cmd_review)
    ck = sub.add_parser("agent-check", help="verify GROQ_API_KEY, model and tool calling")
    ck.add_argument("--model", default=None)
    ck.add_argument("--mock", action="store_true")
    ck.set_defaults(fn=cmd_agent_check)
    a = p.parse_args(argv)
    a.transport = transport
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
