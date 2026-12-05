# Problem 4 – AI Voice Agent Safety & Invariant Verification

**Candidate Name:** Aditi Singh
**Institution & Roll Identifier:** Vellore Institute of Technology Bhopal University | [    23BCE10531]
**GitHub Repository Link:** [https://github.com/adiitiiisiingh/yubi-challenge-voiceguard.git]
**Target Commit Hash:** [ff177af6b5e3649ee6c3c2e14845f03f87e0f5687ffac7b9489f4327073eae28]

## 1. Problem Definition
Voice agents handle ~100,000 calls/day. We need to audit *every* call against policy and safety invariants, with provable guarantees: each call judged exactly once, deterministically, with a tamper-evident record, despite dirty streams (duplicates, out-of-order events, malformed payloads).

## 2. Solution Approach with use case
A compliance engineer:
1. Exports transcripts and tool traces as JSONL.
2. `voiceguard audit calls.jsonl` validates, deduplicates, checks six invariants (INV-01..06) and appends one verdict per call to a hash-chained log.
3. Reviews flagged calls (rule, event, reason); `voiceguard verify` proves the log is untampered.
4. Optionally, `voiceguard review` has a Groq tool-calling agent re-read calls the rules passed.

Trade-offs: deterministic core, LLM only as an optional layer (provable repeatability, lower paraphrase recall); first-writer-wins on conflicting duplicates (conflict recorded); fail-closed everywhere.

## 3. User Interface Design
CLI only: throughput, latency percentiles, per-rule precision/recall with Wilson 95% intervals, PASS/FAIL invariant self-check (non-zero exit on failure).

## 4. System Architecture & Technical Approach
**Formulation.** A call is a sequence of events; an invariant is a predicate over it; a verdict is a pure function of (call, ruleset version).

**Pipeline.** Strict parse → canonical view (sort, dedupe retransmitted events, Unicode/digit normalisation, once per call) → pure rules → single-writer SHA-256 hash chain.

**Choices.**
- Frozen dataclasses, pure rules: determinism is structural; stdlib-only runtime.
- Luhn/Verhoeff checksums cut false positives versus bare digit regexes.
- Process pool, ordered consumption, bounded in-flight chunks: parallel and serial logs are byte-identical.
- **Agent layer** (off by default; Groq `openai/gpt-oss-120b`; tools return deterministic facts): the model proposes, code disposes. Findings can only add flags; each must quote the cited event, and opt-out/distress findings must pass a deterministic follow-up check. Numbers are redacted before leaving the machine. Answers are cached, so replays are offline and deterministic.

## 5. Invariants, Concurrency & Edge Conditions
- **SYS-01** one verdict per `call_id`, across duplicates, workers and restarts.
- **SYS-02** same call and ruleset give the same verdict, whatever the event order or retransmission.
- **SYS-03** a crashing rule yields a violation, never a pass.
- **SYS-04** any edit, deletion, insertion or reorder breaks verification.
- **SYS-05** malformed input is flagged.
- **AGT** the agent never removes a flag; ungrounded findings are rejected; any agent failure flags the call.

Edge cases: zero-width/full-width digits, spoken numbers, 10k-char regex payloads, 100k-deep JSON, NaN amounts, writer lock, negation, postal "pin code", prompt injection, tool-call errors, outages. 202 tests.

## 6. Empirical Benchmarks & Performance Metrics
Corpus: seed 7, 102,338 lines (100,117 unique, 2,180 duplicates, 41 conflicts, 117 malformed), **synthetic**, labelled by my own simulator; identical counts on both machines.
- Linux, 1 vCPU, Python 3.12.3: 6,032 calls/s (100k-call day in 16.6 s); latency p50/p95/p99 = 145/192/256 µs.
- - Windows PC, 16 workers: 20,354 calls/s (4.9 s). Same code in Docker: 28,768 calls/s; `docker run` end to end 7.5 s (limit 3 min).
- Seen phrasings: precision = recall = 1.000 (expected: shared authorship).
- Held-out phrasings: INV-02/03/05 recall 1.000; INV-04 0.847, INV-06 0.857 (paraphrases missed); INV-01 precision 0.748.
- No real-traffic accuracy is claimed.
- - Agent layer: tested offline (scripted models, mock, local HTTP stub). Real run (openai/gpt-oss-120b, N calls): X of Y missed violations recovered, Z false alarms.

## 7. Trade-Off Analysis & Scalability Limits
Lexicon rules give speed and determinism but cap paraphrase recall; the agent layer targets exactly that gap, at API cost and latency.

Bottlenecks at 10× (~1M calls/day):
- Dedupe index grows ~250 B/call. Fix: bounded per-shard index plus disk.
- Single-writer chain caps near 110k appends/s. Fix: shard by `hash(call_id)`, per-shard chains, Merkle root.
- Normalisation dominates CPU. Fix: more workers, Aho-Corasick prefilters.
- Tail truncation of a bare chain is undetectable; anchor the head hash externally.

## 8. AI Assistance Audit Log
Tools: Claude (Anthropic) for design and code; pytest/Hypothesis for verification. Flawed AI output, found and fixed:
1. **Keyword corruption.** Spoken-digit conversion turned "one time password" into "1 time password", so spoken OTPs evaded INV-02. Found via held-out recall; fixed.
2. **CVV missed.** The pattern required 4–8 digits; a unit test caught 3-digit CVVs. Widening it exposed "pin code" (postal) false positives.
3. **POSIX-only lock.** `fcntl` was silently skipped elsewhere, so the single-writer guarantee was absent on Windows. A Windows test run failed; fixed with `msvcrt`.
4. **Stale model.** The AI's default Groq model had been retired (Aug 2026); the changelog showed it. Now `openai/gpt-oss-120b`, configurable.
5. **Case mismatch.** Redacted `[NUMBER]` quotes never matched their events, so valid agent findings would be rejected; a test caught it.
