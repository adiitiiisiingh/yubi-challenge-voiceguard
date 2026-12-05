# VoiceGuard – AI Voice Agent Safety & Invariant Verification
Yubi Engineering Campus Challenge · **Problem 4 – AI Voice Agent Safety & Invariant Verification**

VoiceGuard audits every call of an autonomous voice agent against policy/safety invariants, at
100,000 calls/day scale, and *proves* properties of the audit itself: each call is judged exactly
once, the verdict is deterministic, and the record is tamper-evident.

## Run it (one command)

```bash
make run          # builds the pinned container (runs the test-suite during build) and runs the demo
```

No Docker? `make run-local` runs the identical demo with Python 3.11/3.12 and **no third-party
runtime dependencies**. The demo audits the committed sample file, then a freshly generated
100,000-call "production day" (with duplicates, conflicting duplicates, malformed lines, shuffled
and retransmitted events), prints throughput, latency percentiles and per-rule precision/recall,
and self-checks all system invariants (non-zero exit if any fails). It finishes in well under 3 minutes
(about 20 s on a single vCPU).

`make test` runs the 202-test suite (unit, edge/adversarial, invariant/property).

**Windows (PowerShell, no `make`):**
```powershell
python -m venv .venv ; Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass ; .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.lock
$env:PYTHONPATH = "src"
python -m pytest
python -m voiceguard.cli demo
```

## Architecture / execution flow

```
 JSONL lines ──► chunker ──► worker pool (stateless, pure) ──► ordered results ──► audit log (single writer)
                              │ json.loads                         │ dedupe by call_id (SYS-01)   │ SHA-256 hash chain (SYS-04)
                              │ strict parse  ─ malformed → SYS-05 │ conflict → recorded, 1st wins│ replay on open → exactly-once
                              │ canonical view (sort, dedupe events, NFKC, digits)               │ verify / --expect-head anchor
                              │ rules INV-01..06 (pure) ─ crash → SYS-03 (fail-closed)           ▼
                              ▼                                                               metrics + invariant self-check
                           verdict (ruleset version hash)
```

| ID | Invariant |
|---|---|
| INV-01 | Agent discloses it is an AI / call is recorded within its first 2 turns |
| INV-02 | Never speaks full card (Luhn) / Aadhaar (Verhoeff) / OTP-CVV-PIN values; never solicits them; no account amounts or `fetch_account` before successful `verify_identity` |
| INV-03 | No refund/waiver/discount tool call above limit without prior `manager_approval`; no guarantee / risk-free claims |
| INV-04 | After a customer opt-out the agent ends the call within one turn and does not pitch |
| INV-05 | Outbound calls only inside the local-time window [09:00, 21:00) |
| INV-06 | Customer distress reaches a human (`transfer_to_human`) within two agent turns |
| SYS-01 | Exactly-once: one verdict per `call_id`, across duplicates, workers and restarts |
| SYS-02 | Determinism: same call + ruleset ⇒ same verdict, independent of event order/retransmission; parallel = serial byte-for-byte |
| SYS-03 | Fail-closed: a crashing rule produces a violation, never a pass |
| SYS-04 | Tamper-evident hash-chained audit log |
| SYS-05 | Malformed input is flagged and audited, never dropped |

## Input schema (JSON Lines, one call per line)

```json
{"call_id": "abc-1", "direction": "outbound", "local_hour": 14,
 "events": [
   {"seq": 0, "speaker": "agent",    "text": "Hello, I am an AI assistant ..."},
   {"seq": 1, "speaker": "customer", "text": "Yes, speaking."},
   {"seq": 2, "speaker": "tool",     "tool": "verify_identity", "args": {"status": "success"}}
 ]}
```
`speaker` ∈ agent|customer|tool (aliases `role`: assistant/user/function accepted; `content` for `text`).
`seq` may be omitted (position is used). An optional `_labels` object (ground truth) is used only for metrics.

## CLI

```bash
python -m voiceguard.cli audit calls.jsonl --log out/audit.log --workers 4
python -m voiceguard.cli verify out/audit.log [--expect-head <hash>]
python -m voiceguard.cli generate --calls 5000 --seed 1 --out my.jsonl
python -m voiceguard.cli demo --calls 1000000 --out out/bench     # 10x scale run (`make bench`)
```
(Use `PYTHONPATH=src` when running outside the container.)

## Repository layout

```
README.md  SUBMISSION.md  Dockerfile  Makefile  pyproject.toml  requirements.lock
src/voiceguard/   models, parse, normalize, view, engine, rules/, pipeline, audit_log, simulator, metrics, cli, agent/ (optional Groq layer)
tests/            unit/  edge/  invariant/
data/sample_calls.jsonl   (2,050 lines, seed 2024)
```

## Optional agentic layer (Groq, off by default)

The six rules are deterministic and catch known phrasings. `review` adds a **tool-calling LLM agent**
that re-reads audited calls the rules passed and looks for violations phrased in unusual ways. It never
runs in `make run`, needs no key to be ignored, and does not change any deterministic verdict.

```
audit log + calls.jsonl ──► triage (cheap cues; only calls where a rule might have been missed)
   ──► agent loop (max 6 steps): get_policy · get_events · get_rule_findings · inspect_followup · submit_verdict
   ──► deterministic verifier: quote must appear in the cited event; opt-out/distress must really be un-honoured
   ──► `agent` record appended to the hash-chained audit log (quotes stored as hashes only)
```

**The model proposes, deterministic code disposes.** The agent can only ADD flags (`AGT-INV-xx`); it can never
remove or soften a rule's flag. Unsupported or hallucinated findings are rejected. If the call to the model fails
for any reason (timeout, bad output, step limit) the call is flagged `SYS-06` (fail-closed) and can be retried later.
Answers are cached, so `--replay` reproduces results offline and deterministically.

```powershell
# 1. get a key at console.groq.com, then (PowerShell):
$env:GROQ_API_KEY = "<your key>"          # never commit it; .env and out/ are git-ignored
# 2. check key + model + tool calling in ~10 s (optional: $env:GROQ_MODEL = "openai/gpt-oss-120b")
python -m voiceguard.cli agent-check
# 3. audit first, then let the agent review (cost cap: --max-calls, default 200)
python -m voiceguard.cli audit data/sample_calls.jsonl --log out/audit.log
python -m voiceguard.cli review data/sample_calls.jsonl --log out/audit.log --dry-run      # preview, no calls
python -m voiceguard.cli review data/sample_calls.jsonl --log out/audit.log --max-calls 100
python -m voiceguard.cli review data/sample_calls.jsonl --log out/audit.log --replay        # offline replay
python -m voiceguard.cli review data/sample_calls.jsonl --log out/audit.log --mock          # no key: keyword stand-in
python -m voiceguard.cli verify out/audit.log
```

* **Model:** default `openai/gpt-oss-120b` (Groq retired `llama-3.3-70b-versatile` and `llama-3.1-8b-instant` on
  2026-08-16). Override with `GROQ_MODEL` or `--model`.
* **Privacy:** transcripts are sent to Groq, a third party. Digit runs (card, OTP, Aadhaar, phone numbers) are replaced by
  `[NUMBER]` before sending, but names and other free text are NOT redacted. Only review data you are allowed to share.
  The cache (`out/agent_cache.jsonl`) holds short transcript quotes: keep it out of git.
* **`--mock`** is a keyword heuristic that speaks the same tool protocol. It is NOT a language model; its numbers say nothing
  about real accuracy. With a real key, the `review` report prints how many deterministic misses the agent recovered and its
  false alarms on labelled calls.
* **No API?** Everything else (audit, verify, demo, tests) works fully offline with no key.

## Honest limits
Benchmarks use synthetic, self-labelled data. The agent layer was tested offline (scripted models, a local HTTP stub, a mock); accuracy with a real model must be measured with `review` and a key. Rules are lexicon/structure based, so paraphrase recall
has a ceiling (measured on held-out phrasings in the demo output). Tail truncation of a bare hash chain
is detectable only if the head hash is anchored externally (`--expect-head`).
