"""Optional agentic review layer (off by default).

Design rule: the LLM PROPOSES, deterministic code DISPOSES.
  * the model may only ADD findings, never remove or soften a deterministic one;
  * every finding must quote the transcript and survives only if the quote is found verbatim
    (after normalisation) in the cited event and, for opt-out / distress, only if the
    deterministic follow-up check confirms the agent really did not comply;
  * any failure (network, timeout, malformed output, step limit) flags the call (fail-closed);
  * results are cached by (model, prompt version, call content, ruleset) so replays are
    deterministic and need no network.
"""
