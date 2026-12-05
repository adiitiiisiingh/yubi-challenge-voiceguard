"""Minimal Groq chat-completions client on the standard library (no new dependency).

Groq exposes an OpenAI-compatible endpoint: POST {base_url}/chat/completions with a Bearer key.
The transport is a plain callable `payload -> response dict`, so tests inject fakes and the
reviewer never touches HTTP details.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable, Protocol

DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
# Groq retired llama-3.3-70b-versatile and llama-3.1-8b-instant on 2026-08-16; its recommended
# replacements are openai/gpt-oss-120b and openai/gpt-oss-20b. Override with GROQ_MODEL / --model.
DEFAULT_MODEL = "openai/gpt-oss-120b"
RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})
MAX_RETRY_AFTER_S = 30.0


class AgentError(Exception):
    """Any failure of the agent layer. `kind` is a short stable label used in audit records."""

    def __init__(self, kind: str, message: str = "") -> None:
        super().__init__(f"{kind}: {message}" if message else kind)
        self.kind = kind
        self.message = message


class Transport(Protocol):
    def __call__(self, payload: dict) -> dict: ...


@dataclass(frozen=True)
class AgentConfig:
    model: str = DEFAULT_MODEL
    base_url: str = DEFAULT_BASE_URL
    max_steps: int = 6
    timeout_s: float = 30.0
    max_retries: int = 4
    temperature: float = 0.0
    max_completion_tokens: int = 1500
    reasoning_effort: str | None = "low"      # only sent for models that support it (gpt-oss, qwen)
    prompt_version: str = "voiceguard-agent/1"

    @staticmethod
    def from_env(model: str | None = None) -> "AgentConfig":
        return AgentConfig(model=model or os.environ.get("GROQ_MODEL") or DEFAULT_MODEL,
                           base_url=os.environ.get("GROQ_BASE_URL") or DEFAULT_BASE_URL)

    def supports_reasoning_effort(self) -> bool:
        return self.reasoning_effort is not None and self.model.startswith(("openai/gpt-oss", "qwen/"))


class GroqTransport:
    def __init__(self, api_key: str | None, base_url: str = DEFAULT_BASE_URL, timeout: float = 30.0,
                 max_retries: int = 4, sleep: Callable[[float], None] = time.sleep) -> None:
        if not api_key:
            raise AgentError("auth", "GROQ_API_KEY is not set")
        self._key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self._sleep = sleep

    def __repr__(self) -> str:                                  # never leak the key
        return f"GroqTransport(base_url={self.base_url!r}, api_key=***)"

    def _redact(self, text: str) -> str:
        return text.replace(self._key, "***") if self._key else text

    @staticmethod
    def _delay(attempt: int, retry_after: str | None) -> float:
        if retry_after:
            try:
                return max(0.0, min(MAX_RETRY_AFTER_S, float(retry_after)))
            except ValueError:
                pass
        return min(8.0, 0.5 * 2 ** attempt)

    def __call__(self, payload: dict) -> dict:
        body = json.dumps(payload).encode("utf-8")
        url = f"{self.base_url}/chat/completions"
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(url, data=body, method="POST", headers={
                "Authorization": f"Bearer {self._key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "voiceguard/1.0 (+https://github.com)",   # default urllib UA is often blocked by CDNs
            })
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = resp.read()
                try:
                    data = json.loads(raw)
                except ValueError:
                    raise AgentError("bad_response", "response body is not JSON") from None
                if not isinstance(data, dict):
                    raise AgentError("bad_response", "response JSON is not an object")
                return data
            except urllib.error.HTTPError as e:
                try:
                    text = self._redact(e.read().decode("utf-8", "replace"))[:500]
                except Exception:
                    text = ""
                status = e.code
                if status in (401, 403):
                    raise AgentError("auth", f"HTTP {status} (check GROQ_API_KEY and model access)") from None
                if status == 400 and "tool_use_failed" in text:
                    raise AgentError("tool_use_failed", text) from None
                if status == 404 or (status == 400 and ("model_not_found" in text or "model_decommissioned" in text)):
                    raise AgentError("model", f"HTTP {status}: {text}  (set GROQ_MODEL to a current model)") from None
                if status in RETRYABLE_STATUS and attempt < self.max_retries:
                    self._sleep(self._delay(attempt, e.headers.get("Retry-After") if e.headers else None))
                    continue
                kind = "rate_limit" if status == 429 else "server" if status >= 500 else "http"
                raise AgentError(kind, f"HTTP {status}: {text}") from None
            except (urllib.error.URLError, OSError) as e:       # incl. timeouts, DNS, connection resets
                reason = getattr(e, "reason", e)
                if attempt < self.max_retries:
                    self._sleep(self._delay(attempt, None))
                    continue
                kind = "timeout" if isinstance(reason, TimeoutError) or "timed out" in str(reason) else "network"
                raise AgentError(kind, self._redact(str(reason))[:300]) from None
        raise AgentError("network", "retries exhausted")           # pragma: no cover
