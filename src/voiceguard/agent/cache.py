"""Append-only JSONL cache of model answers: (key -> raw findings). Replays need no network.

The cache stores only masked quotes (no long numbers) but DOES contain short transcript quotes,
so keep it out of version control (the repo's .gitignore already excludes out/ and *.cache.jsonl).
"""
from __future__ import annotations

import hashlib
import json
import threading


def cache_key(model: str, prompt_version: str, content_hash: str, ruleset: str) -> str:
    return hashlib.sha256("|".join((model, prompt_version, content_hash, ruleset)).encode()).hexdigest()


class AgentCache:
    def __init__(self, path: str | None) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._data: dict[str, dict] = {}
        if path:
            try:
                with open(path, encoding="utf-8") as f:
                    for line in f:
                        try:
                            rec = json.loads(line)
                            self._data[rec["key"]] = rec["entry"]
                        except (ValueError, KeyError, TypeError):
                            continue                            # a damaged line is just a cache miss
            except FileNotFoundError:
                pass

    def get(self, key: str) -> dict | None:
        with self._lock:
            return self._data.get(key)

    def put(self, key: str, entry: dict) -> None:
        with self._lock:
            self._data[key] = entry
            if self.path:
                with open(self.path, "a", encoding="utf-8", newline="\n") as f:
                    f.write(json.dumps({"key": key, "entry": entry}, sort_keys=True) + "\n")
