"""Append-only, hash-chained audit log (SYS-04) with exactly-once semantics (SYS-01).

Every record embeds the hash of its predecessor, so editing, deleting, inserting or
re-ordering any record breaks verification. Replaying the file on open rebuilds the
`seen` index, so exactly-once survives restarts. Single-writer by design: an exclusive lock on `<log>.lock`
(fcntl on POSIX, msvcrt on Windows). A separate lock file is used so verify() can still read the log.

Known limit (documented in SUBMISSION.md): deleting the *tail* of the file leaves a valid
shorter chain; publish/anchor the head hash externally and pass it as `expect_head`.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from enum import Enum

try:                                    # POSIX
    import fcntl
except ImportError:                     # pragma: no cover
    fcntl = None
try:                                    # Windows
    import msvcrt
except ImportError:
    msvcrt = None

GENESIS = "0" * 64


def _try_lock(f) -> bool:
    """Take an exclusive, non-blocking lock on an open lock file; False if someone else holds it."""
    if fcntl is not None:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            return False
    if msvcrt is not None:                                    # pragma: no cover (Windows only)
        try:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False
    return True                                               # pragma: no cover (no locking primitive)


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _digest(body: dict) -> str:
    return hashlib.sha256(canonical(body).encode()).hexdigest()


class Outcome(str, Enum):
    APPENDED = "appended"
    DUPLICATE = "duplicate"          # same call_id, same content  -> ignored (exactly-once)
    CONFLICT = "conflict"            # same call_id, DIFFERENT content -> first wins, conflict recorded


class ChainError(Exception):
    pass


@dataclass(frozen=True)
class VerifyReport:
    ok: bool
    records: int
    head: str
    error: str | None = None


def _check_record(rec: dict, index: int, prev: str) -> str:
    if rec.get("i") != index:
        raise ChainError(f"record {index}: bad index {rec.get('i')!r}")
    if rec.get("prev") != prev:
        raise ChainError(f"record {index}: broken link to previous record")
    claimed = rec.get("hash")
    body = {k: v for k, v in rec.items() if k != "hash"}
    if claimed != _digest(body):
        raise ChainError(f"record {index}: content hash mismatch (tampered)")
    return claimed


class AuditLog:
    def __init__(self, path: str, fsync_every: int = 0) -> None:
        self.path = path
        self._fsync_every = fsync_every
        self._since_sync = 0
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._lock_path = path + ".lock"
        self._lock_f = open(self._lock_path, "a+")
        if not _try_lock(self._lock_f):
            self._lock_f.close()
            raise ChainError("audit log is locked by another writer")
        # newline="\n": identical bytes on every OS, so the chain head is platform-independent
        self._f = open(path, "a+", encoding="utf-8", newline="\n")
        self._seen: dict[str, str] = {}
        self._agent_ok: set[str] = set()                          # calls with a successful agent review
        self._conflicts: set[tuple[str, str]] = set()
        self._count = 0
        self._head = GENESIS
        self._replay()

    # ------------------------------------------------------------------ replay
    def _replay(self) -> None:
        self._f.seek(0)
        for line in self._f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError as exc:
                raise ChainError(f"record {self._count}: unreadable line") from exc
            self._head = _check_record(rec, self._count, self._head)
            if rec["type"] == "verdict":
                self._seen[rec["call_id"]] = rec["content_hash"]
            elif rec["type"] == "conflict":
                self._conflicts.add((rec["call_id"], rec["content_hash"]))
            elif rec["type"] == "agent" and rec.get("status") == "ok":
                self._agent_ok.add(rec["call_id"])
            self._count += 1
        self._f.seek(0, os.SEEK_END)

    # ------------------------------------------------------------------ append
    def _write(self, body: dict) -> None:
        body = {"i": self._count, **body, "prev": self._head}
        rec = {**body, "hash": _digest(body)}
        self._f.write(canonical(rec) + "\n")
        self._head = rec["hash"]
        self._count += 1
        self._since_sync += 1
        if self._fsync_every and self._since_sync >= self._fsync_every:
            self.flush(sync=True)

    def append_verdict(self, call_id: str, content_hash: str, ruleset: str,
                       violations: list[list]) -> Outcome:
        known = self._seen.get(call_id)
        if known is None:
            self._write({"type": "verdict", "call_id": call_id, "content_hash": content_hash,
                         "ruleset": ruleset, "violations": violations})
            self._seen[call_id] = content_hash
            return Outcome.APPENDED
        if known == content_hash:
            return Outcome.DUPLICATE
        if (call_id, content_hash) not in self._conflicts:
            self._write({"type": "conflict", "call_id": call_id, "content_hash": content_hash,
                         "first_content_hash": known})
            self._conflicts.add((call_id, content_hash))
        return Outcome.CONFLICT

    _AGENT_RESERVED = {"i", "prev", "hash", "type", "call_id", "content_hash"}

    def append_agent(self, call_id: str, content_hash: str, record: dict) -> Outcome:
        """Append an agent-review record for an already audited call.

        * a successful (status "ok") review is recorded exactly once per call_id (else DUPLICATE);
        * failed attempts are recorded every time (an honest history) and never block a later success;
        * the call content must match the audited content (else CONFLICT, nothing written).
        """
        known = self._seen.get(call_id)
        if known is None:
            raise ValueError("no verdict recorded for this call; run the audit first")
        if known != content_hash:
            return Outcome.CONFLICT
        if self._AGENT_RESERVED & set(record):
            raise ValueError("agent record uses reserved keys")
        ok = record.get("status") == "ok"
        if ok and call_id in self._agent_ok:
            return Outcome.DUPLICATE
        self._write({"type": "agent", "call_id": call_id, "content_hash": content_hash, **record})
        if ok:
            self._agent_ok.add(call_id)
        return Outcome.APPENDED

    def known_hash(self, call_id: str) -> str | None:
        return self._seen.get(call_id)

    def agent_done(self, call_id: str) -> bool:
        return call_id in self._agent_ok

    # ------------------------------------------------------------------ misc
    def flush(self, sync: bool = False) -> None:
        self._f.flush()
        if sync:
            os.fsync(self._f.fileno())
        self._since_sync = 0

    @property
    def head(self) -> str:
        return self._head

    @property
    def records(self) -> int:
        return self._count

    def has(self, call_id: str) -> bool:
        return call_id in self._seen

    def unique_calls(self) -> int:
        return len(self._seen)

    def close(self) -> None:
        if not self._f.closed:
            self.flush(sync=True)
            self._f.close()
        if not self._lock_f.closed:
            self._lock_f.close()                                  # releases the lock
            try:
                os.remove(self._lock_path)
            except OSError:
                pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def verify(path: str, expect_head: str | None = None) -> VerifyReport:
    """Independently re-verify a log file (does not need the writer lock)."""
    prev, n = GENESIS, 0
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                prev = _check_record(json.loads(line), n, prev)
                n += 1
    except (ChainError, ValueError) as exc:
        return VerifyReport(False, n, prev, str(exc))
    if expect_head is not None and expect_head != prev:
        return VerifyReport(False, n, prev, "head hash differs from the anchored head (truncation/rewrite)")
    return VerifyReport(True, n, prev)
