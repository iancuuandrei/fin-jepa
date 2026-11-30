"""Fault-tolerant atomic writes, exponential-backoff HTTP, ZIP checks, pause guards, and ledgers."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import random
import signal
import time
import urllib.error
import urllib.request
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from types import FrameType
from typing import Any


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in streaming 1 MiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_bytes(path: Path | str, payload: bytes) -> Path:
    """Write bytes atomically via sibling temp file + fsync + os.replace."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dest)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return dest


def atomic_write_json(path: Path | str, obj: Any) -> Path:
    """Serialize JSON atomically so disconnects/preemptions never corrupt state files."""
    encoded = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return atomic_write_bytes(path, encoded)


def verify_zip_integrity(path: Path | str) -> bool:
    """Return True iff path exists, is non-empty, and passes CRC check (zipfile.testzip)."""
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return False
    try:
        with zipfile.ZipFile(p, "r") as zf:
            if not zf.namelist():
                return False
            return zf.testzip() is None
    except (zipfile.BadZipFile, OSError):
        return False


def fetch_with_retry(
    url: str,
    *,
    max_retries: int = 6,
    base_delay_s: float = 1.0,
    max_delay_s: float = 45.0,
    timeout_s: float = 45.0,
    allow_404: bool = False,
    user_agent: str = "fin-jepa-research/0.1",
) -> bytes | None:
    """Download URL bytes with exponential backoff, jitter, and Retry-After support.

    Returns ``None`` if ``allow_404=True`` and server responds with HTTP 404.
    Retries transient HTTP 429/5xx, socket timeouts, and URLErrors.
    """
    retryable_codes = {408, 425, 429, 500, 502, 503, 504}
    last_exc: Exception | None = None

    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, headers={"User-Agent": user_agent})
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data: bytes = resp.read()
                return data
        except urllib.error.HTTPError as exc:
            if allow_404 and exc.code == 404:
                return None
            if exc.code not in retryable_codes or attempt == max_retries:
                raise
            last_exc = exc
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            if retry_after is not None:
                try:
                    delay = min(float(retry_after), max_delay_s)
                except ValueError:
                    delay = min(base_delay_s * (2.0**attempt), max_delay_s)
            else:
                delay = min(base_delay_s * (2.0**attempt), max_delay_s)
            time.sleep(delay * (0.75 + 0.5 * random.random()))
        except (urllib.error.URLError, TimeoutError, ConnectionResetError, OSError) as exc:
            if attempt == max_retries:
                raise
            last_exc = exc
            delay = min(base_delay_s * (2.0**attempt), max_delay_s)
            time.sleep(delay * (0.75 + 0.5 * random.random()))

    if last_exc is not None:
        raise last_exc
    return None


class PauseSignalGuard:
    """Intercept SIGINT/SIGTERM to trigger clean, atomic pause instead of abrupt corruption.

    Usage:
        with PauseSignalGuard() as guard:
            for item in work:
                if guard.pause_requested:
                    save_state()
                    break
                process(item)
    """

    def __init__(self) -> None:
        self.pause_requested = False
        self.signal_received: int | None = None
        self._prev_sigint: Any = None
        self._prev_sigterm: Any = None

    def _handler(self, signum: int, _frame: FrameType | None) -> None:
        self.pause_requested = True
        self.signal_received = signum

    def __enter__(self) -> PauseSignalGuard:
        try:
            self._prev_sigint = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, self._handler)
        except ValueError:
            self._prev_sigint = None
        if hasattr(signal, "SIGTERM"):
            try:
                self._prev_sigterm = signal.getsignal(signal.SIGTERM)
                signal.signal(signal.SIGTERM, self._handler)
            except ValueError:
                self._prev_sigterm = None
        return self

    def __exit__(self, *_exc: object) -> None:
        if self._prev_sigint is not None:
            with contextlib.suppress(ValueError):
                signal.signal(signal.SIGINT, self._prev_sigint)
        if self._prev_sigterm is not None and hasattr(signal, "SIGTERM"):
            with contextlib.suppress(ValueError):
                signal.signal(signal.SIGTERM, self._prev_sigterm)


class ResumableLedger:
    """Atomic JSON progress ledger enabling pause-and-resume across days, months, or jobs."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.entries: dict[str, dict[str, Any]] = {}
        self.load()

    def load(self) -> None:
        if self.path.exists():
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self.entries = dict(raw)

    def save(self) -> None:
        atomic_write_json(self.path, self.entries)

    def status(self, key: str) -> str:
        item = self.entries.get(key)
        return str(item.get("status", "pending")) if item else "pending"

    def is_done(self, key: str, *, verify_file: Path | None = None) -> bool:
        item = self.entries.get(key)
        if not item or item.get("status") != "done":
            return False
        if verify_file is not None:
            if not verify_file.exists():
                return False
            expected_sha = item.get("sha256")
            if expected_sha and sha256_file(verify_file) != expected_sha:
                return False
        return True

    def mark(
        self,
        key: str,
        status: str,
        *,
        file_path: Path | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        record: dict[str, Any] = {
            "status": status,
            "updated_at_utc": datetime.now(tz=UTC).isoformat(),
        }
        if file_path is not None and file_path.exists():
            record["path"] = str(file_path)
            record["bytes"] = int(file_path.stat().st_size)
            record["sha256"] = sha256_file(file_path)
        if extra:
            record.update(extra)
        self.entries[key] = record
        self.save()
