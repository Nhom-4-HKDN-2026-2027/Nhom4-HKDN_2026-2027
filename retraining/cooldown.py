"""Cooldown implementations.

InMemoryCooldownStore is intended for unit tests and fast in-process wiring.
FileCooldownStore persists the last retraining timestamp as JSON on disk so
cooldown state survives process restarts.
"""

import json
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from threading import Lock


def _validate_inputs(now: datetime, cooldown: timedelta) -> None:
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be timezone-aware")
    if cooldown.total_seconds() <= 0:
        raise ValueError("cooldown must be greater than zero")


class InMemoryCooldownStore:
    """Thread-safe process-local cooldown store; it resets when the process restarts."""

    def __init__(self) -> None:
        self._last_acquired_at: datetime | None = None
        self._lock = Lock()

    def try_acquire(self, *, now: datetime, cooldown: timedelta) -> bool:
        _validate_inputs(now, cooldown)

        with self._lock:
            if self._last_acquired_at is not None:
                elapsed = now - self._last_acquired_at
                if elapsed < cooldown:
                    return False
            self._last_acquired_at = now
            return True


class FileCooldownStore:
    """Thread-safe JSON-backed cooldown store that persists state across restarts."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._lock = Lock()

    def _read_last_acquired_at(self) -> datetime | None:
        if not self.path.is_file():
            return None
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        raw_ts = payload.get("last_acquired_at")
        if not raw_ts:
            return None
        parsed = datetime.fromisoformat(raw_ts)
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError("Persisted last_acquired_at must be timezone-aware")
        return parsed

    def _write_last_acquired_at(self, timestamp: datetime) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"last_acquired_at": timestamp.isoformat()}, indent=2) + "\n"
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=self.path.parent,
            delete=False,
        ) as tmp:
            tmp.write(payload)
            tmp_path = Path(tmp.name)
        tmp_path.replace(self.path)

    def try_acquire(self, *, now: datetime, cooldown: timedelta) -> bool:
        _validate_inputs(now, cooldown)

        with self._lock:
            last_acquired_at = self._read_last_acquired_at()
            if last_acquired_at is not None and (now - last_acquired_at) < cooldown:
                return False
            self._write_last_acquired_at(now)
            return True
