"""JSON Lines run logger for local replay and tests."""

import json
from pathlib import Path
from threading import Lock

from retraining.types import RetrainingRunRecord


class JsonlRunLogger:
    """Append one JSON record per attempted retraining run to an injected path."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = Lock()

    def record(self, record: RetrainingRunRecord) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record.as_dict(), ensure_ascii=False, sort_keys=True)
        with self._lock:
            with self.path.open("a", encoding="utf-8") as file:
                file.write(f"{line}\n")
