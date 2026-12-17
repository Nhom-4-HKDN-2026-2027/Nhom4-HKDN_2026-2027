"""Consume Watchdog drift_events.jsonl records and dispatch them to RetrainingOrchestrator."""

import json
import tempfile
from pathlib import Path

from retraining.orchestrator import RetrainingOrchestrator
from retraining.types import RetrainingOutcome, RetrainingRequest


class DriftEventDispatcher:
    """Read drift events from a JSONL file and invoke RetrainingOrchestrator once per event_id."""

    def __init__(
        self,
        orchestrator: RetrainingOrchestrator,
        *,
        state_file: Path | str | None = None,
    ) -> None:
        self.orchestrator = orchestrator
        self.state_file = Path(state_file) if state_file is not None else None

    def _load_processed_ids(self) -> set[str]:
        if self.state_file is None or not self.state_file.is_file():
            return set()
        payload = json.loads(self.state_file.read_text(encoding="utf-8"))
        return {str(item) for item in payload.get("processed_event_ids", [])}

    def _save_processed_ids(self, processed_ids: set[str]) -> None:
        if self.state_file is None:
            return
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"processed_event_ids": sorted(processed_ids)}, indent=2) + "\n"
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=self.state_file.parent,
            delete=False,
        ) as tmp:
            tmp.write(payload)
            tmp_path = Path(tmp.name)
        tmp_path.replace(self.state_file)

    def dispatch_file(self, events_path: Path | str) -> list[RetrainingOutcome]:
        path = Path(events_path)
        if not path.is_file():
            return []

        raw_text = path.read_text(encoding="utf-8").strip()
        if not raw_text:
            return []

        if raw_text.startswith("["):
            payloads = json.loads(raw_text)
        else:
            payloads = [json.loads(line) for line in raw_text.splitlines() if line.strip()]

        processed_ids = self._load_processed_ids()
        outcomes: list[RetrainingOutcome] = []

        for payload in payloads:
            request = RetrainingRequest.from_drift_event(payload)
            if request.event_id and request.event_id in processed_ids:
                continue

            outcome = self.orchestrator.run(request)
            outcomes.append(outcome)
            if request.event_id:
                processed_ids.add(request.event_id)
                self._save_processed_ids(processed_ids)

        return outcomes
