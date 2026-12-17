"""Typed values exchanged between the orchestrator and its adapters."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any


class TriggerType(StrEnum):
    SCHEDULED = "scheduled"
    DRIFT = "drift"


class RunStatus(StrEnum):
    SKIPPED = "skipped"
    SUCCEEDED = "succeeded"
    REJECTED = "rejected"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class RetrainingRequest:
    trigger_type: TriggerType
    requested_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    event_id: str | None = None
    trigger_retraining: bool | None = None

    def __post_init__(self) -> None:
        if self.requested_at.tzinfo is None or self.requested_at.utcoffset() is None:
            raise ValueError("requested_at must be timezone-aware")
        if self.trigger_type is TriggerType.DRIFT and self.trigger_retraining is None:
            raise ValueError("Drift requests must include trigger_retraining")

    @classmethod
    def from_drift_event(cls, payload: dict[str, Any]) -> "RetrainingRequest":
        """Build a DRIFT RetrainingRequest from Watchdog JSONL or AI drift_event/1.0."""
        detected_at = payload.get("detected_at")
        window = payload.get("window")
        raw_ts = payload.get("requested_at") or payload.get("timestamp")
        if (not raw_ts or not str(raw_ts).strip()) and isinstance(detected_at, dict):
            raw_ts = detected_at.get("time")
        if (not raw_ts or not str(raw_ts).strip()) and isinstance(window, dict):
            raw_ts = window.get("end_time")
        if not raw_ts or not str(raw_ts).strip():
            raise ValueError(
                "Drift event must include requested_at, timestamp, or detected_at.time"
            )

        normalized = str(raw_ts).strip().replace("Z", "+00:00")
        parsed_ts = datetime.fromisoformat(normalized)
        if parsed_ts.tzinfo is None or parsed_ts.utcoffset() is None:
            parsed_ts = parsed_ts.replace(tzinfo=timezone.utc)
        else:
            parsed_ts = parsed_ts.astimezone(timezone.utc)

        retrain_block = payload.get("retrain")
        trigger_flag = payload.get("trigger_retraining")
        if trigger_flag is None and isinstance(retrain_block, dict) and "trigger" in retrain_block:
            trigger_flag = retrain_block.get("trigger")
        if trigger_flag is None:
            if payload.get("schema_version") == "drift_event/1.0":
                raise ValueError("drift_event/1.0 payload must include retrain.trigger")
            trigger_flag = payload.get("event_type") == "drift_detected"

        return cls(
            trigger_type=TriggerType.DRIFT,
            requested_at=parsed_ts,
            event_id=str(payload["event_id"]) if payload.get("event_id") is not None else None,
            trigger_retraining=bool(trigger_flag),
        )


@dataclass(frozen=True, slots=True)
class TrainingArtifact:
    """Output from the AI training adapter before Registry registration."""

    run_id: str
    model_uri: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RegisteredCandidate:
    """A Candidate registered in MLflow but not assigned the Champion alias."""

    version: str
    run_id: str


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    accepted: bool
    summary: str
    metrics: dict[str, float] = field(default_factory=dict)
    checks: dict[str, bool] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RetrainingOutcome:
    run_id: str
    status: RunStatus
    promoted: bool
    candidate_version: str | None = None
    champion_before: str | None = None
    message: str = ""


@dataclass(frozen=True, slots=True)
class RetrainingRunRecord:
    run_id: str
    trigger_type: str
    requested_at: datetime
    started_at: datetime
    finished_at: datetime
    cpu_seconds: float
    status: str
    promoted: bool
    candidate_version: str | None = None
    champion_before: str | None = None
    event_id: str | None = None
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "trigger_type": self.trigger_type,
            "requested_at": self.requested_at.isoformat(),
            "started_at": self.started_at.isoformat(),
            "finished_at": self.finished_at.isoformat(),
            "cpu_seconds": self.cpu_seconds,
            "status": self.status,
            "promoted": self.promoted,
            "candidate_version": self.candidate_version,
            "champion_before": self.champion_before,
            "event_id": self.event_id,
            "error": self.error,
        }
