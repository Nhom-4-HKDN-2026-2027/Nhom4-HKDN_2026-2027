"""OpenTelemetry metrics từ kết quả chạy retraining."""

import logging
import math
from threading import Lock

from opentelemetry.metrics import Meter

from retraining.ports import RunLogger
from retraining.types import RetrainingRunRecord, RunStatus, TriggerType

logger = logging.getLogger(__name__)


class RetrainingMetrics:
    def __init__(
        self,
        meter: Meter,
        *,
        model_name: str,
        policy: str,
        environment: str = "replay",
    ) -> None:
        values = {
            "model_name": model_name,
            "policy": policy,
            "environment": environment,
        }
        if any(not isinstance(value, str) or not value.strip() for value in values.values()):
            raise ValueError("Metric labels must be nonempty strings")

        self.attributes = {key: value.strip() for key, value in values.items()}
        self._cpu = meter.create_counter(
            "model_retrain_cpu",
            unit="s",
            description="Process CPU cost of non-skipped workflows",
        )
        self._runs = meter.create_counter(
            "model_retraining_runs",
            description="Non-skipped retraining workflow attempts",
        )
        self._promotions = meter.create_counter(
            "model_retrain",
            description="Successful promotions and serving reloads",
        )
        self._seen: set[str] = set()
        self._lock = Lock()

        self._cpu.add(0, self.attributes)
        self._promotions.add(0, self.attributes)

    def record(self, record: RetrainingRunRecord) -> bool:
        if not isinstance(record.run_id, str) or not record.run_id.strip():
            raise ValueError("run_id is required")
        if record.status not in {status.value for status in RunStatus}:
            raise ValueError("Unknown run status")
        if record.trigger_type not in {trigger.value for trigger in TriggerType}:
            raise ValueError("Unknown trigger_type")
        if not isinstance(record.promoted, bool):
            raise ValueError("promoted must be a boolean")
        if record.promoted and record.status != RunStatus.SUCCEEDED.value:
            raise ValueError("Only succeeded records can have promoted=true")

        if record.status == RunStatus.SKIPPED.value:
            return False

        cpu = record.cpu_seconds
        if isinstance(cpu, bool) or not isinstance(cpu, (int, float)):
            raise ValueError("cpu_seconds must be a finite nonnegative number")
        if not math.isfinite(cpu) or cpu < 0:
            raise ValueError("cpu_seconds must be a finite nonnegative number")

        with self._lock:
            if record.run_id in self._seen:
                return False

            self._seen.add(record.run_id)
            self._cpu.add(cpu, self.attributes)
            self._runs.add(
                1,
                {
                    **self.attributes,
                    "status": record.status,
                    "trigger_type": record.trigger_type,
                },
            )
            if record.promoted:
                self._promotions.add(1, self.attributes)

        return True


class MetricsRunLogger:
    """Giữ logger hiện có và bổ sung việc ghi metric."""

    def __init__(
        self,
        sink: RunLogger,
        observer: RetrainingMetrics,
    ) -> None:
        self.sink = sink
        self.observer = observer

    def record(self, record: RetrainingRunRecord) -> None:
        try:
            self.sink.record(record)
        finally:
            try:
                self.observer.record(record)
            except Exception:
                logger.exception(
                    "Could not emit retraining metrics for run %s",
                    record.run_id,
                )


class TrainingMetrics:
    """CPU của các lượt train hoàn tất và có số đo từ train.py."""

    def __init__(self, meter, *, model_name, policy, environment="replay"):
        self.attributes = {
            "model_name": model_name,
            "policy": policy,
            "environment": environment,
        }
        self._duration = meter.create_histogram(
            "model_retrain_duration",
            unit="s",
            description="Training process CPU seconds measured by train.py",
        )
        self._seen = set()
        self._lock = Lock()

    def record_artifact(self, artifact):
        cpu = artifact.metadata.get("metrics", {}).get("train_cpu_seconds")
        if (
            isinstance(cpu, bool)
            or not isinstance(cpu, (int, float))
            or not math.isfinite(cpu)
            or cpu < 0
        ):
            raise ValueError("Missing or invalid train_cpu_seconds")
        if not isinstance(artifact.run_id, str) or not artifact.run_id.strip():
            raise ValueError("Missing training run_id")

        with self._lock:
            if artifact.run_id in self._seen:
                return False
            self._seen.add(artifact.run_id)
            self._duration.record(cpu, self.attributes)
        return True


class ObservedTrainer:
    """Giữ trainer hiện có, bổ sung metric sau khi train hoàn tất."""

    def __init__(self, trainer, observer):
        self.trainer = trainer
        self.observer = observer

    def train(self, dataset, *, config, request):
        artifact = self.trainer.train(
            dataset,
            config=config,
            request=request,
        )
        try:
            self.observer.record_artifact(artifact)
        except Exception:
            logger.exception(
                "Could not emit training CPU for run %s",
                artifact.run_id,
            )
        return artifact
