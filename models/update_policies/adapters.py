"""Dataset and model trainer adapters."""

import hashlib
import pickle
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from math import isfinite


def require_aware(timestamp: datetime) -> None:
    if (
        not isinstance(timestamp, datetime)
        or timestamp.tzinfo is None
        or timestamp.utcoffset() is None
    ):
        raise ValueError("Timezone-aware timestamp required")


@dataclass(frozen=True, slots=True)
class StreamSample:
    """One observation and its eventual label."""

    sample_id: str
    forecast_at: datetime
    label_available_at: datetime
    features: tuple
    actual: float
    baseline: float | None

    def __post_init__(self) -> None:
        require_aware(self.forecast_at)
        require_aware(self.label_available_at)

        if not isinstance(self.sample_id, str) or not self.sample_id.strip():
            raise ValueError("Sample ID required")

        if self.label_available_at < self.forecast_at:
            raise ValueError("Label precedes forecast")

        if not isinstance(self.features, tuple) or not self.features:
            raise ValueError("Features must be a non-empty tuple")

        if not isfinite(self.actual):
            raise ValueError("Non-finite actual value")

        if self.baseline is not None and not isfinite(self.baseline):
            raise ValueError("Non-finite baseline")


@dataclass(frozen=True, slots=True)
class TrainingExample:
    """Only data explicitly released for model fitting."""

    sample_id: str
    features: tuple
    actual: float
    forecast_at: datetime
    label_available_at: datetime


class TrainerAdapter(ABC):
    """Independent training and batch prediction interface."""

    dataset: str
    feature_schema: tuple[str, ...]
    requires_validation = False
    last_fit_cpu_seconds: float | None = None

    @abstractmethod
    def fit(
        self,
        examples: tuple[TrainingExample, ...],
    ) -> object:
        """Return a freshly fitted estimator."""

    @abstractmethod
    def predict(
        self,
        estimator: object,
        features: tuple[tuple, ...],
    ) -> tuple[float, ...]:
        """Predict without fitting or observing actual labels."""

    def fit_with_validation(
        self,
        training: tuple[TrainingExample, ...],
        validation: tuple[TrainingExample, ...],
        *,
        decision_at: datetime,
        training_window_days: int,
        validation_window_days: int,
        min_training_samples: int,
    ) -> object:
        """Optional interface for validation-aware trainers."""
        raise NotImplementedError("This adapter does not implement validation-aware training")

    def fingerprint(self, estimator: object) -> str:
        """Detect unintended estimator mutation."""
        payload = pickle.dumps(
            estimator,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
        return hashlib.sha256(payload).hexdigest()


def to_training_example(
    sample: StreamSample,
    decision_at: datetime,
) -> TrainingExample:
    """Release a label only after it becomes available."""
    require_aware(decision_at)

    if sample.label_available_at > decision_at:
        raise ValueError("Future label cannot enter training")

    return TrainingExample(
        sample_id=sample.sample_id,
        features=sample.features,
        actual=sample.actual,
        forecast_at=sample.forecast_at,
        label_available_at=sample.label_available_at,
    )
