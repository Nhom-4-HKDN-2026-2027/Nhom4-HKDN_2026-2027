"""Shared retraining settings derived from the current project contract."""

from dataclasses import dataclass

SUPPORTED_VALIDATION_WINDOW_WEEKS = (1, 2, 4)


@dataclass(frozen=True, slots=True)
class RetrainingConfig:
    """Contract-level settings; data paths and adapter details stay configurable."""

    model_name: str = "pm25_forecasting"
    experiment_name: str = "pm25_forecasting"
    model_alias: str = "champion"
    artifact_store_uri: str = "s3://models/"

    training_window_days: int = 365
    validation_window_days: int | None = None
    label_delay_hours: int = 1
    minimum_training_samples: int = 720
    scheduled_interval_days: int = 7
    drift_cooldown_hours: int = 24

    minimum_mae_improvement_pct: float = 2.0
    maximum_rmse_increase_pct: float = 1.0
    serving_latency_limit_ms: float = 500.0
    validation_window_weeks: int | None = None

    def __post_init__(self) -> None:
        if self.validation_window_weeks is not None:
            if (
                type(self.validation_window_weeks) is not int
                or self.validation_window_weeks not in SUPPORTED_VALIDATION_WINDOW_WEEKS
            ):
                raise ValueError("validation_window_weeks must be one of (1, 2, 4)")
            derived_days = self.validation_window_weeks * 7
            if self.validation_window_days is None:
                object.__setattr__(self, "validation_window_days", derived_days)
            elif (
                type(self.validation_window_days) is not int
                or self.validation_window_days != derived_days
            ):
                raise ValueError("Conflicting validation_window_weeks and validation_window_days")
        elif self.validation_window_days is None:
            object.__setattr__(self, "validation_window_days", 7)

        positive_int_fields = (
            "training_window_days",
            "validation_window_days",
            "minimum_training_samples",
            "scheduled_interval_days",
            "drift_cooldown_hours",
        )
        for field_name in positive_int_fields:
            value = getattr(self, field_name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{field_name} must be greater than zero")

        if type(self.label_delay_hours) is not int or self.label_delay_hours < 0:
            raise ValueError("label_delay_hours cannot be negative")

        if self.minimum_mae_improvement_pct < 0:
            raise ValueError("minimum_mae_improvement_pct cannot be negative")
        if self.maximum_rmse_increase_pct < 0:
            raise ValueError("maximum_rmse_increase_pct cannot be negative")
        if self.serving_latency_limit_ms <= 0:
            raise ValueError("serving_latency_limit_ms must be greater than zero")
