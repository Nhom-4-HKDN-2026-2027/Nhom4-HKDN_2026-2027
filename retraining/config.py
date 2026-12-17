"""Shared retraining settings derived from the current project contract."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RetrainingConfig:
    """Contract-level settings; data paths and adapter details stay configurable."""

    model_name: str = "pm25_forecasting"
    experiment_name: str = "pm25_forecasting"
    model_alias: str = "champion"
    artifact_store_uri: str = "s3://models/"

    training_window_days: int = 365
    validation_window_days: int = 7
    label_delay_hours: int = 1
    minimum_training_samples: int = 720
    scheduled_interval_days: int = 7
    drift_cooldown_hours: int = 24

    minimum_mae_improvement_pct: float = 2.0
    maximum_rmse_increase_pct: float = 1.0
    serving_latency_limit_ms: float = 500.0

    def __post_init__(self) -> None:
        positive_int_fields = (
            "training_window_days",
            "validation_window_days",
            "minimum_training_samples",
            "scheduled_interval_days",
            "drift_cooldown_hours",
        )
        for field_name in positive_int_fields:
            if getattr(self, field_name) <= 0:
                raise ValueError(f"{field_name} must be greater than zero")

        if self.label_delay_hours < 0:
            raise ValueError("label_delay_hours cannot be negative")

        if self.minimum_mae_improvement_pct < 0:
            raise ValueError("minimum_mae_improvement_pct cannot be negative")
        if self.maximum_rmse_increase_pct < 0:
            raise ValueError("maximum_rmse_increase_pct cannot be negative")
        if self.serving_latency_limit_ms <= 0:
            raise ValueError("serving_latency_limit_ms must be greater than zero")
