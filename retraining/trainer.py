"""Trainer adapter connecting models/train.py to the retraining orchestrator."""

import os
from datetime import timedelta, timezone
from typing import Any, Callable, Mapping

from retraining.config import RetrainingConfig
from retraining.types import RetrainingRequest, TrainingArtifact


def _default_train_model(train_data: Any, config: dict[str, Any]) -> dict[str, Any]:
    from models.train import train_model

    return train_model(train_data, config)


class TrainPyTrainer:
    """Invoke models/train.py::train_model and return a TrainingArtifact."""

    def __init__(
        self,
        *,
        tracking_uri: str | None = None,
        publish: bool = True,
        env: Mapping[str, str] | None = None,
        train_fn: Callable[[Any, dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self.tracking_uri = tracking_uri
        self.publish = publish
        self.env = dict(env) if env is not None else {}
        self.train_fn = train_fn or _default_train_model

    def train(
        self,
        dataset: Any,
        *,
        config: RetrainingConfig,
        request: RetrainingRequest,
    ) -> TrainingArtifact:
        effective_env = {**os.environ, **self.env}
        tracking_uri = self.tracking_uri or effective_env.get("MLFLOW_TRACKING_URI", "")

        requested_at_utc = request.requested_at.astimezone(timezone.utc)
        validation_end = (requested_at_utc - timedelta(hours=config.label_delay_hours)).replace(
            minute=0, second=0, microsecond=0
        )
        validation_start = validation_end - timedelta(days=config.validation_window_days)

        train_config: dict[str, Any] = {
            "publish": self.publish,
            "tracking_uri": tracking_uri,
            "validation_start": validation_start.isoformat(),
            "validation_end": validation_end.isoformat(),
            "training_window_days": config.training_window_days,
            "min_train_samples": config.minimum_training_samples,
        }

        previous_env: dict[str, str | None] = {}
        for key, value in self.env.items():
            previous_env[key] = os.environ.get(key)
            os.environ[key] = value
        try:
            result = self.train_fn(dataset, train_config)
        finally:
            for key, old_value in previous_env.items():
                if old_value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = old_value

        run_id = result.get("run_id")
        if not run_id:
            raise RuntimeError("train_model did not return a valid MLflow run_id")

        return TrainingArtifact(
            run_id=str(run_id),
            model_uri=result.get("model_uri"),
            metadata={
                "metrics": result.get("metrics", {}),
                "params": result.get("params", {}),
            },
        )
