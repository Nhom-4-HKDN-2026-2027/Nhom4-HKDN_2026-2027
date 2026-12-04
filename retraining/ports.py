"""Ports (interfaces) that will be implemented by Data, AI and MLOps adapters."""

from datetime import datetime, timedelta
from typing import Any, Protocol

from retraining.config import RetrainingConfig
from retraining.types import (
    EvaluationResult,
    RegisteredCandidate,
    RetrainingRequest,
    TrainingArtifact,
)


class DataProvider(Protocol):
    def load_training_data(self, *, config: RetrainingConfig, as_of: datetime) -> Any:
        """Load and prepare the agreed training dataset."""


class Trainer(Protocol):
    def train(
        self,
        dataset: Any,
        *,
        config: RetrainingConfig,
        request: RetrainingRequest,
    ) -> TrainingArtifact:
        """Train using the AI team's official training interface."""


class ModelRegistry(Protocol):
    def get_champion_version(self, *, model_name: str, alias: str) -> str | None:
        """Return the version currently assigned to the Champion alias."""

    def register_candidate(
        self,
        artifact: TrainingArtifact,
        *,
        config: RetrainingConfig,
    ) -> RegisteredCandidate:
        """Register a model version without changing the Champion alias."""

    def promote(self, *, model_name: str, alias: str, version: str) -> None:
        """Assign the alias to an already evaluated Candidate."""

    def restore_alias(
        self,
        *,
        model_name: str,
        alias: str,
        previous_version: str | None,
    ) -> None:
        """Restore the previous alias target; None means remove the alias."""


class CandidateEvaluator(Protocol):
    def evaluate(
        self,
        candidate: RegisteredCandidate,
        *,
        champion_version: str | None,
        config: RetrainingConfig,
    ) -> EvaluationResult:
        """Evaluate on the agreed chronological test set and return all gates."""


class ServingReloader(Protocol):
    def reload(self, *, expected_version: str) -> str:
        """Reload the serving model and return the version actually loaded."""


class CooldownStore(Protocol):
    def try_acquire(self, *, now: datetime, cooldown: timedelta) -> bool:
        """Atomically acquire the drift cooldown; False means still cooling down."""


class RunLogger(Protocol):
    def record(self, record: Any) -> None:
        """Persist or emit one retraining-run record."""


class FailureAlerter(Protocol):
    def notify_failure(self, *, run_id: str, message: str) -> None:
        """Notify the configured alert destination without changing run outcome."""
