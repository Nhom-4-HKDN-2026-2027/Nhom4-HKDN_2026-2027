"""Experiment metrics, CPU measurement and outputs."""

from dataclasses import dataclass
from datetime import datetime
from math import fsum, isfinite, sqrt


@dataclass(frozen=True, slots=True)
class PredictionRecord:
    sample_id: str
    forecast_at: datetime
    label_available_at: datetime
    model_version: str
    actual: float
    prediction: float
    baseline_prediction: float


@dataclass(frozen=True, slots=True)
class DriftEvent:
    timestamp: datetime
    event_index: int
    sample_ids: tuple[str, ...]
    detector: str
    model_version: str
    error: float | None
    cooldown_active: bool
    trigger_retraining: bool
    reason: str


@dataclass(frozen=True, slots=True)
class RetrainEvent:
    timestamp: datetime
    attempt_id: int
    candidate_version: str
    champion_before: str
    champion_after: str
    training_ids: tuple[str, ...]
    validation_ids: tuple[str, ...]
    training_succeeded: bool
    accepted: bool
    cpu_seconds: float
    reason: str
    validation_metrics: tuple[tuple[str, float], ...] = ()
    trigger_reason: str | None = None
    detector: str | None = None
    execution_started_at: datetime | None = None
    execution_finished_at: datetime | None = None
    training_start: datetime | None = None
    training_end: datetime | None = None
    validation_start: datetime | None = None
    validation_end: datetime | None = None
    fit_cpu_seconds: float | None = None
    candidate_evaluation_cpu_seconds: float | None = None
    outcome: str | None = None


@dataclass(frozen=True, slots=True)
class ReplayResult:
    dataset: str
    policy: str
    predictions: tuple[PredictionRecord, ...]
    drift_events: tuple[DriftEvent, ...]
    retrain_events: tuple[RetrainEvent, ...]
    metrics: dict[str, float]
    baseline_metrics: dict[str, float]
    total_cpu_seconds: float
    initial_training_cpu_seconds: float
    retraining_cpu_seconds: float
    initial_version: str
    final_version: str
    initial_fingerprint: str
    final_fingerprint: str
    initial_fit_cpu_seconds: float | None = None

    @property
    def retrain_count(self) -> int:
        return len(self.retrain_events)

    @property
    def accepted_updates(self) -> int:
        return sum(event.accepted for event in self.retrain_events)

    @property
    def rejected_updates(self) -> int:
        return sum(
            event.outcome == "rejected"
            if event.outcome is not None
            else event.training_succeeded and not event.accepted
            for event in self.retrain_events
        )

    @property
    def failed_updates(self) -> int:
        return sum(
            event.outcome == "failed" if event.outcome is not None else not event.training_succeeded
            for event in self.retrain_events
        )

    @property
    def sample_ids(self) -> tuple[str, ...]:
        return tuple(p.sample_id for p in self.predictions)


def calculate_metrics(
    dataset: str,
    actual: tuple[float, ...],
    predicted: tuple[float, ...],
) -> dict[str, float]:
    if not actual or len(actual) != len(predicted):
        raise ValueError("Invalid evaluation sample count")

    if any(not isfinite(x) for x in (*actual, *predicted)):
        raise ValueError("Non-finite evaluation values")

    if dataset == "beijing":
        if any(x < 0 for x in (*actual, *predicted)):
            raise ValueError("PM2.5 must be non-negative")

        errors = tuple(abs(a - p) for a, p in zip(actual, predicted, strict=True))

        return {
            "mae": fsum(errors) / len(errors),
            "rmse": sqrt(fsum(e * e for e in errors) / len(errors)),
        }

    if dataset == "elec2":
        if any(x not in (0, 1) for x in (*actual, *predicted)):
            raise ValueError("Elec2 requires binary labels")

        return {
            "accuracy": sum(a == p for a, p in zip(actual, predicted, strict=True)) / len(actual),
        }

    raise ValueError("Unsupported dataset")


def compare_results(
    results: tuple[ReplayResult, ...],
) -> list[dict]:
    """Compare only identical evaluation populations."""
    if not results:
        raise ValueError("No replay results")

    reference = results[0]

    reference_rows = tuple(
        (
            p.sample_id,
            p.forecast_at,
            p.actual,
            p.baseline_prediction,
        )
        for p in reference.predictions
    )

    rows = []

    for result in results:
        current_rows = tuple(
            (
                p.sample_id,
                p.forecast_at,
                p.actual,
                p.baseline_prediction,
            )
            for p in result.predictions
        )

        if result.dataset != reference.dataset or current_rows != reference_rows:
            raise ValueError("Evaluation populations differ")

        rows.append(
            {
                "dataset": result.dataset,
                "policy": result.policy,
                **result.metrics,
                "retrain_count": result.retrain_count,
                "accepted_updates": result.accepted_updates,
                "rejected_updates": result.rejected_updates,
                "failed_updates": result.failed_updates,
                "raw_drift_count": len(result.drift_events),
                "total_cpu_seconds": result.total_cpu_seconds,
                "initial_training_cpu_seconds": result.initial_training_cpu_seconds,
                "retraining_cpu_seconds": result.retraining_cpu_seconds,
            }
        )

    return rows


# CASE 10H — Evaluator handoff, PR55 revision 926af9b.

BEIJING_POLICY_NAMES = {
    "NoUpdatePolicy": "No update",
    "PeriodicPolicy": "Weekly",
    "DriftTriggeredPolicy": "Drift-triggered",
    "HybridPolicy": "Periodic + drift",
}

PREDICTION_COLUMNS = (
    "run_id",
    "policy",
    "label_delay_hours",
    "seed",
    "prediction_id",
    "forecast_time",
    "label_available_time",
    "y_true",
    "y_pred",
    "y_pred_persistence",
)

RUN_COLUMNS = (
    "run_id",
    "policy",
    "label_delay_hours",
    "seed",
    "retrain_count",
    "initial_train_cpu_seconds",
    "retrain_cpu_seconds",
)


def build_beijing_evaluator_tables(
    runs,
    *,
    allow_incomplete_matrix=False,
):
    """Convert measured Beijing replays to the evaluator CSV schema.

    Each input is (run_id, label_delay_hours, seed, ReplayResult).
    Delay is additional to the one-hour forecast horizon.
    This interpretation remains provisional pending team approval.
    """
    from datetime import timedelta

    import pandas as pd

    from models.update_policies.adapters import require_aware

    prediction_rows = []
    run_rows = []
    run_ids = set()
    combinations = set()
    reference_population = None

    for run_id, delay, seed, result in runs:
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("Invalid run ID")

        if run_id in run_ids:
            raise ValueError("Duplicate run ID")

        if type(delay) is not int or delay not in (0, 24, 72):
            raise ValueError("Unsupported label delay")

        if type(seed) is not int or seed != 42:
            raise ValueError("Unsupported seed")

        if result.dataset != "beijing":
            raise ValueError("Beijing evaluator only")

        policy_name = {
            "ExternalDriftPolicy": "DriftTriggeredPolicy",
            "ExternalHybridPolicy": "HybridPolicy",
            "K2OpportunityPolicy": "DriftTriggeredPolicy",
            "K2OpportunityHybridPolicy": "HybridPolicy",
        }.get(result.policy, result.policy)
        if policy_name not in BEIJING_POLICY_NAMES:
            raise ValueError("Unsupported evaluator policy")

        policy = BEIJING_POLICY_NAMES[policy_name]
        combination = (policy, delay, seed)

        if combination in combinations:
            raise ValueError("Duplicate policy-delay-seed combination")

        if not result.predictions:
            raise ValueError("Empty predictions")

        if result.failed_updates:
            raise ValueError("Failed training attempts require investigation")

        if result.retrain_count != (
            result.accepted_updates + result.rejected_updates + result.failed_updates
        ):
            raise ValueError("Retraining count mismatch")

        if policy == "No update" and result.retrain_count:
            raise ValueError("Frozen policy contains retraining")

        cpu_values = (
            result.initial_training_cpu_seconds,
            result.retraining_cpu_seconds,
            result.total_cpu_seconds,
        )

        if any(not isfinite(v) or v < 0 for v in cpu_values):
            raise ValueError("Invalid CPU measurement")

        if sum(cpu_values[:2]) > cpu_values[2] + 1e-8:
            raise ValueError("CPU accounting mismatch")

        run_ids.add(run_id)
        combinations.add(combination)

        population = {}

        for record in result.predictions:
            require_aware(record.forecast_at)
            require_aware(record.label_available_at)

            if record.label_available_at - record.forecast_at != timedelta(hours=1 + delay):
                raise ValueError("Label availability mismatch")

            if not isinstance(record.sample_id, str) or not record.sample_id.strip():
                raise ValueError("Invalid prediction ID")

            if record.sample_id in population:
                raise ValueError("Duplicate prediction ID")

            values = (
                record.actual,
                record.prediction,
                record.baseline_prediction,
            )

            if any(not isfinite(v) or v < 0 for v in values):
                raise ValueError("Invalid PM2.5 prediction value")

            population[record.sample_id] = (
                record.forecast_at,
                record.actual,
                record.baseline_prediction,
            )

            prediction_rows.append(
                (
                    run_id,
                    policy,
                    delay,
                    seed,
                    record.sample_id,
                    record.forecast_at,
                    record.label_available_at,
                    *values,
                )
            )

        if reference_population is None:
            reference_population = population
        elif population != reference_population:
            raise ValueError("Evaluation populations differ")

        run_rows.append(
            (
                run_id,
                policy,
                delay,
                seed,
                result.retrain_count,
                result.initial_training_cpu_seconds,
                result.retraining_cpu_seconds,
            )
        )

    if not run_rows:
        raise ValueError("No evaluator runs")

    expected = {
        (policy, delay, 42) for policy in BEIJING_POLICY_NAMES.values() for delay in (0, 24, 72)
    }

    if not allow_incomplete_matrix and combinations != expected:
        raise ValueError("Incomplete 12-run matrix")

    predictions = pd.DataFrame(
        prediction_rows,
        columns=PREDICTION_COLUMNS,
    )

    run_table = pd.DataFrame(
        run_rows,
        columns=RUN_COLUMNS,
    )

    for name in ("forecast_time", "label_available_time"):
        predictions[name] = pd.to_datetime(
            predictions[name],
            utc=True,
            errors="raise",
        )

    return predictions, run_table
