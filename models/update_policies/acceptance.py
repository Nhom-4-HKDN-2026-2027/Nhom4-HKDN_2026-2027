"""Candidate model acceptance and metric gates."""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from math import fsum, isfinite, sqrt
from numbers import Real

from scripts.verify_champion import evaluate_gates

BEIJING_FEATURES = (
    "station_id",
    "pm25_ug_m3",
    "pm25_lag_1h",
    "pm25_lag_3h",
    "pm25_lag_24h",
    "hour",
    "weekday",
    "month",
    "temperature_c",
    "relative_humidity_pct",
    "wind_speed_m_s",
    "wind_direction_deg",
    "precipitation_mm",
)


def _validate_time(value: datetime) -> None:
    if not isinstance(value, datetime):
        raise TypeError("Expected datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Timestamp must be timezone-aware")


def _validate_ids(ids: tuple[str, ...]) -> None:
    if not isinstance(ids, tuple) or not ids:
        raise ValueError("Sample IDs must be a non-empty tuple")
    if any(not isinstance(x, str) or not x.strip() for x in ids):
        raise ValueError("Sample IDs must be non-empty strings")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate validation sample IDs")


def _validate_values(values: tuple[float, ...]) -> None:
    if not isinstance(values, tuple) or not values:
        raise ValueError("Values must be a non-empty tuple")

    for value in values:
        if not isinstance(value, Real):
            raise TypeError("Values must be numeric")
        if not isfinite(value):
            raise ValueError("Non-finite validation values")


def _validate_version(version: str) -> None:
    if not isinstance(version, str) or not version.strip():
        raise ValueError("Model version is required")


@dataclass(frozen=True, slots=True)
class ValidationBatch:
    """Shared chronological validation observations."""

    sample_ids: tuple[str, ...]
    actual: tuple[float, ...]
    label_available_at: tuple[datetime, ...]

    def __post_init__(self) -> None:
        _validate_ids(self.sample_ids)
        _validate_values(self.actual)

        if not isinstance(self.label_available_at, tuple):
            raise ValueError("Label timestamps must be a tuple")

        size = len(self.sample_ids)

        if len(self.actual) != size:
            raise ValueError("Actual label length mismatch")

        if len(self.label_available_at) != size:
            raise ValueError("Label timestamp length mismatch")

        for timestamp in self.label_available_at:
            _validate_time(timestamp)

        times = [timestamp.astimezone(UTC) for timestamp in self.label_available_at]

        if any(a > b for a, b in zip(times, times[1:], strict=False)):
            raise ValueError("Validation observations are out of order")

    def validate_at(self, timestamp: datetime) -> None:
        """Prevent using labels unavailable at decision time."""
        _validate_time(timestamp)

        if any(available > timestamp for available in self.label_available_at):
            raise ValueError("Validation contains future labels")


@dataclass(frozen=True, slots=True)
class ModelSnapshot:
    """Local model and its declared feature contract."""

    version: str
    estimator: object
    feature_schema: tuple[str, ...]

    def __post_init__(self) -> None:
        _validate_version(self.version)

        if self.estimator is None:
            raise ValueError("Estimator is required")

        if not isinstance(self.feature_schema, tuple):
            raise ValueError("Feature schema must be a tuple")

        if not self.feature_schema:
            raise ValueError("Feature schema cannot be empty")

        if any(not isinstance(x, str) or not x.strip() for x in self.feature_schema):
            raise ValueError("Invalid feature schema")

        if len(set(self.feature_schema)) != len(self.feature_schema):
            raise ValueError("Duplicate feature names")


@dataclass(frozen=True, slots=True)
class PredictionBatch:
    """Predictions aligned with a shared validation batch."""

    model_version: str
    sample_ids: tuple[str, ...]
    predictions: tuple[float, ...]

    def __post_init__(self) -> None:
        _validate_version(self.model_version)
        _validate_ids(self.sample_ids)
        _validate_values(self.predictions)

        if len(self.sample_ids) != len(self.predictions):
            raise ValueError("Prediction length mismatch")


@dataclass(frozen=True, slots=True)
class AcceptanceDecision:
    """Offline evaluation outcome, not production authorization."""

    accepted: bool
    reason: str
    dataset: str
    candidate_version: str
    champion_version: str
    gate1_pass: bool
    gate2_pass: bool | None
    schema_pass: bool
    validation_size: int
    metrics: tuple[tuple[str, float], ...] = ()
    serving_latency_verified: bool = False


def _validate_alignment(
    validation: ValidationBatch,
    *batches: PredictionBatch,
) -> None:
    for batch in batches:
        if batch.sample_ids != validation.sample_ids:
            raise ValueError("Validation sample IDs or order mismatch")


def _regression_metrics(
    actual: tuple[float, ...],
    predicted: tuple[float, ...],
) -> dict[str, float]:
    if any(value < 0 for value in (*actual, *predicted)):
        raise ValueError("PM2.5 values must be non-negative")

    errors = [abs(float(a) - float(p)) for a, p in zip(actual, predicted, strict=True)]

    size = len(errors)

    mae = fsum(errors) / size
    rmse = sqrt(fsum(error**2 for error in errors) / size)

    if not isfinite(mae) or not isfinite(rmse):
        raise ValueError("Invalid regression metrics")

    return {"mae": mae, "rmse": rmse}


def _accuracy(
    actual: tuple[float, ...],
    predicted: tuple[float, ...],
) -> float:
    if any(value not in (0, 1) for value in (*actual, *predicted)):
        raise ValueError("Elec2 requires binary labels")

    return sum(a == p for a, p in zip(actual, predicted, strict=True)) / len(actual)


def evaluate_beijing(
    validation: ValidationBatch,
    candidate: PredictionBatch,
    champion: PredictionBatch,
    baseline: PredictionBatch,
) -> AcceptanceDecision:
    """Evaluate Beijing using the official PR #49 metric gates."""
    _validate_alignment(validation, candidate, champion, baseline)

    cand = _regression_metrics(validation.actual, candidate.predictions)
    champ = _regression_metrics(validation.actual, champion.predictions)
    persistence = _regression_metrics(validation.actual, baseline.predictions)

    result = evaluate_gates(
        cand_metrics={
            **cand,
            "persistence_mae": persistence["mae"],
            "persistence_rmse": persistence["rmse"],
        },
        champion_metrics=champ,
    )

    gate2 = None

    if result["g2_evaluated"]:
        gate2 = result["g2_mae_pass"] and result["g2_rmse_pass"]

    metrics = (
        ("candidate_mae", cand["mae"]),
        ("candidate_rmse", cand["rmse"]),
        ("champion_mae", champ["mae"]),
        ("champion_rmse", champ["rmse"]),
        ("persistence_mae", persistence["mae"]),
        ("persistence_rmse", persistence["rmse"]),
    )

    return AcceptanceDecision(
        accepted=result["all_pass"],
        reason=result["gate_failed"] or "metric_gates_passed",
        dataset="beijing",
        candidate_version=candidate.model_version,
        champion_version=champion.model_version,
        gate1_pass=result["g1_pass"],
        gate2_pass=gate2,
        schema_pass=False,
        validation_size=len(validation.sample_ids),
        metrics=metrics,
    )


def evaluate_elec2(
    validation: ValidationBatch,
    candidate: PredictionBatch,
    champion: PredictionBatch,
    baseline: PredictionBatch,
    min_accuracy_gain: float = 0.0,
    require_baseline: bool = True,
) -> AcceptanceDecision:
    """Research-specific classification acceptance."""
    _validate_alignment(validation, candidate, champion, baseline)

    if not isfinite(min_accuracy_gain):
        raise ValueError("Invalid minimum accuracy gain")

    if not 0 <= min_accuracy_gain <= 1:
        raise ValueError("Accuracy gain must be between zero and one")

    if type(require_baseline) is not bool:
        raise TypeError("require_baseline must be boolean")

    cand = _accuracy(validation.actual, candidate.predictions)
    champ = _accuracy(validation.actual, champion.predictions)
    previous = _accuracy(validation.actual, baseline.predictions)

    gain = cand - champ

    gate1 = cand > previous if require_baseline else True
    gate2 = cand > champ and gain >= min_accuracy_gain - 1e-12

    accepted = gate1 and gate2

    if not gate1:
        reason = "gate1_previous_label"
    elif not gate2:
        reason = "gate2_champion"
    else:
        reason = "metric_gates_passed"

    return AcceptanceDecision(
        accepted=accepted,
        reason=reason,
        dataset="elec2",
        candidate_version=candidate.model_version,
        champion_version=champion.model_version,
        gate1_pass=gate1,
        gate2_pass=gate2 if gate1 else None,
        schema_pass=False,
        validation_size=len(validation.sample_ids),
        metrics=(
            ("candidate_accuracy", cand),
            ("champion_accuracy", champ),
            ("previous_label_accuracy", previous),
            ("accuracy_gain", gain),
        ),
    )


@dataclass(slots=True)
class ChampionState:
    """Independent local model lifecycle for one policy run."""

    champion: ModelSnapshot
    previous_champion: ModelSnapshot | None = field(default=None, init=False)
    history: list[AcceptanceDecision] = field(default_factory=list, init=False)
    evaluated_versions: set[str] = field(default_factory=set, init=False)

    def __post_init__(self) -> None:
        self.evaluated_versions.add(self.champion.version)

    @property
    def accepted_updates(self) -> int:
        return sum(item.accepted for item in self.history)

    @property
    def rejected_updates(self) -> int:
        return sum(not item.accepted for item in self.history)

    def evaluate_and_update(
        self,
        *,
        dataset: str,
        candidate: ModelSnapshot,
        validation: ValidationBatch,
        candidate_predictions: PredictionBatch,
        champion_predictions: PredictionBatch,
        baseline_predictions: PredictionBatch,
        decision_at: datetime,
        min_accuracy_gain: float = 0.0,
        require_elec2_baseline: bool = True,
    ) -> AcceptanceDecision:
        """Evaluate and replace only the local champion."""
        from dataclasses import replace

        if dataset not in {"beijing", "elec2"}:
            raise ValueError("Unsupported dataset")

        if candidate.version in self.evaluated_versions:
            raise ValueError("Candidate version already evaluated")

        if candidate.estimator is self.champion.estimator:
            raise ValueError("Candidate must use an independent estimator")

        if candidate_predictions.model_version != candidate.version:
            raise ValueError("Candidate prediction version mismatch")

        if champion_predictions.model_version != self.champion.version:
            raise ValueError("Champion prediction version mismatch")

        validation.validate_at(decision_at)

        _validate_alignment(
            validation,
            candidate_predictions,
            champion_predictions,
            baseline_predictions,
        )

        schema_pass = candidate.feature_schema == self.champion.feature_schema

        if dataset == "beijing":
            schema_pass = schema_pass and candidate.feature_schema == BEIJING_FEATURES

        if not schema_pass:
            decision = AcceptanceDecision(
                accepted=False,
                reason="feature_schema_mismatch",
                dataset=dataset,
                candidate_version=candidate.version,
                champion_version=self.champion.version,
                gate1_pass=False,
                gate2_pass=None,
                schema_pass=False,
                validation_size=len(validation.sample_ids),
            )
        elif dataset == "beijing":
            decision = evaluate_beijing(
                validation,
                candidate_predictions,
                champion_predictions,
                baseline_predictions,
            )
            decision = replace(decision, schema_pass=True)
        else:
            decision = evaluate_elec2(
                validation,
                candidate_predictions,
                champion_predictions,
                baseline_predictions,
                min_accuracy_gain=min_accuracy_gain,
                require_baseline=require_elec2_baseline,
            )
            decision = replace(decision, schema_pass=True)

        if decision.accepted:
            self.previous_champion = self.champion
            self.champion = candidate

        self.history.append(decision)
        self.evaluated_versions.add(candidate.version)

        return decision
