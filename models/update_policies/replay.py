"""Chronological event replay and model state."""

from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from math import fsum, isfinite
from time import process_time

from models.update_policies.acceptance import (
    BEIJING_FEATURES,
    ChampionState,
    ModelSnapshot,
    PredictionBatch,
    ValidationBatch,
)
from models.update_policies.adapters import (
    StreamSample,
    TrainerAdapter,
    require_aware,
    to_training_example,
)
from models.update_policies.evaluation import (
    DriftEvent,
    PredictionRecord,
    ReplayResult,
    RetrainEvent,
    calculate_metrics,
)
from models.update_policies.policies import (
    NoUpdatePolicy,
    PolicyContext,
    UpdatePolicy,
    UpdateResult,
)

SUPPORTED_VALIDATION_WINDOW_WEEKS = (1, 2, 4)


@dataclass(frozen=True, slots=True)
class ReplayConfig:
    training_window_days: int = 90
    validation_window_days: int | None = None
    min_training_samples: int = 720
    min_validation_samples: int = 24
    elec2_min_accuracy_gain: float = 0.0
    require_elec2_baseline: bool = True
    beijing_label_delay_hours: int = 0
    elec2_label_delay_hours: int | None = None
    validation_window_weeks: int | None = None
    initial_validation_window_days: int | None = None

    def __post_init__(self) -> None:
        if self.validation_window_weeks is not None:
            if (
                type(self.validation_window_weeks) is not int
                or self.validation_window_weeks not in SUPPORTED_VALIDATION_WINDOW_WEEKS
            ):
                raise ValueError("Unsupported validation window weeks; expected one of (1, 2, 4)")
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

        if self.initial_validation_window_days is None:
            # Keep the initial champion split fixed at 1 week (7d) when sweeping
            # N-week validation gates so 1w / 2w / 4w start from the exact same v1.
            default_initial_days = (
                7 if self.validation_window_weeks is not None else self.validation_window_days
            )
            object.__setattr__(self, "initial_validation_window_days", default_initial_days)

        for value in (
            self.training_window_days,
            self.validation_window_days,
            self.initial_validation_window_days,
            self.min_training_samples,
            self.min_validation_samples,
        ):
            if type(value) is not int or value <= 0:
                raise ValueError("Window and sample counts must be positive")

        if type(
            self.beijing_label_delay_hours
        ) is not int or self.beijing_label_delay_hours not in (0, 24, 72):
            raise ValueError("Unsupported Beijing label delay")

        delay = self.elec2_label_delay_hours
        if delay is not None and (type(delay) is not int or delay not in (0, 24, 72)):
            raise ValueError("Unsupported Elec2 label delay")
        if delay is not None and self.beijing_label_delay_hours:
            raise ValueError("Dataset label delays cannot be combined")

        if not 0 <= self.elec2_min_accuracy_gain <= 1:
            raise ValueError("Invalid accuracy gain")


def select_windows(
    history: tuple[StreamSample, ...],
    decision_at: datetime,
    config: ReplayConfig,
    champion_training_ids: frozenset[str] = frozenset(),
    *,
    time_axis: str = "forecast_at",
) -> tuple[tuple[StreamSample, ...], tuple[StreamSample, ...]]:
    """Select past-only, disjoint windows by dataset time semantics."""
    require_aware(decision_at)

    if time_axis not in {"forecast_at", "label_available_at"}:
        raise ValueError("Unsupported window time axis")

    now = decision_at.astimezone(UTC)
    validation_start = now - timedelta(days=config.validation_window_days)
    training_start = validation_start - timedelta(days=config.training_window_days)

    training = []
    validation = []

    for sample in history:
        if sample.label_available_at > now:
            continue

        if time_axis == "label_available_at":
            event_time = sample.label_available_at.astimezone(UTC)
            in_training = training_start < event_time <= validation_start
            in_validation = validation_start < event_time <= now
        else:
            event_time = sample.forecast_at.astimezone(UTC)
            in_training = training_start <= event_time < validation_start
            in_validation = validation_start <= event_time <= now

        if in_training:
            training.append(sample)

        elif in_validation:
            if sample.sample_id not in champion_training_ids and sample.baseline is not None:
                validation.append(sample)

    training.sort(key=lambda s: (getattr(s, time_axis), s.sample_id))
    validation.sort(key=lambda s: (s.label_available_at, s.sample_id))

    train_ids = {s.sample_id for s in training}
    validation_ids = {s.sample_id for s in validation}

    if len(train_ids) != len(training) or len(validation_ids) != len(validation):
        raise ValueError("Duplicate window sample IDs")

    if train_ids & validation_ids:
        raise ValueError("Training and validation overlap")

    return tuple(training), tuple(validation)


def _predict(
    adapter: TrainerAdapter,
    snapshot: ModelSnapshot,
    samples: tuple[StreamSample, ...],
) -> tuple[float, ...]:
    """Expose features only to the prediction interface."""
    values = tuple(
        float(x)
        for x in adapter.predict(
            snapshot.estimator,
            tuple(s.features for s in samples),
        )
    )

    if len(values) != len(samples):
        raise ValueError("Prediction count mismatch")

    if any(not isfinite(x) for x in values):
        raise ValueError("Invalid prediction")

    if adapter.dataset == "beijing":
        if any(x < 0 for x in values):
            raise ValueError("Negative PM2.5 prediction")
    elif any(x not in (0, 1) for x in values):
        raise ValueError("Nonbinary Elec2 prediction")

    return values


def _validate_stream(
    adapter: TrainerAdapter,
    initial_history: tuple[StreamSample, ...],
    stream: tuple[StreamSample, ...],
    config: ReplayConfig,
    pending_history: tuple[StreamSample, ...] = (),
) -> None:
    if adapter.dataset not in {"beijing", "elec2"}:
        raise ValueError("Unsupported dataset")

    if adapter.dataset == "beijing":
        if config.elec2_label_delay_hours is not None:
            raise ValueError("Elec2 delay cannot apply to Beijing")
        if adapter.feature_schema != BEIJING_FEATURES:
            raise ValueError("Beijing feature schema mismatch")

    if not stream or len(initial_history) < config.min_training_samples:
        raise ValueError("Insufficient replay data")

    first_time = stream[0].forecast_at

    ids = set()

    extra = pending_history if adapter.dataset == "elec2" else ()
    for sample in (*initial_history, *extra, *stream):
        if sample.sample_id in ids:
            raise ValueError("Duplicate sample ID")
        ids.add(sample.sample_id)

        if len(sample.features) != len(adapter.feature_schema):
            raise ValueError("Feature count mismatch")

        if adapter.dataset == "beijing":
            expected_delay = timedelta(hours=1 + config.beijing_label_delay_hours)
            if sample.label_available_at - sample.forecast_at != expected_delay:
                raise ValueError("Beijing requires one-hour horizon plus configured label delay")

            if sample.actual < 0:
                raise ValueError("Invalid PM2.5 actual")

            if sample.baseline is not None:
                if sample.baseline != float(sample.features[1]):
                    raise ValueError("Invalid persistence baseline")

        else:
            if config.beijing_label_delay_hours != 0:
                raise ValueError("Beijing label delay cannot apply to Elec2")

            delay = config.elec2_label_delay_hours
            if sample.label_available_at - sample.forecast_at != timedelta(hours=delay or 0):
                if delay is None:
                    raise ValueError("Elec2 requires immediate labels")
                raise ValueError("Elec2 label delay mismatch")

            if sample.actual not in (0, 1):
                raise ValueError("Invalid Elec2 label")

            if sample.baseline is not None:
                if sample.baseline not in (0, 1):
                    raise ValueError("Invalid previous-label baseline")

    if any(
        s.forecast_at >= first_time or s.label_available_at > first_time for s in initial_history
    ):
        raise ValueError("Initial history contains future data")

    for left, right in zip(stream, stream[1:], strict=False):
        if left.forecast_at > right.forecast_at:
            raise ValueError("Stream must retain chronological order")

        if adapter.dataset == "elec2" and left.forecast_at == right.forecast_at:
            raise ValueError("Elec2 requires ordered unique event times")

    if any(s.baseline is None for s in stream):
        raise ValueError("Evaluation baseline is missing")

    if adapter.dataset == "elec2" and config.elec2_label_delay_hours is not None:
        # Explicit delayed research mode: check the causal baseline for every
        # supplied sample, including historical rows used by acceptance gates.
        ordered = sorted((*initial_history, *pending_history, *stream), key=lambda s: s.forecast_at)
        cursor = 0
        previous = None
        for index, sample in enumerate(ordered):
            if index and sample.forecast_at <= ordered[index - 1].forecast_at:
                raise ValueError("Elec2 requires ordered unique event times")
            while cursor < index and ordered[cursor].label_available_at <= sample.forecast_at:
                previous = ordered[cursor].actual
                cursor += 1
            if sample.baseline != previous:
                raise ValueError("Delayed previous-label baseline mismatch")
    elif adapter.dataset == "elec2":
        previous = max(
            initial_history,
            key=lambda s: s.forecast_at,
        ).actual

        for sample in stream:
            if sample.baseline != previous:
                raise ValueError("Previous-label baseline mismatch")
            previous = sample.actual


def run_replay(
    adapter: TrainerAdapter,
    policy: UpdatePolicy,
    initial_history: tuple[StreamSample, ...],
    stream: tuple[StreamSample, ...],
    config: ReplayConfig,
    *,
    pending_history: tuple[StreamSample, ...] = (),
    replay_end_exclusive: datetime | None = None,
) -> ReplayResult:
    """Execute a chronological, synchronous offline replay."""
    total_start = process_time()

    _validate_stream(adapter, initial_history, stream, config, pending_history)

    policy.reset()

    first_time = stream[0].forecast_at

    if pending_history:
        if adapter.dataset != "beijing" and config.elec2_label_delay_hours is None:
            raise ValueError("Pending history is Beijing-only in legacy mode")

        known_ids = {sample.sample_id for sample in (*initial_history, *stream)}

        expected_delay = timedelta(
            hours=(
                1 + config.beijing_label_delay_hours
                if adapter.dataset == "beijing"
                else config.elec2_label_delay_hours
            )
        )

        for sample in pending_history:
            if sample.sample_id in known_ids:
                raise ValueError("Duplicate pending history sample")

            known_ids.add(sample.sample_id)

            if not (sample.forecast_at < first_time < sample.label_available_at):
                raise ValueError("Invalid pending historical label timing")

            if sample.label_available_at - sample.forecast_at != expected_delay:
                raise ValueError("Invalid pending historical delay")

            if len(sample.features) != len(adapter.feature_schema):
                raise ValueError("Pending history feature schema mismatch")

            if adapter.dataset == "beijing":
                if sample.actual < 0 or sample.baseline != float(sample.features[1]):
                    raise ValueError("Invalid pending historical observation")
    final_forecast_at = stream[-1].forecast_at

    if replay_end_exclusive is not None:
        require_aware(replay_end_exclusive)

        if adapter.dataset != "beijing" and config.elec2_label_delay_hours is None:
            raise ValueError("Explicit replay end is currently Beijing-only in legacy mode")

        if final_forecast_at >= replay_end_exclusive:
            raise ValueError("Forecast outside exclusive replay end")

    initial_training = tuple(
        to_training_example(sample, first_time)
        for sample in sorted(
            initial_history,
            key=lambda s: (s.forecast_at, s.sample_id),
        )
    )

    initial_start = process_time()
    adapter.last_fit_cpu_seconds = None

    if getattr(adapter, "requires_validation", False):
        initial_window_config = (
            config
            if config.initial_validation_window_days == config.validation_window_days
            else replace(
                config,
                validation_window_days=config.initial_validation_window_days,
                validation_window_weeks=None,
            )
        )
        initial_train, initial_validation = select_windows(
            initial_history,
            first_time,
            initial_window_config,
            time_axis="label_available_at",
        )

        if (
            len(initial_train) < config.min_training_samples
            or len(initial_validation) < config.min_validation_samples
        ):
            raise ValueError("Insufficient initial training or validation samples")

        estimator = adapter.fit_with_validation(
            tuple(to_training_example(sample, first_time) for sample in initial_train),
            tuple(to_training_example(sample, first_time) for sample in initial_validation),
            decision_at=first_time,
            training_window_days=config.training_window_days,
            validation_window_days=initial_window_config.validation_window_days,
            min_training_samples=config.min_training_samples,
        )

        initial_training_ids = frozenset(sample.sample_id for sample in initial_train)
    else:
        estimator = adapter.fit(initial_training)

        initial_training_ids = frozenset(sample.sample_id for sample in initial_history)

    initial_cpu = process_time() - initial_start
    initial_fit_cpu = adapter.last_fit_cpu_seconds

    state = ChampionState(
        ModelSnapshot(
            "v1",
            estimator,
            adapter.feature_schema,
        )
    )

    initial_fingerprint = adapter.fingerprint(estimator)

    champion_training_ids = initial_training_ids

    history = list(initial_history)
    forecasts = defaultdict(list)
    arrivals = defaultdict(list)
    pending = {}

    prediction_records = []
    drift_events = []
    retrain_events = []

    event_index = 0

    for sample in stream:
        forecasts[sample.forecast_at.astimezone(UTC)].append(sample)
        arrivals[sample.label_available_at.astimezone(UTC)].append(sample)

    historical_arrivals = defaultdict(list)

    for sample in pending_history:
        historical_arrivals[sample.label_available_at.astimezone(UTC)].append(sample)

    timeline = sorted(set(forecasts) | set(arrivals) | set(historical_arrivals))

    def release_labels(samples):
        """Score only predictions that were stored earlier."""
        errors = []
        ids = []

        for sample in samples:
            if sample.sample_id not in pending:
                raise RuntimeError("Label has no prior prediction")

            prediction, version = pending.pop(sample.sample_id)

            prediction_records.append(
                PredictionRecord(
                    sample.sample_id,
                    sample.forecast_at,
                    sample.label_available_at,
                    version,
                    sample.actual,
                    prediction,
                    float(sample.baseline),
                )
            )

            history.append(sample)

            # Avoid feeding old-model errors into a newly
            # accepted champion's detector.
            if version == state.champion.version:
                if adapter.dataset == "beijing":
                    error = abs(sample.actual - prediction)
                else:
                    error = float(sample.actual != prediction)

                errors.append(error)
                ids.append(sample.sample_id)

        return errors, ids

    def observe_and_update(
        now,
        errors,
        ids,
        allow_training,
    ):
        nonlocal event_index, champion_training_ids

        error = fsum(errors) / len(errors) if errors else None

        context = PolicyContext(
            timestamp=now,
            sample_index=event_index,
            available_training_samples=len(history),
            model_version=state.champion.version,
            error=error,
        )

        event_index += 1

        policy.observe(context)
        decision = policy.should_update(context)

        training = ()
        validation = ()
        reason = decision.reason
        eligible = decision.should_retrain and allow_training

        if decision.should_retrain and not allow_training:
            reason = "evaluation_finished"

        if eligible:
            training, validation = select_windows(
                tuple(history),
                now,
                config,
                champion_training_ids,
                time_axis=("label_available_at" if adapter.dataset == "beijing" else "forecast_at"),
            )

            if (
                len(training) < config.min_training_samples
                or len(validation) < config.min_validation_samples
            ):
                eligible = False
                reason = "insufficient_disjoint_windows"

        if decision.drift_detected:
            drift_events.append(
                DriftEvent(
                    timestamp=now,
                    event_index=context.sample_index,
                    sample_ids=tuple(ids),
                    detector=getattr(policy, "detector_name", "unknown"),
                    model_version=context.model_version,
                    error=float(error),
                    cooldown_active=(
                        decision.reason
                        in {
                            "cooldown_active",
                            "periodic_due_drift_cooldown",
                        }
                    ),
                    trigger_retraining=(
                        eligible and decision.reason != "periodic_due_drift_cooldown"
                    ),
                    reason=reason,
                )
            )

        if not eligible:
            return

        before = state.champion
        before_hash = adapter.fingerprint(before.estimator)

        attempt_id = len(retrain_events) + 1
        version = f"candidate-{attempt_id}"

        training_succeeded = False
        accepted = False
        validation_metrics = ()
        attempt_outcome = "failed"
        evaluation_start = None
        evaluation_cpu = None
        adapter.last_fit_cpu_seconds = None
        execution_started_at = datetime.now(UTC)

        attempt_start = process_time()

        try:
            training_examples = tuple(to_training_example(sample, now) for sample in training)

            if getattr(adapter, "requires_validation", False):
                candidate_model = adapter.fit_with_validation(
                    training_examples,
                    tuple(to_training_example(sample, now) for sample in validation),
                    decision_at=now,
                    training_window_days=config.training_window_days,
                    validation_window_days=config.validation_window_days,
                    min_training_samples=config.min_training_samples,
                )
            else:
                candidate_model = adapter.fit(training_examples)

            training_succeeded = True
            evaluation_start = process_time()

            if candidate_model is before.estimator:
                raise ValueError("Trainer reused active champion")

            candidate = ModelSnapshot(
                version,
                candidate_model,
                adapter.feature_schema,
            )

            validation_ids = tuple(s.sample_id for s in validation)

            batch = ValidationBatch(
                validation_ids,
                tuple(s.actual for s in validation),
                tuple(s.label_available_at for s in validation),
            )

            candidate_values = _predict(adapter, candidate, validation)
            champion_values = _predict(adapter, before, validation)

            if adapter.fingerprint(before.estimator) != before_hash:
                raise RuntimeError("Active champion mutated")

            outcome = state.evaluate_and_update(
                dataset=adapter.dataset,
                candidate=candidate,
                validation=batch,
                candidate_predictions=PredictionBatch(version, validation_ids, candidate_values),
                champion_predictions=PredictionBatch(
                    before.version,
                    validation_ids,
                    champion_values,
                ),
                baseline_predictions=PredictionBatch(
                    "baseline",
                    validation_ids,
                    tuple(float(s.baseline) for s in validation),
                ),
                decision_at=now,
                min_accuracy_gain=config.elec2_min_accuracy_gain,
                require_elec2_baseline=config.require_elec2_baseline,
            )

            accepted = outcome.accepted
            reason = outcome.reason
            validation_metrics = outcome.metrics
            attempt_outcome = "accepted" if accepted else "rejected"

            if accepted:
                champion_training_ids = frozenset(s.sample_id for s in training)

        except Exception as exc:
            if adapter.fingerprint(before.estimator) != before_hash:
                raise RuntimeError("Trainer mutated the active champion; aborting replay") from exc

            if state.champion is not before:
                raise RuntimeError("Unexpected champion state after failure") from exc

            reason = f"{type(exc).__name__}: {exc}"

        if evaluation_start is not None:
            evaluation_cpu = process_time() - evaluation_start
        cpu = process_time() - attempt_start
        execution_finished_at = datetime.now(UTC)

        policy.on_update_result(
            UpdateResult(
                timestamp=now,
                training_succeeded=training_succeeded,
                accepted=accepted,
                cpu_seconds=cpu,
                reason=reason,
            )
        )

        retrain_events.append(
            RetrainEvent(
                timestamp=now,
                attempt_id=attempt_id,
                candidate_version=version,
                champion_before=before.version,
                champion_after=state.champion.version,
                training_ids=tuple(s.sample_id for s in training),
                validation_ids=tuple(s.sample_id for s in validation),
                training_succeeded=training_succeeded,
                accepted=accepted,
                cpu_seconds=cpu,
                reason=reason,
                validation_metrics=validation_metrics,
                trigger_reason=decision.reason,
                detector=getattr(policy, "detector_name", None),
                execution_started_at=execution_started_at,
                execution_finished_at=execution_finished_at,
                training_start=min(s.label_available_at for s in training),
                training_end=max(s.label_available_at for s in training),
                validation_start=min(s.label_available_at for s in validation),
                validation_end=max(s.label_available_at for s in validation),
                fit_cpu_seconds=adapter.last_fit_cpu_seconds,
                candidate_evaluation_cpu_seconds=evaluation_cpu,
                outcome=attempt_outcome,
            )
        )

    for now in timeline:
        if replay_end_exclusive is not None and now >= replay_end_exclusive:
            break

        # Historical observations have no evaluation prediction.
        # Release to training history without generating detector errors.
        history.extend(historical_arrivals.get(now, ()))

        due = arrivals.get(now, ())
        incoming = tuple(forecasts.get(now, ()))

        delayed = [s for s in due if s.forecast_at < now]

        immediate = [s for s in due if s.forecast_at == now]

        # Previously forecast labels arrive before new forecasts.
        if delayed:
            errors, ids = release_labels(delayed)

            observe_and_update(
                now,
                errors,
                ids,
                allow_training=now <= final_forecast_at,
            )

        elif incoming and not immediate:
            # Advance time-based policies even without new labels.
            observe_and_update(
                now,
                [],
                [],
                allow_training=True,
            )

        # All predictions at one timestamp use one model version.
        if incoming:
            snapshot = state.champion

            values = _predict(
                adapter,
                snapshot,
                incoming,
            )

            for sample, value in zip(incoming, values, strict=True):
                pending[sample.sample_id] = (value, snapshot.version)

        # Elec2 labels are released only after prediction.
        if immediate:
            errors, ids = release_labels(immediate)

            observe_and_update(
                now,
                errors,
                ids,
                allow_training=now < final_forecast_at,
            )

    eligible_stream = tuple(
        sample
        for sample in stream
        if replay_end_exclusive is None or sample.label_available_at < replay_end_exclusive
    )

    expected_pending = {
        sample.sample_id
        for sample in stream
        if replay_end_exclusive is not None and sample.label_available_at >= replay_end_exclusive
    }

    if set(pending) != expected_pending:
        raise RuntimeError("Unresolved pending predictions")

    records_by_id = {p.sample_id: p for p in prediction_records}
    expected_ids = {sample.sample_id for sample in eligible_stream}

    if len(records_by_id) != len(prediction_records) or set(records_by_id) != expected_ids:
        raise RuntimeError("Missing or duplicated predictions")

    if not eligible_stream:
        raise ValueError("No released evaluation labels before replay end")

    records = tuple(records_by_id[s.sample_id] for s in eligible_stream)

    final_fingerprint = adapter.fingerprint(state.champion.estimator)

    if isinstance(policy, NoUpdatePolicy):
        if (
            state.champion.version != "v1"
            or final_fingerprint != initial_fingerprint
            or retrain_events
        ):
            raise RuntimeError("Frozen model invariant violated")

    if policy.state.retrain_attempts != len(retrain_events):
        raise RuntimeError("Retraining counter mismatch")

    if policy.state.accepted_updates != sum(event.accepted for event in retrain_events):
        raise RuntimeError("Acceptance counter mismatch")

    actual = tuple(p.actual for p in records)

    metrics = calculate_metrics(
        adapter.dataset,
        actual,
        tuple(p.prediction for p in records),
    )

    baseline_metrics = calculate_metrics(
        adapter.dataset,
        actual,
        tuple(p.baseline_prediction for p in records),
    )

    retraining_cpu = fsum(event.cpu_seconds for event in retrain_events)

    total_cpu = process_time() - total_start

    return ReplayResult(
        dataset=adapter.dataset,
        policy=type(policy).__name__,
        predictions=records,
        drift_events=tuple(drift_events),
        retrain_events=tuple(retrain_events),
        metrics=metrics,
        baseline_metrics=baseline_metrics,
        total_cpu_seconds=total_cpu,
        initial_training_cpu_seconds=initial_cpu,
        retraining_cpu_seconds=retraining_cpu,
        initial_version="v1",
        final_version=state.champion.version,
        initial_fingerprint=initial_fingerprint,
        final_fingerprint=final_fingerprint,
        initial_fit_cpu_seconds=initial_fit_cpu,
    )
