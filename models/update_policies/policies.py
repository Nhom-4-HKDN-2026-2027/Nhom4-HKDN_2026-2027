"""Common interface and model update strategies."""

from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from math import isfinite


def _validate_timestamp(value: datetime) -> None:
    """Require timezone-aware event timestamps."""
    if not isinstance(value, datetime):
        raise TypeError("timestamp must be a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware")


def _validate_count(value: int, name: str) -> None:
    """Require a non-negative integer."""
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _validate_non_negative(value: float, name: str) -> None:
    """Reject invalid numeric measurements."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric")
    if not isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative")


def _validate_text(value: str, name: str) -> None:
    """Require a meaningful non-empty string."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _validate_bool(value: bool, name: str) -> None:
    """Require an explicit boolean decision."""
    if type(value) is not bool:
        raise TypeError(f"{name} must be a boolean")


@dataclass(frozen=True, slots=True)
class PolicyContext:
    """Information available at one stream event."""

    timestamp: datetime
    sample_index: int
    available_training_samples: int
    model_version: str
    error: float | None = None

    def __post_init__(self) -> None:
        _validate_timestamp(self.timestamp)
        _validate_count(self.sample_index, "sample_index")
        _validate_count(
            self.available_training_samples,
            "available_training_samples",
        )
        _validate_text(self.model_version, "model_version")

        if self.error is not None:
            _validate_non_negative(self.error, "error")


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    """A policy recommendation, not a training operation."""

    should_retrain: bool
    reason: str
    drift_detected: bool = False

    def __post_init__(self) -> None:
        _validate_bool(self.should_retrain, "should_retrain")
        _validate_bool(self.drift_detected, "drift_detected")
        _validate_text(self.reason, "reason")


@dataclass(frozen=True, slots=True)
class UpdateResult:
    """Outcome of a completed retraining attempt."""

    timestamp: datetime
    training_succeeded: bool
    accepted: bool
    cpu_seconds: float
    reason: str

    def __post_init__(self) -> None:
        _validate_timestamp(self.timestamp)
        _validate_bool(
            self.training_succeeded,
            "training_succeeded",
        )
        _validate_bool(self.accepted, "accepted")
        _validate_non_negative(self.cpu_seconds, "cpu_seconds")
        _validate_text(self.reason, "reason")

        if self.accepted and not self.training_succeeded:
            raise ValueError("Failed training cannot be accepted")


@dataclass(slots=True)
class PolicyState:
    """Mutable runtime state owned by one policy instance."""

    observations: int = 0
    retrain_attempts: int = 0
    accepted_updates: int = 0
    rejected_updates: int = 0
    failed_updates: int = 0
    total_retrain_cpu_seconds: float = 0.0

    last_observed_at: datetime | None = None
    last_sample_index: int | None = None
    last_attempt_at: datetime | None = None
    last_accepted_at: datetime | None = None


class UpdatePolicy(ABC):
    """Common contract implemented by every update strategy."""

    def __init__(self) -> None:
        self.state = PolicyState()

    def observe(self, context: PolicyContext) -> None:
        """Record one chronologically ordered stream event."""
        previous_time = self.state.last_observed_at
        previous_index = self.state.last_sample_index

        if previous_time is not None:
            if context.timestamp < previous_time:
                raise ValueError("Stream timestamp moved backwards")

        if previous_index is not None:
            if context.sample_index <= previous_index:
                raise ValueError("Stream event index must increase")

        self.state.observations += 1
        self.state.last_observed_at = context.timestamp
        self.state.last_sample_index = context.sample_index

    @abstractmethod
    def should_update(
        self,
        context: PolicyContext,
    ) -> PolicyDecision:
        """Recommend whether retraining should be attempted."""

    def on_update_result(self, result: UpdateResult) -> None:
        """Record one completed attempt and its CPU cost."""
        observed_at = self.state.last_observed_at
        last_attempt = self.state.last_attempt_at

        if observed_at is not None:
            if result.timestamp < observed_at:
                raise ValueError("Update result predates observation")

        if last_attempt is not None:
            if result.timestamp <= last_attempt:
                raise ValueError("Duplicate or out-of-order update result")

        self.state.retrain_attempts += 1
        self.state.last_attempt_at = result.timestamp
        self.state.total_retrain_cpu_seconds += result.cpu_seconds

        if result.accepted:
            self.state.accepted_updates += 1
            self.state.last_accepted_at = result.timestamp
        elif result.training_succeeded:
            self.state.rejected_updates += 1
        else:
            self.state.failed_updates += 1

    def reset(self) -> None:
        """Clear shared runtime state before another experiment."""
        self.state = PolicyState()


class NoUpdatePolicy(UpdatePolicy):
    """Keep the initial model frozen throughout replay."""

    def should_update(
        self,
        context: PolicyContext,
    ) -> PolicyDecision:
        """Never request retraining, regardless of stream errors."""
        return PolicyDecision(
            should_retrain=False,
            reason="no_update",
        )

    def on_update_result(self, result: UpdateResult) -> None:
        """Reject unexpected retraining feedback."""
        raise RuntimeError("No-update policy does not allow retraining")


def _require_observed_context(
    policy: UpdatePolicy,
    context: PolicyContext,
) -> None:
    """Require a decision for the latest observed event."""
    if (
        policy.state.last_sample_index != context.sample_index
        or policy.state.last_observed_at != context.timestamp
    ):
        raise ValueError("Decision requires the latest observed context")


class PeriodicPolicy(UpdatePolicy):
    """Schedule retraining on fixed chronological intervals."""

    def __init__(
        self,
        start_at: datetime,
        interval_days: int = 7,
        min_training_samples: int = 1,
    ) -> None:
        super().__init__()
        _validate_timestamp(start_at)
        _validate_count(interval_days, "interval_days")
        _validate_count(min_training_samples, "min_training_samples")

        if interval_days == 0:
            raise ValueError("interval_days must be positive")

        self.start_at = start_at.astimezone(UTC)
        self.interval = timedelta(days=interval_days)
        self.min_training_samples = min_training_samples
        self.next_update_at = self.start_at + self.interval

    def should_update(
        self,
        context: PolicyContext,
    ) -> PolicyDecision:
        _require_observed_context(self, context)

        if context.timestamp < self.next_update_at:
            return PolicyDecision(False, "schedule_not_due")

        if context.available_training_samples < self.min_training_samples:
            return PolicyDecision(False, "insufficient_training_samples")

        return PolicyDecision(True, "periodic_due")

    def on_update_result(self, result: UpdateResult) -> None:
        if result.timestamp < self.next_update_at:
            raise ValueError("Periodic attempt occurred before schedule")

        super().on_update_result(result)

        intervals = (result.timestamp.astimezone(UTC) - self.next_update_at) // self.interval + 1

        self.next_update_at += self.interval * intervals

    def reset(self) -> None:
        super().reset()
        self.next_update_at = self.start_at + self.interval


class ErrorThresholdPolicy(UpdatePolicy):
    """Trigger on a configurable rolling-error breach."""

    def __init__(
        self,
        reference_error: float,
        window_size: int = 100,
        degradation_ratio: float = 0.20,
        min_training_samples: int = 1,
    ) -> None:
        super().__init__()

        _validate_non_negative(reference_error, "reference_error")
        _validate_non_negative(degradation_ratio, "degradation_ratio")
        _validate_count(window_size, "window_size")
        _validate_count(min_training_samples, "min_training_samples")

        if window_size == 0:
            raise ValueError("window_size must be positive")

        self.reference_error = reference_error
        self.window_size = window_size
        self.degradation_ratio = degradation_ratio
        self.min_training_samples = min_training_samples

        self.errors: deque[float] = deque(maxlen=window_size)
        self._armed = True

    @property
    def rolling_error(self) -> float | None:
        if not self.errors:
            return None
        return sum(self.errors) / len(self.errors)

    @property
    def threshold(self) -> float:
        return self.reference_error * (1 + self.degradation_ratio)

    def observe(self, context: PolicyContext) -> None:
        super().observe(context)

        if context.error is None:
            return

        self.errors.append(context.error)

        if len(self.errors) == self.window_size and self.rolling_error <= self.threshold:
            self._armed = True

    def should_update(
        self,
        context: PolicyContext,
    ) -> PolicyDecision:
        _require_observed_context(self, context)

        if context.error is None:
            return PolicyDecision(False, "label_unavailable")

        if len(self.errors) < self.window_size:
            return PolicyDecision(False, "error_window_warmup")

        if self.rolling_error <= self.threshold:
            return PolicyDecision(False, "error_within_threshold")

        if not self._armed:
            return PolicyDecision(False, "breach_already_handled")

        if context.available_training_samples < self.min_training_samples:
            return PolicyDecision(False, "insufficient_training_samples")

        return PolicyDecision(True, "error_threshold_exceeded")

    def on_update_result(self, result: UpdateResult) -> None:
        super().on_update_result(result)

        self._armed = False

        if result.accepted:
            self.errors.clear()
            self._armed = True

    def reset(self) -> None:
        super().reset()
        self.errors.clear()
        self._armed = True


class CooldownGuard:
    """Check the interval between drift retraining attempts."""

    def __init__(self, hours: int = 24) -> None:
        _validate_count(hours, "hours")
        self.duration = timedelta(hours=hours)

    def allows(
        self,
        now: datetime,
        last_attempt_at: datetime | None,
    ) -> bool:
        _validate_timestamp(now)

        if last_attempt_at is None:
            return True

        _validate_timestamp(last_attempt_at)

        elapsed = now.astimezone(UTC) - last_attempt_at.astimezone(UTC)

        if elapsed < timedelta(0):
            raise ValueError("Cooldown timestamp moved backwards")

        return elapsed >= self.duration


class ExternalDriftPolicy(UpdatePolicy):
    """Consume aware drift_event/1.0 exports on the research simulation clock.

    Station scope and calibration approval belong to the experiment readiness gate.
    Raw naive producer timestamps must be normalized before entering this interface.
    """

    detector_name = "ks_harmonic_neff"

    def __init__(self, events, *, cooldown_hours=24, min_training_samples=720):
        super().__init__()
        _validate_count(min_training_samples, "min_training_samples")
        self.min_training_samples = min_training_samples
        self.cooldown = CooldownGuard(cooldown_hours)
        self.events = []
        self.event_times = []
        seen = {}
        for original in events:
            event = deepcopy(original)
            if event.get("schema_version") != "drift_event/1.0":
                raise ValueError("Expected drift_event/1.0")
            if event.get("dataset") != "Beijing" or event.get("detector") != self.detector_name:
                raise ValueError("Expected Beijing ks_harmonic_neff events")
            event_id = event.get("event_id")
            _validate_text(event_id, "event_id")
            if event_id in seen:
                if event != seen[event_id]:
                    raise ValueError("Conflicting duplicate event_id")
                continue
            detected = datetime.fromisoformat(event["detected_at"]["time"].replace("Z", "+00:00"))
            end = datetime.fromisoformat(event["window"]["end_time"].replace("Z", "+00:00"))
            _validate_timestamp(detected)
            _validate_timestamp(end)
            if detected != end:
                raise ValueError("detected_at must equal window.end_time")
            if self.event_times and detected < self.event_times[-1]:
                raise ValueError("External events must be chronologically ordered")
            trigger = event["retrain"]["trigger"]
            _validate_bool(trigger, "retrain.trigger")
            suppression = event["retrain"]["suppressed_by"]
            if (trigger and suppression is not None) or (
                not trigger and suppression not in {"same_episode", "cooldown"}
            ):
                raise ValueError("Inconsistent trigger/suppression")
            seen[event_id] = event
            self.events.append(event)
            self.event_times.append(detected.astimezone(UTC))
        self._reset_events()

    def _reset_events(self):
        self.event_audit = []
        self._position = 0
        self._due = []
        self._drift_selected = False
        self._last_drift_attempt_at = None

    def observe(self, context):
        super().observe(context)
        self._due = []
        self._drift_selected = False
        while self._position < len(self.events):
            if self.event_times[self._position] > context.timestamp:
                break
            event = self.events[self._position]
            record = {
                "event_id": event["event_id"],
                "detected_at": self.event_times[self._position],
                "observed_at": context.timestamp,
                "trigger": event["retrain"]["trigger"],
                "producer_suppression": event["retrain"]["suppressed_by"],
                "status": "pending" if event["retrain"]["trigger"] else "producer_suppressed",
            }
            self.event_audit.append(record)
            if record["trigger"]:
                self._due.append(record)
            self._position += 1

    def should_update(self, context):
        _require_observed_context(self, context)
        if not self._due:
            return PolicyDecision(False, "no_external_drift")
        if not self.cooldown.allows(context.timestamp, self._last_drift_attempt_at):
            reason = "cooldown_active"
        elif context.available_training_samples < self.min_training_samples:
            reason = "insufficient_training_samples"
        else:
            self._drift_selected = True
            return PolicyDecision(True, "external_drift", True)
        for record in self._due:
            record["status"] = reason
        return PolicyDecision(False, reason, True)

    def on_update_result(self, result):
        super().on_update_result(result)
        if self._drift_selected:
            self._last_drift_attempt_at = result.timestamp
            for record in self._due:
                record["status"] = "attempted"
                record["accepted"] = result.accepted
                record["training_succeeded"] = result.training_succeeded
        self._due = []
        self._drift_selected = False

    def reset(self):
        super().reset()
        self._reset_events()


class ExternalHybridPolicy(ExternalDriftPolicy):
    """Combine external drift with the existing independent weekly schedule."""

    def __init__(self, events, *, start_at, interval_days=7, **kwargs):
        super().__init__(events, **kwargs)
        self.periodic = PeriodicPolicy(start_at, interval_days, self.min_training_samples)

    def observe(self, context):
        super().observe(context)
        self.periodic.observe(context)

    def should_update(self, context):
        drift = super().should_update(context)
        if not self.periodic.should_update(context).should_retrain:
            return drift
        return PolicyDecision(
            True,
            "periodic_and_external_drift" if drift.should_retrain else "periodic_due",
            drift.drift_detected,
        )

    def on_update_result(self, result):
        super().on_update_result(result)
        if result.timestamp >= self.periodic.next_update_at:
            self.periodic.on_update_result(result)

    def reset(self):
        super().reset()
        self.periodic.reset()


class K2OpportunityPolicy(UpdatePolicy):
    """Consume pre-aggregated K2 global opportunities at label availability."""

    detector_name = "ks_harmonic_neff_k2"

    def __init__(self, opportunities, *, cooldown_hours=24, min_training_samples=720):
        super().__init__()
        _validate_count(min_training_samples, "min_training_samples")
        self.min_training_samples = min_training_samples
        self.cooldown = CooldownGuard(cooldown_hours)
        self.opportunities = []
        self.available_times = []
        seen = set()
        previous = None
        for original in opportunities:
            opportunity = deepcopy(original)
            if not isinstance(opportunity, dict):
                raise ValueError("Expected a global opportunity object")
            opportunity_id = opportunity.get("opportunity_id")
            _validate_text(opportunity_id, "opportunity_id")
            if not opportunity_id.startswith("global:") or opportunity_id in seen:
                raise ValueError("Expected unique global opportunity IDs")
            detected_text = opportunity.get("detected_at_utc")
            available_text = opportunity.get("available_at_utc")
            _validate_text(detected_text, "detected_at_utc")
            _validate_text(available_text, "available_at_utc")
            detected = datetime.fromisoformat(detected_text.replace("Z", "+00:00"))
            available = datetime.fromisoformat(available_text.replace("Z", "+00:00"))
            _validate_timestamp(detected)
            _validate_timestamp(available)
            if detected.utcoffset() != timedelta(0) or available.utcoffset() != timedelta(0):
                raise ValueError("Global opportunity timestamps must be UTC")
            if available < detected or (previous is not None and available < previous):
                raise ValueError(
                    "Global opportunities must be ordered and available after detection"
                )
            support = opportunity.get("n_stations_alarm")
            _validate_count(support, "n_stations_alarm")
            if not 3 <= support <= 12:
                raise ValueError("Global opportunity must meet the 3-of-12 quorum")
            triggers = opportunity.get("n_station_triggers")
            _validate_count(triggers, "n_station_triggers")
            if triggers > support:
                raise ValueError("Station trigger count cannot exceed global support")
            opportunity["_detected_at"] = detected.astimezone(UTC)
            opportunity["_available_at"] = available.astimezone(UTC)
            seen.add(opportunity_id)
            self.opportunities.append(opportunity)
            self.available_times.append(available.astimezone(UTC))
            previous = available
        self._reset_opportunities()

    def _reset_opportunities(self):
        self.event_audit = []
        self._position = 0
        self._due = []
        self._selected = False
        self._last_attempt_at = None

    def observe(self, context):
        super().observe(context)
        self._due = []
        self._selected = False
        now = context.timestamp.astimezone(UTC)
        while self._position < len(self.opportunities):
            if self.available_times[self._position] > now:
                break
            opportunity = self.opportunities[self._position]
            record = {
                "opportunity_id": opportunity["opportunity_id"],
                "detected_at": opportunity["_detected_at"],
                "available_at": self.available_times[self._position],
                "observed_at": now,
                "stations_alarming": opportunity["n_stations_alarm"],
                "station_triggers": opportunity["n_station_triggers"],
                "status": "pending",
            }
            self.event_audit.append(record)
            self._due.append(record)
            self._position += 1

    def should_update(self, context):
        _require_observed_context(self, context)
        if not self._due:
            return PolicyDecision(False, "no_global_opportunity")
        if not self.cooldown.allows(context.timestamp, self._last_attempt_at):
            reason = "cooldown_active"
        elif context.available_training_samples < self.min_training_samples:
            reason = "insufficient_training_samples"
        else:
            self._selected = True
            return PolicyDecision(True, "global_opportunity", True)
        for record in self._due:
            record["status"] = reason
        return PolicyDecision(False, reason, True)

    def on_update_result(self, result):
        super().on_update_result(result)
        if self._selected:
            self._last_attempt_at = result.timestamp
            for record in self._due:
                record.update(
                    status="attempted",
                    accepted=result.accepted,
                    training_succeeded=result.training_succeeded,
                )
        self._due = []
        self._selected = False

    def reset(self):
        super().reset()
        self._reset_opportunities()


class K2OpportunityHybridPolicy(K2OpportunityPolicy):
    """Combine K2 opportunities with the independent weekly schedule."""

    def __init__(self, opportunities, *, start_at, interval_days=7, **kwargs):
        super().__init__(opportunities, **kwargs)
        self.periodic = PeriodicPolicy(start_at, interval_days, self.min_training_samples)

    def observe(self, context):
        super().observe(context)
        self.periodic.observe(context)

    def should_update(self, context):
        global_decision = super().should_update(context)
        if not self.periodic.should_update(context).should_retrain:
            return global_decision
        if global_decision.reason == "cooldown_active":
            reason = "periodic_due_drift_cooldown"
        elif global_decision.should_retrain:
            reason = "periodic_and_global_opportunity"
        else:
            reason = "periodic_due"
        return PolicyDecision(True, reason, global_decision.drift_detected)

    def on_update_result(self, result):
        super().on_update_result(result)
        if result.timestamp >= self.periodic.next_update_at:
            self.periodic.on_update_result(result)

    def reset(self):
        super().reset()
        self.periodic.reset()


def make_adwin(delta: float = 0.002):
    """Create a fresh ADWIN detector."""
    from river import drift

    return drift.ADWIN(delta=delta)


def make_ddm():
    """Create a fresh DDM detector for binary errors."""
    from river import drift

    return drift.binary.DDM()


class DriftTriggeredPolicy(UpdatePolicy):
    """Monitor errors and trigger eligible drift-based attempts."""

    def __init__(
        self,
        detector_factory: Callable | None = None,
        detector_name: str = "ADWIN",
        cooldown_hours: int = 24,
        min_training_samples: int = 1,
    ) -> None:
        super().__init__()

        name = detector_name.upper()

        if name not in {"ADWIN", "DDM"}:
            raise ValueError("Unsupported detector")

        _validate_count(min_training_samples, "min_training_samples")

        self.detector_name = name
        self.detector_factory = (
            detector_factory
            if detector_factory is not None
            else make_adwin
            if name == "ADWIN"
            else make_ddm
        )

        self.cooldown = CooldownGuard(cooldown_hours)
        self.min_training_samples = min_training_samples
        self.detector = self.detector_factory()
        self.raw_drift_count = 0
        self._drift_detected = False

    def observe(self, context: PolicyContext) -> None:
        if (
            self.detector_name == "DDM"
            and context.error is not None
            and context.error not in (0, 1)
        ):
            raise ValueError("DDM requires binary errors")

        super().observe(context)

        self._drift_detected = False

        if context.error is None:
            return

        error = int(context.error) if self.detector_name == "DDM" else context.error

        self.detector.update(error)
        self._drift_detected = bool(self.detector.drift_detected)

        if self._drift_detected:
            self.raw_drift_count += 1

    def should_update(
        self,
        context: PolicyContext,
    ) -> PolicyDecision:
        _require_observed_context(self, context)

        if not self._drift_detected:
            return PolicyDecision(False, "no_drift")

        if not self.cooldown.allows(
            context.timestamp,
            self.state.last_attempt_at,
        ):
            return PolicyDecision(False, "cooldown_active", True)

        if context.available_training_samples < self.min_training_samples:
            return PolicyDecision(
                False,
                "insufficient_training_samples",
                True,
            )

        return PolicyDecision(True, "drift_detected", True)

    def on_update_result(self, result: UpdateResult) -> None:
        super().on_update_result(result)
        self._drift_detected = False

        if result.accepted:
            self.detector = self.detector_factory()

    def reset(self) -> None:
        super().reset()
        self.detector = self.detector_factory()
        self.raw_drift_count = 0
        self._drift_detected = False


class HybridPolicy(DriftTriggeredPolicy):
    """Combine fixed periodic scheduling with drift-triggered updates."""

    def __init__(
        self,
        start_at: datetime,
        interval_days: int = 7,
        detector_factory: Callable | None = None,
        detector_name: str = "ADWIN",
        cooldown_hours: int = 24,
        min_training_samples: int = 1,
    ) -> None:
        super().__init__(
            detector_factory=detector_factory,
            detector_name=detector_name,
            cooldown_hours=cooldown_hours,
            min_training_samples=min_training_samples,
        )

        _validate_timestamp(start_at)
        _validate_count(interval_days, "interval_days")

        if interval_days == 0:
            raise ValueError("interval_days must be positive")

        self.start_at = start_at.astimezone(UTC)
        self.interval = timedelta(days=interval_days)
        self.next_update_at = self.start_at + self.interval

    def should_update(
        self,
        context: PolicyContext,
    ) -> PolicyDecision:
        drift = super().should_update(context)

        periodic_due = (
            context.timestamp >= self.next_update_at
            and context.available_training_samples >= self.min_training_samples
        )

        if not periodic_due:
            return drift

        if drift.should_retrain:
            return PolicyDecision(
                True,
                "periodic_and_drift",
                True,
            )

        if drift.drift_detected and drift.reason == "cooldown_active":
            return PolicyDecision(
                True,
                "periodic_due_drift_cooldown",
                True,
            )

        return PolicyDecision(
            True,
            "periodic_due",
            drift.drift_detected,
        )

    def on_update_result(
        self,
        result: UpdateResult,
    ) -> None:
        super().on_update_result(result)

        if result.timestamp >= self.next_update_at:
            intervals = (
                result.timestamp.astimezone(UTC) - self.next_update_at
            ) // self.interval + 1

            self.next_update_at += self.interval * intervals

    def reset(self) -> None:
        super().reset()
        self.next_update_at = self.start_at + self.interval
