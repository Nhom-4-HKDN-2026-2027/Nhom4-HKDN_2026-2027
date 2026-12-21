"""Tests for HKDN model update policies."""

from dataclasses import FrozenInstanceError, replace
from datetime import UTC, datetime, timedelta
from importlib import import_module

import pytest

from models.update_policies.acceptance import (
    BEIJING_FEATURES,
    ChampionState,
    ModelSnapshot,
    PredictionBatch,
    ValidationBatch,
    evaluate_beijing,
    evaluate_elec2,
)
from models.update_policies.policies import (
    CooldownGuard,
    DriftTriggeredPolicy,
    ErrorThresholdPolicy,
    NoUpdatePolicy,
    PeriodicPolicy,
    PolicyContext,
    PolicyDecision,
    UpdatePolicy,
    UpdateResult,
    make_adwin,
    make_ddm,
)

START = datetime(2020, 1, 1, tzinfo=UTC)


class DummyPolicy(UpdatePolicy):
    """Concrete strategy used only for interface testing."""

    def should_update(
        self,
        context: PolicyContext,
    ) -> PolicyDecision:
        return PolicyDecision(
            should_retrain=False,
            reason="interface_test",
        )


def make_context(**overrides):
    """Create a valid context with optional test overrides."""
    values = {
        "timestamp": START,
        "sample_index": 0,
        "available_training_samples": 720,
        "model_version": "v1",
        "error": 1.5,
    }
    values.update(overrides)
    return PolicyContext(**values)


def make_result(**overrides):
    """Create a valid update result with optional overrides."""
    values = {
        "timestamp": START,
        "training_succeeded": True,
        "accepted": True,
        "cpu_seconds": 2.5,
        "reason": "test_result",
    }
    values.update(overrides)
    return UpdateResult(**values)


def test_policy_package_import():
    modules = (
        "policies",
        "adapters",
        "acceptance",
        "replay",
        "evaluation",
    )
    for name in modules:
        assert import_module(f"models.update_policies.{name}")


def test_abstract_policy_cannot_be_instantiated():
    with pytest.raises(TypeError):
        UpdatePolicy()


def test_valid_context():
    context = make_context()
    assert context.sample_index == 0
    assert context.error == 1.5
    assert context.model_version == "v1"


def test_missing_label_is_not_zero_error():
    assert make_context(error=None).error is None
    assert make_context(error=0).error == 0


def test_context_is_immutable():
    context = make_context()
    with pytest.raises(FrozenInstanceError):
        context.error = 0


@pytest.mark.parametrize("error", [-1, float("nan"), float("inf")])
def test_invalid_error_rejected(error):
    with pytest.raises(ValueError):
        make_context(error=error)


@pytest.mark.parametrize(
    "overrides",
    [
        {"sample_index": -1},
        {"sample_index": True},
        {"available_training_samples": -1},
        {"model_version": ""},
        {"timestamp": datetime(2020, 1, 1)},
    ],
)
def test_invalid_context_rejected(overrides):
    with pytest.raises(ValueError):
        make_context(**overrides)


def test_policy_observe_and_decision():
    policy = DummyPolicy()
    context = make_context()

    policy.observe(context)
    decision = policy.should_update(context)

    assert policy.state.observations == 1
    assert not decision.should_retrain
    assert decision.reason == "interface_test"
    assert policy.state.retrain_attempts == 0


def test_backward_time_rejected():
    policy = DummyPolicy()
    policy.observe(make_context())

    with pytest.raises(ValueError):
        policy.observe(
            make_context(
                timestamp=START - timedelta(hours=1),
                sample_index=1,
            )
        )

    assert policy.state.observations == 1


def test_duplicate_event_rejected():
    policy = DummyPolicy()
    policy.observe(make_context())

    with pytest.raises(ValueError):
        policy.observe(make_context())

    assert policy.state.observations == 1


def test_multiple_events_at_same_timestamp():
    policy = DummyPolicy()
    policy.observe(make_context())
    policy.observe(make_context(sample_index=1))

    assert policy.state.observations == 2


def test_drift_can_be_logged_without_retrain():
    decision = PolicyDecision(
        should_retrain=False,
        reason="cooldown",
        drift_detected=True,
    )
    assert decision.drift_detected
    assert not decision.should_retrain


def test_empty_decision_reason_rejected():
    with pytest.raises(ValueError):
        PolicyDecision(False, "")


def test_decision_is_immutable():
    decision = PolicyDecision(False, "test")
    with pytest.raises(FrozenInstanceError):
        decision.should_retrain = True


def test_failed_training_cannot_be_accepted():
    with pytest.raises(ValueError):
        make_result(training_succeeded=False, accepted=True)


@pytest.mark.parametrize("cpu", [-1, float("nan"), float("inf")])
def test_invalid_cpu_rejected(cpu):
    with pytest.raises(ValueError):
        make_result(cpu_seconds=cpu)


def test_update_counters_and_cpu():
    policy = DummyPolicy()

    policy.on_update_result(make_result())

    policy.on_update_result(
        make_result(
            timestamp=START + timedelta(days=1),
            accepted=False,
            cpu_seconds=1.5,
            reason="gate_rejected",
        )
    )

    policy.on_update_result(
        make_result(
            timestamp=START + timedelta(days=2),
            training_succeeded=False,
            accepted=False,
            cpu_seconds=1.0,
            reason="training_failed",
        )
    )

    state = policy.state
    assert state.retrain_attempts == 3
    assert state.accepted_updates == 1
    assert state.rejected_updates == 1
    assert state.failed_updates == 1
    assert state.total_retrain_cpu_seconds == pytest.approx(5.0)

    assert state.retrain_attempts == (
        state.accepted_updates + state.rejected_updates + state.failed_updates
    )

    assert state.last_accepted_at == START
    assert state.last_attempt_at == START + timedelta(days=2)


def test_duplicate_update_result_rejected():
    policy = DummyPolicy()
    result = make_result()

    policy.on_update_result(result)

    with pytest.raises(ValueError):
        policy.on_update_result(result)

    assert policy.state.retrain_attempts == 1


def test_update_result_cannot_predate_observation():
    policy = DummyPolicy()
    policy.observe(
        make_context(
            timestamp=START + timedelta(hours=1),
        )
    )

    with pytest.raises(ValueError):
        policy.on_update_result(make_result())

    assert policy.state.retrain_attempts == 0


def test_policy_instances_have_independent_state():
    first = DummyPolicy()
    second = DummyPolicy()

    first.observe(make_context())
    first.on_update_result(make_result())

    assert first.state.observations == 1
    assert second.state.observations == 0
    assert second.state.retrain_attempts == 0


def test_reset_clears_runtime_state():
    policy = DummyPolicy()
    policy.observe(make_context())
    policy.on_update_result(make_result())

    policy.reset()

    assert policy.state.observations == 0
    assert policy.state.retrain_attempts == 0
    assert policy.state.total_retrain_cpu_seconds == 0
    assert policy.state.last_attempt_at is None
    assert policy.state.last_observed_at is None

    policy.observe(make_context())
    assert policy.state.observations == 1


def test_context_replace_creates_new_event():
    original = make_context()
    updated = replace(original, sample_index=1)

    assert original.sample_index == 0
    assert updated.sample_index == 1


def test_no_update_inherits_common_interface():
    policy = NoUpdatePolicy()
    assert isinstance(policy, UpdatePolicy)


@pytest.mark.parametrize(
    "error",
    [None, 0.0, 1.0, 100.0, 1000000.0],
)
def test_no_update_never_triggers(error):
    policy = NoUpdatePolicy()
    context = make_context(error=error)

    policy.observe(context)
    decision = policy.should_update(context)

    assert decision.should_retrain is False
    assert decision.reason == "no_update"
    assert decision.drift_detected is False


def test_no_update_with_insufficient_training_samples():
    policy = NoUpdatePolicy()
    context = make_context(
        available_training_samples=0,
    )

    policy.observe(context)

    assert not policy.should_update(context).should_retrain


def test_no_update_across_multiple_periodic_intervals():
    policy = NoUpdatePolicy()

    for index in range(365):
        context = make_context(
            timestamp=START + timedelta(days=index),
            sample_index=index,
            error=float(index),
        )

        policy.observe(context)

        assert not policy.should_update(context).should_retrain

    assert policy.state.observations == 365
    assert policy.state.retrain_attempts == 0
    assert policy.state.accepted_updates == 0


def test_no_update_retraining_counters_remain_zero():
    policy = NoUpdatePolicy()

    for index in range(1000):
        context = make_context(
            timestamp=START + timedelta(minutes=30 * index),
            sample_index=index,
            error=float(index % 2),
        )

        policy.observe(context)
        policy.should_update(context)

    state = policy.state

    assert state.observations == 1000
    assert state.retrain_attempts == 0
    assert state.accepted_updates == 0
    assert state.rejected_updates == 0
    assert state.failed_updates == 0
    assert state.total_retrain_cpu_seconds == 0.0
    assert state.last_attempt_at is None
    assert state.last_accepted_at is None


@pytest.mark.parametrize(
    ("training_succeeded", "accepted"),
    [
        (True, True),
        (True, False),
        (False, False),
    ],
)
def test_no_update_rejects_retraining_feedback(
    training_succeeded,
    accepted,
):
    policy = NoUpdatePolicy()

    result = make_result(
        training_succeeded=training_succeeded,
        accepted=accepted,
    )

    with pytest.raises(RuntimeError, match="does not allow retraining"):
        policy.on_update_result(result)

    assert policy.state.retrain_attempts == 0
    assert policy.state.total_retrain_cpu_seconds == 0.0


def test_no_update_reset():
    policy = NoUpdatePolicy()
    context = make_context()

    policy.observe(context)
    policy.reset()

    assert policy.state.observations == 0
    assert policy.state.retrain_attempts == 0

    policy.observe(context)
    assert not policy.should_update(context).should_retrain


def test_no_update_state_isolation():
    first = NoUpdatePolicy()
    second = NoUpdatePolicy()

    first.observe(make_context())

    assert first.state.observations == 1
    assert second.state.observations == 0


def test_no_update_decision_has_no_state_side_effects():
    policy = NoUpdatePolicy()
    context = make_context()
    policy.observe(context)

    before = replace(policy.state)

    first = policy.should_update(context)
    second = policy.should_update(context)

    assert first == second
    assert policy.state == before


def stream_event(policy, index, hours, error=1.0, samples=720):
    context = make_context(
        timestamp=START + timedelta(hours=hours),
        sample_index=index,
        error=error,
        available_training_samples=samples,
    )
    policy.observe(context)
    return policy.should_update(context)


# CASE 05 — Periodic


def test_periodic_seven_day_boundary():
    policy = PeriodicPolicy(START)

    assert not stream_event(policy, 0, 167).should_retrain
    assert stream_event(policy, 1, 168).should_retrain


@pytest.mark.parametrize(
    ("succeeded", "accepted"),
    [(True, True), (True, False), (False, False)],
)
def test_periodic_schedule_advances_after_attempt(succeeded, accepted):
    policy = PeriodicPolicy(START)

    assert stream_event(policy, 0, 168).should_retrain

    policy.on_update_result(
        make_result(
            timestamp=START + timedelta(days=7),
            training_succeeded=succeeded,
            accepted=accepted,
        )
    )

    assert not stream_event(policy, 1, 169).should_retrain
    assert stream_event(policy, 2, 336).should_retrain


def test_periodic_waits_for_training_samples():
    policy = PeriodicPolicy(START, min_training_samples=720)

    decision = stream_event(policy, 0, 168, samples=719)
    assert not decision.should_retrain
    assert decision.reason == "insufficient_training_samples"

    assert stream_event(policy, 1, 169, samples=720).should_retrain


def test_periodic_skips_missed_intervals():
    policy = PeriodicPolicy(START)

    assert stream_event(policy, 0, 24 * 20).should_retrain

    policy.on_update_result(
        make_result(
            timestamp=START + timedelta(days=20),
        )
    )

    assert policy.next_update_at == START + timedelta(days=21)


def test_periodic_reset():
    policy = PeriodicPolicy(START)
    stream_event(policy, 0, 168)
    policy.on_update_result(
        make_result(
            timestamp=START + timedelta(days=7),
        )
    )

    policy.reset()

    assert policy.next_update_at == START + timedelta(days=7)
    assert policy.state.retrain_attempts == 0


def test_periodic_invalid_interval():
    with pytest.raises(ValueError):
        PeriodicPolicy(START, interval_days=0)


# CASE 06 — Error threshold


def test_threshold_warmup_and_trigger():
    policy = ErrorThresholdPolicy(1.0, window_size=3)

    assert not stream_event(policy, 0, 0, 2.0).should_retrain
    assert not stream_event(policy, 1, 1, 2.0).should_retrain
    assert stream_event(policy, 2, 2, 2.0).should_retrain


def test_threshold_missing_labels():
    policy = ErrorThresholdPolicy(1.0, window_size=2)

    stream_event(policy, 0, 0, 2.0)
    stream_event(policy, 1, 1, None)

    assert len(policy.errors) == 1
    assert stream_event(policy, 2, 2, 2.0).should_retrain


def test_threshold_equal_is_not_breach():
    policy = ErrorThresholdPolicy(
        1.0,
        window_size=1,
        degradation_ratio=0.25,
    )

    assert not stream_event(policy, 0, 0, 1.25).should_retrain
    assert stream_event(policy, 1, 1, 1.26).should_retrain


def test_threshold_waits_for_training_samples():
    policy = ErrorThresholdPolicy(
        1.0,
        window_size=1,
        min_training_samples=10,
    )

    assert not stream_event(policy, 0, 0, 2.0, samples=9).should_retrain

    assert stream_event(policy, 1, 1, 2.0, samples=10).should_retrain


def test_threshold_rearms_after_recovery():
    policy = ErrorThresholdPolicy(1.0, window_size=1)

    assert stream_event(policy, 0, 0, 2.0).should_retrain

    policy.on_update_result(make_result(accepted=False))

    assert not stream_event(policy, 1, 1, 2.0).should_retrain
    assert not stream_event(policy, 2, 2, 1.0).should_retrain
    assert stream_event(policy, 3, 3, 2.0).should_retrain


def test_threshold_accepted_update_clears_errors():
    policy = ErrorThresholdPolicy(1.0, window_size=2)

    stream_event(policy, 0, 0, 2.0)
    stream_event(policy, 1, 1, 2.0)

    policy.on_update_result(
        make_result(
            timestamp=START + timedelta(hours=1),
        )
    )

    assert policy.rolling_error is None
    assert not stream_event(policy, 2, 2, 2.0).should_retrain


def test_threshold_zero_reference():
    policy = ErrorThresholdPolicy(0.0, window_size=1)

    assert not stream_event(policy, 0, 0, 0.0).should_retrain
    assert stream_event(policy, 1, 1, 0.1).should_retrain


def test_threshold_reset_and_isolation():
    first = ErrorThresholdPolicy(1.0, window_size=1)
    second = ErrorThresholdPolicy(1.0, window_size=1)

    stream_event(first, 0, 0, 2.0)

    assert not second.errors

    first.reset()
    assert not first.errors
    assert first.state.observations == 0


# CASE 07 — Drift detector


class AlwaysDriftDetector:
    def __init__(self):
        self.drift_detected = False

    def update(self, value):
        self.drift_detected = True


def test_drift_trigger():
    policy = DriftTriggeredPolicy(AlwaysDriftDetector)

    decision = stream_event(policy, 0, 0)

    assert decision.should_retrain
    assert decision.drift_detected
    assert policy.raw_drift_count == 1


def test_drift_missing_label():
    policy = DriftTriggeredPolicy(AlwaysDriftDetector)

    assert not stream_event(policy, 0, 0, None).should_retrain

    assert policy.raw_drift_count == 0


def test_drift_signal_preserved_when_samples_insufficient():
    policy = DriftTriggeredPolicy(
        AlwaysDriftDetector,
        min_training_samples=720,
    )

    decision = stream_event(policy, 0, 0, samples=719)

    assert decision.drift_detected
    assert not decision.should_retrain
    assert policy.raw_drift_count == 1


def test_ddm_rejects_nonbinary_errors():
    policy = DriftTriggeredPolicy(
        AlwaysDriftDetector,
        detector_name="DDM",
    )

    with pytest.raises(ValueError, match="binary"):
        stream_event(policy, 0, 0, 2.0)

    assert policy.state.observations == 0


@pytest.mark.parametrize("error", [0.0, 1.0])
def test_ddm_accepts_binary_errors(error):
    policy = DriftTriggeredPolicy(
        AlwaysDriftDetector,
        detector_name="DDM",
    )
    assert stream_event(policy, 0, 0, error).drift_detected


def test_detector_recreated_on_accepted_update():
    policy = DriftTriggeredPolicy(AlwaysDriftDetector)
    old = policy.detector

    stream_event(policy, 0, 0)
    policy.on_update_result(make_result())

    assert policy.detector is not old
    assert policy.raw_drift_count == 1


def test_detector_reset():
    policy = DriftTriggeredPolicy(AlwaysDriftDetector)
    stream_event(policy, 0, 0)

    policy.reset()

    assert policy.raw_drift_count == 0
    assert policy.state.observations == 0


def test_real_adwin_interface():
    detector = make_adwin()
    detector.update(0.0)
    assert isinstance(detector.drift_detected, bool)


def test_real_ddm_interface():
    detector = make_ddm()
    detector.update(0)
    assert isinstance(detector.drift_detected, bool)


# CASE 08 — Cooldown


def test_cooldown_exact_boundary():
    guard = CooldownGuard(24)

    assert guard.allows(START, None)

    assert not guard.allows(
        START + timedelta(hours=23, minutes=59),
        START,
    )

    assert guard.allows(
        START + timedelta(hours=24),
        START,
    )


@pytest.mark.parametrize(
    ("succeeded", "accepted"),
    [(True, True), (True, False), (False, False)],
)
def test_drift_cooldown_after_every_attempt(succeeded, accepted):
    policy = DriftTriggeredPolicy(AlwaysDriftDetector)

    assert stream_event(policy, 0, 0).should_retrain

    policy.on_update_result(
        make_result(
            training_succeeded=succeeded,
            accepted=accepted,
        )
    )

    blocked = stream_event(policy, 1, 23)

    assert blocked.drift_detected
    assert not blocked.should_retrain
    assert blocked.reason == "cooldown_active"

    assert stream_event(policy, 2, 24).should_retrain
    assert policy.raw_drift_count == 3
    assert policy.state.retrain_attempts == 1


def test_cooldown_rejects_backward_time():
    with pytest.raises(ValueError):
        CooldownGuard().allows(
            START,
            START + timedelta(hours=1),
        )


def test_policies_require_observation_before_decision():
    policies = (
        PeriodicPolicy(START),
        ErrorThresholdPolicy(1.0),
        DriftTriggeredPolicy(AlwaysDriftDetector),
    )

    for policy in policies:
        with pytest.raises(ValueError):
            policy.should_update(make_context())


# CASE 09-12 — Model safety


def safety_fixture(
    actual=(10.0, 10.0, 10.0, 10.0),
    candidate=(11.0, 11.0, 11.0, 11.0),
    champion=(12.0, 12.0, 12.0, 12.0),
    baseline=(13.0, 13.0, 13.0, 13.0),
):
    ids = tuple(str(i) for i in range(len(actual)))

    validation = ValidationBatch(ids, actual, (START,) * len(ids))

    return (
        validation,
        PredictionBatch("v2", ids, candidate),
        PredictionBatch("v1", ids, champion),
        PredictionBatch("baseline", ids, baseline),
    )


def safety_state(schema=BEIJING_FEATURES):
    return ChampionState(ModelSnapshot("v1", object(), schema))


def apply_safety(
    state,
    fixture=None,
    candidate=None,
    dataset="beijing",
    **kwargs,
):
    validation, cp, hp, bp = fixture if fixture is not None else safety_fixture()

    candidate = candidate or ModelSnapshot(
        cp.model_version,
        object(),
        state.champion.feature_schema,
    )

    return state.evaluate_and_update(
        dataset=dataset,
        candidate=candidate,
        validation=validation,
        candidate_predictions=cp,
        champion_predictions=hp,
        baseline_predictions=bp,
        decision_at=START,
        **kwargs,
    )


def test_beijing_official_gates_pass():
    decision = evaluate_beijing(*safety_fixture())

    assert decision.accepted
    assert decision.gate1_pass
    assert decision.gate2_pass
    assert not decision.serving_latency_verified


def test_beijing_gate1_rejection():
    fixture = safety_fixture(candidate=(14.0,) * 4)

    decision = evaluate_beijing(*fixture)

    assert not decision.accepted
    assert decision.reason == "gate1_baseline"
    assert decision.gate2_pass is None


def test_beijing_gate2_rejection():
    fixture = safety_fixture(candidate=(11.99,) * 4)

    decision = evaluate_beijing(*fixture)

    assert decision.gate1_pass
    assert not decision.accepted
    assert decision.reason == "gate2_champion"


def test_beijing_gate1_equality_rejected():
    fixture = safety_fixture(candidate=(13.0,) * 4)

    assert not evaluate_beijing(*fixture).accepted


def test_beijing_exact_two_percent_gain():
    fixture = safety_fixture(
        actual=(0.0,) * 4,
        candidate=(1.96,) * 4,
        champion=(2.0,) * 4,
        baseline=(3.0,) * 4,
    )

    assert evaluate_beijing(*fixture).accepted


def test_beijing_rmse_gate_rejection():
    fixture = safety_fixture(
        actual=(10.0,) * 4,
        candidate=(10.0, 10.0, 10.0, 17.0),
        champion=(12.0,) * 4,
        baseline=(15.0,) * 4,
    )

    decision = evaluate_beijing(*fixture)

    assert decision.gate1_pass
    assert not decision.accepted
    assert decision.reason == "gate2_champion"


def test_beijing_calls_pr49_function(monkeypatch):
    from models.update_policies import acceptance

    original = acceptance.evaluate_gates
    calls = []

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(acceptance, "evaluate_gates", spy)

    evaluate_beijing(*safety_fixture())

    assert len(calls) == 1
    assert calls[0]["champion_metrics"] is not None


def test_metrics_calculated_from_same_labels():
    decision = evaluate_beijing(*safety_fixture())
    metrics = dict(decision.metrics)

    assert metrics["candidate_mae"] == 1.0
    assert metrics["candidate_rmse"] == 1.0
    assert metrics["champion_mae"] == 2.0
    assert metrics["persistence_mae"] == 3.0


def test_validation_duplicate_ids_rejected():
    with pytest.raises(ValueError, match="Duplicate"):
        ValidationBatch(
            ("a", "a"),
            (1.0, 2.0),
            (START, START),
        )


def test_validation_empty_rejected():
    with pytest.raises(ValueError):
        ValidationBatch((), (), ())


@pytest.mark.parametrize(
    "invalid",
    [float("nan"), float("inf"), float("-inf")],
)
def test_validation_invalid_prediction(invalid):
    with pytest.raises(ValueError, match="Non-finite"):
        PredictionBatch("v2", ("a",), (invalid,))


def test_validation_prediction_length_mismatch():
    with pytest.raises(ValueError, match="length"):
        PredictionBatch("v2", ("a", "b"), (1.0,))


def test_validation_sample_order_mismatch():
    v, c, h, b = safety_fixture()

    c = replace(c, sample_ids=tuple(reversed(c.sample_ids)))

    with pytest.raises(ValueError, match="order"):
        evaluate_beijing(v, c, h, b)


def test_validation_future_labels_rejected():
    v, c, h, b = safety_fixture()

    v = replace(
        v,
        label_available_at=(START + timedelta(hours=1),) * 4,
    )

    state = safety_state()

    with pytest.raises(ValueError, match="future"):
        apply_safety(state, fixture=(v, c, h, b))

    assert state.champion.version == "v1"
    assert not state.history


def test_validation_nonchronological_labels_rejected():
    with pytest.raises(ValueError, match="out of order"):
        ValidationBatch(
            ("a", "b"),
            (1.0, 2.0),
            (START + timedelta(hours=1), START),
        )


def test_beijing_negative_predictions_rejected():
    fixture = safety_fixture(candidate=(-1.0,) * 4)

    with pytest.raises(ValueError, match="non-negative"):
        evaluate_beijing(*fixture)


def test_champion_replacement():
    state = safety_state()
    old = state.champion

    decision = apply_safety(state)

    assert decision.accepted
    assert decision.schema_pass
    assert state.champion.version == "v2"
    assert state.previous_champion is old
    assert state.accepted_updates == 1


def test_champion_preserved_after_rejection():
    state = safety_state()
    old = state.champion

    fixture = safety_fixture(candidate=(14.0,) * 4)

    decision = apply_safety(state, fixture=fixture)

    assert not decision.accepted
    assert state.champion is old
    assert state.previous_champion is None
    assert state.rejected_updates == 1


def test_champion_schema_mismatch():
    state = safety_state()

    candidate = ModelSnapshot("v2", object(), ("invalid_feature",))

    decision = apply_safety(state, candidate=candidate)

    assert not decision.accepted
    assert not decision.schema_pass
    assert decision.reason == "feature_schema_mismatch"
    assert state.champion.version == "v1"


def test_beijing_requires_official_schema():
    state = safety_state(("invalid_feature",))

    decision = apply_safety(state)

    assert not decision.accepted
    assert not decision.schema_pass


def test_champion_candidate_estimator_independence():
    state = safety_state()

    candidate = ModelSnapshot(
        "v2",
        state.champion.estimator,
        BEIJING_FEATURES,
    )

    with pytest.raises(ValueError, match="independent"):
        apply_safety(state, candidate=candidate)


def test_champion_version_mismatch():
    state = safety_state()

    candidate = ModelSnapshot("wrong_version", object(), BEIJING_FEATURES)

    with pytest.raises(ValueError, match="version mismatch"):
        apply_safety(state, candidate=candidate)


def test_champion_duplicate_candidate_rejected():
    state = safety_state()

    apply_safety(state)

    with pytest.raises(ValueError, match="already evaluated"):
        apply_safety(state)


def test_champion_states_independent():
    first = safety_state()
    second = safety_state()

    apply_safety(first)

    assert first.champion.version == "v2"
    assert second.champion.version == "v1"
    assert not second.history


def test_elec2_accuracy_acceptance():
    fixture = safety_fixture(
        actual=(0, 1, 0, 1),
        candidate=(0, 1, 0, 1),
        champion=(0, 1, 0, 0),
        baseline=(0, 0, 0, 1),
    )

    decision = evaluate_elec2(*fixture)

    assert decision.accepted
    assert dict(decision.metrics)["candidate_accuracy"] == 1.0


def test_elec2_baseline_gate_rejection():
    fixture = safety_fixture(
        actual=(0, 1, 0, 1),
        candidate=(0, 1, 0, 0),
        champion=(0, 0, 0, 0),
        baseline=(0, 1, 0, 1),
    )

    decision = evaluate_elec2(*fixture)

    assert not decision.accepted
    assert decision.reason == "gate1_previous_label"


def test_elec2_optional_baseline_gate():
    fixture = safety_fixture(
        actual=(0, 1, 0, 1),
        candidate=(0, 1, 0, 0),
        champion=(0, 0, 0, 0),
        baseline=(0, 1, 0, 1),
    )

    decision = evaluate_elec2(*fixture, require_baseline=False)

    assert decision.accepted


def test_elec2_equal_champion_rejected():
    fixture = safety_fixture(
        actual=(0, 1, 0, 1),
        candidate=(0, 1, 0, 0),
        champion=(0, 1, 0, 0),
        baseline=(0, 0, 0, 0),
    )

    assert not evaluate_elec2(*fixture).accepted


def test_elec2_minimum_accuracy_gain():
    fixture = safety_fixture(
        actual=(0, 1, 0, 1),
        candidate=(0, 1, 0, 1),
        champion=(0, 1, 0, 0),
        baseline=(0, 0, 0, 0),
    )

    assert not evaluate_elec2(*fixture, min_accuracy_gain=0.30).accepted

    assert evaluate_elec2(*fixture, min_accuracy_gain=0.25).accepted


def test_elec2_nonbinary_prediction_rejected():
    fixture = safety_fixture(
        actual=(0, 1, 0, 1),
        candidate=(0, 1, 0, 2),
        champion=(0, 1, 0, 0),
        baseline=(0, 0, 0, 0),
    )

    with pytest.raises(ValueError, match="binary"):
        evaluate_elec2(*fixture)


def test_elec2_local_champion_replacement():
    state = safety_state(("feature_1", "feature_2"))

    fixture = safety_fixture(
        actual=(0, 1, 0, 1),
        candidate=(0, 1, 0, 1),
        champion=(0, 1, 0, 0),
        baseline=(0, 0, 0, 0),
    )

    decision = apply_safety(state, fixture=fixture, dataset="elec2")

    assert decision.accepted
    assert state.champion.version == "v2"
    assert not decision.serving_latency_verified


# CASE 13-17 — Replay integration


class SyntheticEstimator:
    def __init__(self, value):
        self.value = value


class SyntheticTrainer:
    dataset = "elec2"
    feature_schema = ("x",)

    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def fit(self, examples):
        self.calls.append(examples)

        if self.fail and len(self.calls) > 1:
            raise RuntimeError("synthetic training failure")

        majority = int(sum(s.actual for s in examples) >= len(examples) / 2)

        return SyntheticEstimator(majority)

    def predict(self, estimator, features):
        return tuple(estimator.value for _ in features)

    def fingerprint(self, estimator):
        return str(estimator.value)


def synthetic_stream():
    from models.update_policies.adapters import StreamSample

    history = tuple(
        StreamSample(
            f"history-{i}",
            START - timedelta(days=10 - i),
            START - timedelta(days=10 - i),
            (float(i),),
            0.0,
            0.0,
        )
        for i in range(10)
    )

    previous = 0.0
    stream = []

    for i in range(21):
        actual = float(i >= 2)
        now = START + timedelta(days=i)

        stream.append(
            StreamSample(
                f"test-{i}",
                now,
                now,
                (float(i),),
                actual,
                previous,
            )
        )

        previous = actual

    return history, tuple(stream)


def synthetic_config(**overrides):
    from models.update_policies.replay import ReplayConfig

    values = {
        "training_window_days": 8,
        "validation_window_days": 2,
        "min_training_samples": 2,
        "min_validation_samples": 1,
        "require_elec2_baseline": False,
    }

    values.update(overrides)
    return ReplayConfig(**values)


def test_replay_adapter_is_abstract():
    from models.update_policies.adapters import TrainerAdapter

    with pytest.raises(TypeError):
        TrainerAdapter()


def test_replay_releases_only_available_labels():
    from models.update_policies.adapters import (
        StreamSample,
        to_training_example,
    )

    sample = StreamSample(
        "sample",
        START,
        START + timedelta(hours=1),
        (1.0,),
        1.0,
        0.0,
    )

    with pytest.raises(ValueError, match="Future label"):
        to_training_example(sample, START)

    released = to_training_example(sample, START + timedelta(hours=1))

    assert released.actual == 1.0


def test_replay_windows_are_disjoint():
    from models.update_policies.replay import select_windows

    history, stream = synthetic_stream()
    decision_at = START + timedelta(days=10)

    train, validation = select_windows(
        history + stream,
        decision_at,
        synthetic_config(),
    )

    assert train
    assert validation

    assert not ({s.sample_id for s in train} & {s.sample_id for s in validation})

    assert max(s.forecast_at for s in train) < min(s.forecast_at for s in validation)

    assert all(s.label_available_at <= decision_at for s in train + validation)


def test_replay_excludes_champion_training_ids():
    from models.update_policies.replay import select_windows

    history, stream = synthetic_stream()
    decision_at = START + timedelta(days=10)

    _, validation = select_windows(
        history + stream,
        decision_at,
        synthetic_config(),
    )

    used_ids = frozenset(s.sample_id for s in validation)

    _, filtered = select_windows(
        history + stream,
        decision_at,
        synthetic_config(),
        used_ids,
    )

    assert not filtered


def test_replay_no_update_frozen():
    from models.update_policies.replay import run_replay

    history, stream = synthetic_stream()
    trainer = SyntheticTrainer()

    result = run_replay(
        trainer,
        NoUpdatePolicy(),
        history,
        stream,
        synthetic_config(),
    )

    assert len(trainer.calls) == 1
    assert result.retrain_count == 0
    assert result.retraining_cpu_seconds == 0
    assert result.initial_fingerprint == result.final_fingerprint
    assert result.metrics["accuracy"] == pytest.approx(2 / 21)
    assert result.sample_ids == tuple(s.sample_id for s in stream)


def test_replay_periodic_acceptance_and_original_predictions():
    from models.update_policies.replay import run_replay

    history, stream = synthetic_stream()

    result = run_replay(
        SyntheticTrainer(),
        PeriodicPolicy(START),
        history,
        stream,
        synthetic_config(),
    )

    assert result.retrain_count > 0
    assert result.accepted_updates > 0

    accepted = next(e for e in result.retrain_events if e.accepted)

    earlier = [p for p in result.predictions if p.forecast_at <= accepted.timestamp]

    assert all(p.model_version == "v1" for p in earlier)

    later = [p for p in result.predictions if p.forecast_at > accepted.timestamp]

    assert any(p.model_version != "v1" for p in later)

    for event in result.retrain_events:
        assert not (set(event.training_ids) & set(event.validation_ids))


def test_replay_failure_preserves_champion():
    from models.update_policies.replay import run_replay

    history, stream = synthetic_stream()

    result = run_replay(
        SyntheticTrainer(fail=True),
        PeriodicPolicy(START),
        history,
        stream,
        synthetic_config(),
    )

    assert result.failed_updates > 0
    assert result.accepted_updates == 0
    assert result.final_version == "v1"

    assert all(e.champion_before == e.champion_after for e in result.retrain_events)


@pytest.mark.parametrize("fail", [False, True])
def test_replay_attempt_telemetry(fail, monkeypatch):
    from models.update_policies import replay

    ticks = iter(range(1000))
    monkeypatch.setattr(replay, "process_time", lambda: float(next(ticks)))
    history, stream = synthetic_stream()
    result = replay.run_replay(
        SyntheticTrainer(fail=fail), PeriodicPolicy(START), history, stream, synthetic_config()
    )
    events = result.retrain_events
    assert events
    assert [e.attempt_id for e in events] == list(range(1, len(events) + 1))
    assert result.retraining_cpu_seconds == sum(e.cpu_seconds for e in events)
    assert result.retrain_count == (
        result.accepted_updates + result.rejected_updates + result.failed_updates
    )
    for event in events:
        assert event.timestamp.tzinfo is not None
        assert event.execution_started_at <= event.execution_finished_at
        assert (
            event.training_end <= event.validation_start <= event.validation_end <= event.timestamp
        )
        assert event.fit_cpu_seconds is None
        assert event.trigger_reason == "periodic_due"
        if fail:
            assert event.outcome == "failed"
            assert event.candidate_evaluation_cpu_seconds is None
            assert event.cpu_seconds > 0
        else:
            assert event.outcome == ("accepted" if event.accepted else "rejected")
            assert 0 < event.candidate_evaluation_cpu_seconds < event.cpu_seconds


def test_replay_does_not_reuse_initial_fit_cpu_after_failure():
    from models.update_policies.replay import run_replay

    class Trainer(SyntheticTrainer):
        def fit(self, examples):
            model = super().fit(examples)
            self.last_fit_cpu_seconds = 0.0
            return model

    history, stream = synthetic_stream()
    result = run_replay(
        Trainer(fail=True), PeriodicPolicy(START), history, stream, synthetic_config()
    )
    assert result.initial_fit_cpu_seconds == 0.0
    assert all(e.fit_cpu_seconds is None for e in result.retrain_events)


def test_replay_evaluation_failure_preserves_fit_measurement():
    from models.update_policies.replay import run_replay

    class Trainer(SyntheticTrainer):
        def fit(self, examples):
            self.candidate = super().fit(examples)
            self.last_fit_cpu_seconds = 0.0
            return self.candidate

        def predict(self, estimator, features):
            if len(self.calls) > 1 and estimator is self.candidate:
                raise RuntimeError("candidate evaluation failed")
            return super().predict(estimator, features)

    history, stream = synthetic_stream()
    result = run_replay(Trainer(), PeriodicPolicy(START), history, stream, synthetic_config())
    assert result.failed_updates == result.retrain_count > 0
    assert result.rejected_updates == result.accepted_updates == 0
    for event in result.retrain_events:
        assert event.outcome == "failed" and event.training_succeeded
        assert event.fit_cpu_seconds == 0.0
        assert event.candidate_evaluation_cpu_seconds >= 0
        assert event.champion_before == event.champion_after


def test_replay_drift_cooldown():
    from models.update_policies.replay import run_replay

    history, stream = synthetic_stream()

    result = run_replay(
        SyntheticTrainer(),
        DriftTriggeredPolicy(
            AlwaysDriftDetector,
            cooldown_hours=48,
        ),
        history,
        stream,
        synthetic_config(),
    )

    times = [e.timestamp for e in result.retrain_events]

    assert len(times) >= 2
    assert all(b - a >= timedelta(hours=48) for a, b in zip(times, times[1:], strict=False))

    assert len(result.drift_events) >= result.retrain_count
    assert any(e.cooldown_active for e in result.drift_events)


def test_replay_error_threshold():
    from models.update_policies.replay import run_replay

    history, stream = synthetic_stream()

    result = run_replay(
        SyntheticTrainer(),
        ErrorThresholdPolicy(
            reference_error=0.1,
            window_size=2,
        ),
        history,
        stream,
        synthetic_config(),
    )

    assert result.retrain_count > 0


def test_replay_comparison_has_equal_population():
    from models.update_policies.evaluation import compare_results
    from models.update_policies.replay import run_replay

    history, stream = synthetic_stream()

    results = tuple(
        run_replay(
            SyntheticTrainer(),
            policy,
            history,
            stream,
            synthetic_config(),
        )
        for policy in (
            NoUpdatePolicy(),
            PeriodicPolicy(START),
            ErrorThresholdPolicy(0.1, window_size=2),
            DriftTriggeredPolicy(AlwaysDriftDetector),
        )
    )

    rows = compare_results(results)

    assert len(rows) == 4
    assert len({r.sample_ids for r in results}) == 1

    assert all(r.total_cpu_seconds >= r.retraining_cpu_seconds >= 0 for r in results)

    assert all(
        r.retrain_count == r.accepted_updates + r.rejected_updates + r.failed_updates
        for r in results
    )


def test_replay_rejects_future_initial_labels():
    from models.update_policies.replay import run_replay

    history, stream = synthetic_stream()

    invalid = replace(
        history[0],
        label_available_at=START + timedelta(days=1),
    )

    with pytest.raises(ValueError):
        run_replay(
            SyntheticTrainer(),
            NoUpdatePolicy(),
            (invalid,) + history[1:],
            stream,
            synthetic_config(),
        )


def test_replay_rejects_duplicate_samples():
    from models.update_policies.replay import run_replay

    history, stream = synthetic_stream()

    with pytest.raises(ValueError, match="Duplicate"):
        run_replay(
            SyntheticTrainer(),
            NoUpdatePolicy(),
            history,
            stream + (stream[-1],),
            synthetic_config(),
        )


def test_replay_rejects_wrong_previous_label():
    from models.update_policies.replay import run_replay

    history, stream = synthetic_stream()

    invalid = replace(stream[0], baseline=1.0)

    with pytest.raises(ValueError, match="Previous-label"):
        run_replay(
            SyntheticTrainer(),
            NoUpdatePolicy(),
            history,
            (invalid,) + stream[1:],
            synthetic_config(),
        )


def test_replay_metrics():
    from models.update_policies.evaluation import calculate_metrics

    regression = calculate_metrics(
        "beijing",
        (10.0, 20.0),
        (12.0, 16.0),
    )

    assert regression["mae"] == 3.0
    assert regression["rmse"] == pytest.approx(10**0.5)

    assert (
        calculate_metrics(
            "elec2",
            (0.0, 1.0),
            (0.0, 0.0),
        )["accuracy"]
        == 0.5
    )


class SyntheticBeijingTrainer(SyntheticTrainer):
    dataset = "beijing"
    feature_schema = BEIJING_FEATURES

    def fit(self, examples):
        self.calls.append(examples)
        value = sum(s.actual for s in examples) / len(examples)

        return SyntheticEstimator(value)


def test_beijing_delayed_labels_and_batched_stations():
    from models.update_policies.adapters import StreamSample
    from models.update_policies.replay import run_replay

    features = ("station", 10.0) + (0.0,) * 11

    history = tuple(
        StreamSample(
            f"history-{i}",
            START - timedelta(days=5 - i),
            START - timedelta(days=5 - i) + timedelta(hours=1),
            features,
            10.0,
            10.0,
        )
        for i in range(5)
    )

    stream = tuple(
        StreamSample(
            f"{hour}-{station}",
            START + timedelta(hours=hour),
            START + timedelta(hours=hour + 1),
            (station, 10.0) + (0.0,) * 11,
            20.0,
            10.0,
        )
        for hour in range(3)
        for station in ("a", "b")
    )

    trainer = SyntheticBeijingTrainer()

    result = run_replay(
        trainer,
        NoUpdatePolicy(),
        history,
        stream,
        synthetic_config(),
    )

    assert len(result.predictions) == 6
    assert len(trainer.calls) == 1
    assert result.metrics["mae"] == 10.0
    assert result.baseline_metrics["mae"] == 10.0

    assert all(
        p.label_available_at - p.forecast_at == timedelta(hours=1) for p in result.predictions
    )


def test_beijing_rejects_wrong_label_delay():
    from models.update_policies.adapters import StreamSample
    from models.update_policies.replay import run_replay

    features = ("station", 10.0) + (0.0,) * 11

    history = tuple(
        StreamSample(
            str(i),
            START - timedelta(days=i + 1),
            START - timedelta(days=i + 1) + timedelta(hours=1),
            features,
            10.0,
            10.0,
        )
        for i in range(3)
    )

    stream = (
        StreamSample(
            "invalid",
            START,
            START,
            features,
            10.0,
            10.0,
        ),
    )

    with pytest.raises(ValueError, match="one-hour"):
        run_replay(
            SyntheticBeijingTrainer(),
            NoUpdatePolicy(),
            history,
            stream,
            synthetic_config(),
        )


def _temporal_boundary_sample(timestamp, *, delay_hours=1):
    from models.update_policies.adapters import StreamSample

    return StreamSample(
        sample_id=timestamp.isoformat(),
        forecast_at=timestamp - timedelta(hours=delay_hours),
        label_available_at=timestamp,
        features=(1.0,),
        actual=1.0,
        baseline=1.0,
    )


def test_beijing_target_axis_exact_hour_windows():
    from models.update_policies.replay import ReplayConfig, select_windows

    now = START + timedelta(days=100)

    history = tuple(
        _temporal_boundary_sample(now - timedelta(hours=offset))
        for offset in range(97 * 24, -2, -1)
    )

    train, validation = select_windows(
        history,
        now,
        ReplayConfig(),
        time_axis="label_available_at",
    )

    assert len(train) == 90 * 24
    assert len(validation) == 7 * 24

    assert train[0].label_available_at == (now - timedelta(days=97) + timedelta(hours=1))

    assert train[-1].label_available_at == (now - timedelta(days=7))

    assert validation[0].label_available_at == (now - timedelta(days=7) + timedelta(hours=1))

    assert validation[-1].label_available_at == now

    assert not ({s.sample_id for s in train} & {s.sample_id for s in validation})

    assert all(s.label_available_at <= now for s in train + validation)


def test_beijing_target_axis_excludes_champion_training():
    from models.update_policies.replay import ReplayConfig, select_windows

    now = START + timedelta(days=100)

    sample = _temporal_boundary_sample(now - timedelta(hours=1))

    _, validation = select_windows(
        (sample,),
        now,
        ReplayConfig(),
        frozenset({sample.sample_id}),
        time_axis="label_available_at",
    )

    assert validation == ()


def test_beijing_future_target_is_not_available():
    from models.update_policies.replay import ReplayConfig, select_windows

    now = START + timedelta(days=100)

    sample = _temporal_boundary_sample(now + timedelta(hours=1))

    assert sample.forecast_at == now

    train, validation = select_windows(
        (sample,),
        now,
        ReplayConfig(),
        time_axis="label_available_at",
    )

    assert train == ()
    assert validation == ()


def test_elec2_default_window_semantics_preserved():
    from models.update_policies.replay import ReplayConfig, select_windows

    now = START + timedelta(days=100)

    history = tuple(
        _temporal_boundary_sample(
            now - timedelta(hours=offset),
            delay_hours=0,
        )
        for offset in range(97 * 24, -1, -1)
    )

    config = ReplayConfig()

    default = select_windows(
        history,
        now,
        config,
    )

    explicit = select_windows(
        history,
        now,
        config,
        time_axis="forecast_at",
    )

    assert default == explicit

    train, validation = default

    assert len(train) == 90 * 24
    assert len(validation) == 7 * 24 + 1

    assert train[0].forecast_at == (now - timedelta(days=97))

    assert validation[0].forecast_at == (now - timedelta(days=7))


def test_invalid_window_time_axis_rejected():
    from models.update_policies.replay import ReplayConfig, select_windows

    with pytest.raises(
        ValueError,
        match="Unsupported window time axis",
    ):
        select_windows(
            (),
            START,
            ReplayConfig(),
            time_axis="unsupported",
        )


# CASE 10G — Hybrid Policy


def test_hybrid_periodic_without_label():
    from models.update_policies.policies import HybridPolicy

    policy = HybridPolicy(START, detector_factory=AlwaysDriftDetector)

    assert not stream_event(policy, 0, 167, None).should_retrain

    decision = stream_event(policy, 1, 168, None)

    assert decision.should_retrain
    assert not decision.drift_detected
    assert decision.reason == "periodic_due"


def test_hybrid_simultaneous_triggers_are_deduplicated():
    from models.update_policies.policies import HybridPolicy

    policy = HybridPolicy(START, detector_factory=AlwaysDriftDetector)

    decision = stream_event(policy, 0, 168)

    assert decision.should_retrain
    assert decision.drift_detected
    assert decision.reason == "periodic_and_drift"

    policy.on_update_result(make_result(timestamp=START + timedelta(hours=168)))

    assert policy.state.retrain_attempts == 1
    assert policy.next_update_at == START + timedelta(days=14)


def test_hybrid_drift_does_not_shift_periodic_schedule():
    from models.update_policies.policies import HybridPolicy

    policy = HybridPolicy(START, detector_factory=AlwaysDriftDetector)

    decision = stream_event(policy, 0, 48)

    assert decision.should_retrain
    assert decision.reason == "drift_detected"

    policy.on_update_result(make_result(timestamp=START + timedelta(hours=48)))

    assert policy.next_update_at == START + timedelta(days=7)


def test_hybrid_periodic_not_blocked_by_drift_cooldown():
    from models.update_policies.policies import HybridPolicy

    policy = HybridPolicy(START, detector_factory=AlwaysDriftDetector)

    assert stream_event(policy, 0, 167).should_retrain

    policy.on_update_result(make_result(timestamp=START + timedelta(hours=167)))

    decision = stream_event(policy, 1, 168)

    assert decision.should_retrain
    assert decision.drift_detected
    assert decision.reason == "periodic_due_drift_cooldown"

    policy.on_update_result(make_result(timestamp=START + timedelta(hours=168)))

    assert not stream_event(policy, 2, 191).should_retrain
    assert stream_event(policy, 3, 192).should_retrain


def test_hybrid_insufficient_samples():
    from models.update_policies.policies import HybridPolicy

    policy = HybridPolicy(
        START,
        detector_factory=AlwaysDriftDetector,
        min_training_samples=720,
    )

    decision = stream_event(policy, 0, 168, samples=719)

    assert decision.drift_detected
    assert not decision.should_retrain


@pytest.mark.parametrize(
    ("succeeded", "accepted"),
    [(True, True), (True, False), (False, False)],
)
def test_hybrid_schedule_advances_after_attempt(succeeded, accepted):
    from models.update_policies.policies import HybridPolicy

    policy = HybridPolicy(START, detector_factory=AlwaysDriftDetector)

    assert stream_event(policy, 0, 168).should_retrain

    policy.on_update_result(
        make_result(
            timestamp=START + timedelta(hours=168),
            training_succeeded=succeeded,
            accepted=accepted,
        )
    )

    assert policy.state.retrain_attempts == 1
    assert policy.next_update_at == START + timedelta(days=14)


def test_hybrid_reset():
    from models.update_policies.policies import HybridPolicy

    policy = HybridPolicy(START, detector_factory=AlwaysDriftDetector)

    stream_event(policy, 0, 168)

    policy.on_update_result(make_result(timestamp=START + timedelta(hours=168)))

    policy.reset()

    assert policy.state.retrain_attempts == 0
    assert policy.raw_drift_count == 0
    assert policy.next_update_at == START + timedelta(days=7)


def test_hybrid_replay_no_duplicate_attempts():
    from models.update_policies.policies import HybridPolicy
    from models.update_policies.replay import run_replay

    history, stream = synthetic_stream()

    result = run_replay(
        SyntheticTrainer(),
        HybridPolicy(
            START,
            detector_factory=AlwaysDriftDetector,
            cooldown_hours=48,
        ),
        history,
        stream,
        synthetic_config(),
    )

    timestamps = [e.timestamp for e in result.retrain_events]

    assert timestamps
    assert len(timestamps) == len(set(timestamps))
    assert result.failed_updates == 0
    assert result.sample_ids == tuple(s.sample_id for s in stream)

    for event in result.drift_events:
        if event.cooldown_active:
            assert not event.trigger_retraining


# CASE 10H — Evaluator output contract.


def evaluator_fixture(delay=0, policy="NoUpdatePolicy"):
    from models.update_policies.evaluation import (
        PredictionRecord,
        ReplayResult,
    )

    predictions = (
        PredictionRecord(
            "prediction-1",
            START,
            START + timedelta(hours=1 + delay),
            "v1",
            10.0,
            11.0,
            12.0,
        ),
    )

    return ReplayResult(
        dataset="beijing",
        policy=policy,
        predictions=predictions,
        drift_events=(),
        retrain_events=(),
        metrics={"mae": 1.0, "rmse": 1.0},
        baseline_metrics={"mae": 2.0, "rmse": 2.0},
        total_cpu_seconds=2.0,
        initial_training_cpu_seconds=1.0,
        retraining_cpu_seconds=0.0,
        initial_version="v1",
        final_version="v1",
        initial_fingerprint="test",
        final_fingerprint="test",
    )


def test_evaluator_complete_matrix_and_columns():
    from models.update_policies.evaluation import (
        BEIJING_POLICY_NAMES,
        PREDICTION_COLUMNS,
        RUN_COLUMNS,
        build_beijing_evaluator_tables,
    )

    runs = [
        (
            f"{policy}-{delay}",
            delay,
            42,
            evaluator_fixture(delay, policy),
        )
        for policy in BEIJING_POLICY_NAMES
        for delay in (0, 24, 72)
    ]

    predictions, table = build_beijing_evaluator_tables(runs)

    assert len(predictions) == 12
    assert len(table) == 12
    assert tuple(predictions.columns) == PREDICTION_COLUMNS
    assert tuple(table.columns) == RUN_COLUMNS
    assert predictions.prediction_id.nunique() == 1
    assert table.run_id.nunique() == 12

    # Validate serialization without writing local artifacts.
    assert predictions.to_csv(index=False)
    assert table.to_csv(index=False)


def test_evaluator_requires_full_matrix():
    from models.update_policies.evaluation import (
        build_beijing_evaluator_tables,
    )

    with pytest.raises(ValueError, match="Incomplete"):
        build_beijing_evaluator_tables([("run-1", 0, 42, evaluator_fixture())])


def test_evaluator_smoke_matrix():
    from models.update_policies.evaluation import (
        build_beijing_evaluator_tables,
    )

    predictions, table = build_beijing_evaluator_tables(
        [("run-1", 0, 42, evaluator_fixture())],
        allow_incomplete_matrix=True,
    )

    assert len(predictions) == len(table) == 1


def test_evaluator_duplicate_run_id():
    from models.update_policies.evaluation import (
        build_beijing_evaluator_tables,
    )

    row = ("run-1", 0, 42, evaluator_fixture())

    with pytest.raises(ValueError, match="Duplicate run ID"):
        build_beijing_evaluator_tables(
            [row, row],
            allow_incomplete_matrix=True,
        )


def test_evaluator_duplicate_combination():
    from models.update_policies.evaluation import (
        build_beijing_evaluator_tables,
    )

    with pytest.raises(ValueError, match="Duplicate policy"):
        build_beijing_evaluator_tables(
            [
                ("run-1", 0, 42, evaluator_fixture()),
                ("run-2", 0, 42, evaluator_fixture()),
            ],
            allow_incomplete_matrix=True,
        )


def test_evaluator_rejects_wrong_label_availability():
    from models.update_policies.evaluation import (
        build_beijing_evaluator_tables,
    )

    with pytest.raises(ValueError, match="Label availability"):
        build_beijing_evaluator_tables(
            [("run-1", 24, 42, evaluator_fixture())],
            allow_incomplete_matrix=True,
        )


def test_evaluator_rejects_inconsistent_population():
    from models.update_policies.evaluation import (
        build_beijing_evaluator_tables,
    )

    reference = evaluator_fixture()
    delayed = evaluator_fixture(24)

    changed = replace(delayed.predictions[0], actual=99.0)
    delayed = replace(delayed, predictions=(changed,))

    with pytest.raises(ValueError, match="populations differ"):
        build_beijing_evaluator_tables(
            [
                ("run-1", 0, 42, reference),
                ("run-2", 24, 42, delayed),
            ],
            allow_incomplete_matrix=True,
        )


def test_evaluator_rejects_invalid_cpu():
    from models.update_policies.evaluation import (
        build_beijing_evaluator_tables,
    )

    result = replace(
        evaluator_fixture(),
        initial_training_cpu_seconds=-1.0,
    )

    with pytest.raises(ValueError, match="CPU"):
        build_beijing_evaluator_tables(
            [("run-1", 0, 42, result)],
            allow_incomplete_matrix=True,
        )


def test_evaluator_rejects_elec2():
    from models.update_policies.evaluation import (
        build_beijing_evaluator_tables,
    )

    result = replace(evaluator_fixture(), dataset="elec2")

    with pytest.raises(ValueError, match="Beijing evaluator"):
        build_beijing_evaluator_tables(
            [("run-1", 0, 42, result)],
            allow_incomplete_matrix=True,
        )


@pytest.mark.parametrize(
    "name,expected",
    [("ExternalDriftPolicy", "Drift-triggered"), ("ExternalHybridPolicy", "Periodic + drift")],
)
def test_evaluator_external_names_preserve_four_policy_contract(name, expected):
    from models.update_policies.evaluation import build_beijing_evaluator_tables

    predictions, runs = build_beijing_evaluator_tables(
        [("external-event-control", 0, 42, evaluator_fixture(policy=name))],
        allow_incomplete_matrix=True,
    )
    assert set(predictions.policy) == {expected}
    assert set(runs.policy) == {expected}
