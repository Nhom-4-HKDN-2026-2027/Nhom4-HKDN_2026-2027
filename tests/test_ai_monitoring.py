from types import SimpleNamespace

import pytest

from retraining.ai_monitoring import summarize_ai_replay


def make_result(events, declared_cpu):
    return SimpleNamespace(
        dataset="beijing",
        policy="PeriodicPolicy",
        predictions=(),
        drift_events=(),
        retrain_events=events,
        initial_training_cpu_seconds=0.5,
        retraining_cpu_seconds=declared_cpu,
    )


def event(attempt_id, cpu, *, succeeded=True, accepted=False):
    return SimpleNamespace(
        attempt_id=attempt_id,
        cpu_seconds=cpu,
        training_succeeded=succeeded,
        accepted=accepted,
    )


def test_counts_all_attempt_costs_separately_from_acceptance():
    result = make_result(
        (
            event(1, 0.2, accepted=True),
            event(2, 0.3),
            event(3, 0.1, succeeded=False),
        ),
        declared_cpu=0.6,
    )
    summary = summarize_ai_replay(result)
    assert summary["training_attempts"] == 3
    assert summary["accepted_experimental_updates"] == 1
    assert summary["rejected_updates"] == 1
    assert summary["failed_updates"] == 1
    assert summary["update_attempt_cpu_seconds"] == pytest.approx(0.6)
    assert summary["initial_cpu_seconds"] == 0.5


def test_cpu_mismatch_is_rejected():
    result = make_result((event(1, 0.2),), declared_cpu=0.9)
    with pytest.raises(ValueError, match="accounting"):
        summarize_ai_replay(result)


def test_duplicate_attempt_is_rejected():
    result = make_result(
        (event(1, 0.2), event(1, 0.2)),
        declared_cpu=0.4,
    )
    with pytest.raises(ValueError, match="Duplicate"):
        summarize_ai_replay(result)


def test_no_update_has_zero_update_cost():
    summary = summarize_ai_replay(make_result((), declared_cpu=0))
    assert summary["training_attempts"] == 0
    assert summary["update_attempt_cpu_seconds"] == 0


def test_explicit_post_fit_failure_is_failed_not_rejected():
    attempt = event(1, 0.2, succeeded=True)
    attempt.outcome = "failed"
    summary = summarize_ai_replay(make_result((attempt,), 0.2))
    assert summary["failed_updates"] == 1
    assert summary["rejected_updates"] == 0


@pytest.mark.parametrize(
    "outcome,succeeded,accepted",
    [
        ("accepted", True, False),
        ("rejected", False, False),
        ("failed", True, True),
        ("unknown", True, False),
    ],
)
def test_inconsistent_explicit_outcomes_are_rejected(outcome, succeeded, accepted):
    attempt = event(1, 0.2, succeeded=succeeded, accepted=accepted)
    attempt.outcome = outcome
    with pytest.raises(ValueError):
        summarize_ai_replay(make_result((attempt,), 0.2))
