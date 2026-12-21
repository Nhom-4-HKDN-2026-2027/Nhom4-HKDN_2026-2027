"""Unit control-flow checks; fixtures are not benchmark observations."""

import importlib.util
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from models.update_policies.policies import PolicyContext, UpdateResult

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "supplementary", ROOT / "models/reports/update_policies/sprint3-final/reproduce.py"
)
supp = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(supp)


def observe(policy, index, now, error):
    context = PolicyContext(now, index, 1000, "v1", error)
    policy.observe(context)
    return policy.should_update(context)


def test_window_label_warmup_and_rearm_after_rejected_attempt():
    policy = supp.SupplementaryErrorThresholdPolicy(10.0)
    now = datetime(2016, 1, 1, tzinfo=UTC)
    assert not observe(policy, 0, now, None).should_retrain
    for i in range(1, 100):
        assert not observe(policy, i, now, 13.0).should_retrain
    assert observe(policy, 100, now, 13.0).should_retrain
    policy.on_update_result(UpdateResult(now, True, False, 1.0, "gate2_champion"))
    assert not observe(policy, 101, now + timedelta(hours=25), 13.0).should_retrain
    for i in range(102, 202):
        observe(policy, i, now + timedelta(hours=25), 0.0)
    for i in range(202, 302):
        decision = observe(policy, i, now + timedelta(hours=25), 13.0)
    assert decision.should_retrain


@pytest.mark.parametrize("hours,allowed", [(23, False), (24, True)])
def test_simulation_cooldown_counts_rejected_attempts(hours, allowed):
    policy = supp.SupplementaryErrorThresholdPolicy(10.0)
    now = datetime(2016, 1, 1, tzinfo=UTC)
    for i in range(100):
        observe(policy, i, now, 13.0)
    policy.on_update_result(UpdateResult(now, True, False, 1.0, "gate2_champion"))
    for i in range(100, 200):
        observe(policy, i, now + timedelta(hours=1), 0.0)
    for i in range(200, 300):
        decision = observe(policy, i, now + timedelta(hours=hours), 13.0)
    assert decision.should_retrain is allowed


def test_final_pull_requires_verified_destination_and_manifest(tmp_path):
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "models/reports/update_policies/sprint3-final/reproduce.py"),
            "pull",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "pull requires destination" in result.stderr


@pytest.mark.parametrize("error,trigger", [(12.0, False), (12.0001, True)])
def test_strict_threshold_boundary(error, trigger):
    policy = supp.SupplementaryErrorThresholdPolicy(10.0)
    now = datetime(2016, 1, 1, tzinfo=UTC)
    for i in range(100):
        decision = observe(policy, i, now, error)
    assert decision.should_retrain is trigger


def test_accepted_update_resets_error_window():
    policy = supp.SupplementaryErrorThresholdPolicy(10.0)
    now = datetime(2016, 1, 1, tzinfo=UTC)
    for i in range(100):
        observe(policy, i, now, 13.0)
    policy.on_update_result(UpdateResult(now, True, True, 1.0, "metric_gates_passed"))
    assert len(policy.errors) == 0
    for i in range(100, 199):
        assert not observe(policy, i, now + timedelta(hours=24), 13.0).should_retrain
    assert observe(policy, 199, now + timedelta(hours=24), 13.0).should_retrain
