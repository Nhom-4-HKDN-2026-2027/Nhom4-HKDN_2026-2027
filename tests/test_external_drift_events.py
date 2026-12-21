"""External-event control tests on the checksummed genuine five-event export.

Restore the artifact referenced by the Q1-A metadata if these local tests skip.
Corrupted copies below are validation tests, never experimental observations.
"""

import ast
import hashlib
import json
import os
import subprocess
from copy import deepcopy
from datetime import timedelta
from pathlib import Path

import pytest

from models.update_policies.evaluation import BEIJING_POLICY_NAMES
from models.update_policies.policies import (
    ExternalDriftPolicy,
    ExternalHybridPolicy,
    PolicyContext,
    UpdateResult,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def genuine():
    path = Path(os.environ.get("HKDN_DRIFT_EVENTS_PATH", ""))
    digest = os.environ.get("HKDN_DRIFT_EVENTS_SHA256")
    if not path.is_file() or not digest:
        pytest.skip("Set the path and SHA256 of verified owner ZIP-derived UTC events")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    return json.loads(path.read_text())


def context(time, index=0):
    return PolicyContext(time, index, 720, "research-control")


def feedback(time):
    meta = json.loads(
        (ROOT / "models/reports/update_policies/sprint3-final/run_metadata.json").read_text()
    )
    run = next(r for r in meta["runs"] if r["policy"] == "Weekly")
    return UpdateResult(
        time, True, False, run["retrain_cpu_seconds"] / run["retrain_count"], "test_rejected"
    )


def test_clock_dedup_suppression_and_rejected_attempt(genuine, monkeypatch):
    monkeypatch.setattr(
        "models.update_policies.policies.make_adwin",
        lambda: pytest.fail("External mode must never instantiate ADWIN"),
    )
    policy = ExternalDriftPolicy(genuine + deepcopy(genuine))
    assert len(policy.events) == 5
    time = policy.event_times[0]
    early = context(time - timedelta(seconds=1))
    policy.observe(early)
    assert not policy.should_update(early).should_retrain
    at = context(time, 1)
    policy.observe(at)
    assert policy.should_update(at).should_retrain
    policy.on_update_result(feedback(time))
    again = context(time, 2)
    policy.observe(again)
    assert not policy.should_update(again).should_retrain
    for index, timestamp in enumerate(policy.event_times[1:], 3):
        at = context(timestamp, index)
        policy.observe(at)
        assert not policy.should_update(at).should_retrain
    assert len(policy.event_audit) == 5
    assert [r["status"] for r in policy.event_audit] == ["attempted"] + ["producer_suppressed"] * 4
    assert policy.state.retrain_attempts == policy.state.rejected_updates == 1
    assert policy.state.accepted_updates == policy.state.failed_updates == 0
    assert all(r["observed_at"] >= r["detected_at"] for r in policy.event_audit)
    policy.reset()
    assert not policy.event_audit and not policy.state.retrain_attempts
    at = context(time)
    policy.observe(at)
    assert policy.should_update(at).should_retrain


@pytest.mark.parametrize("hours,allowed", [(23, False), (24, True)])
def test_24h_training_cooldown_is_distinct_from_four_window_suppression(genuine, hours, allowed):
    policy = ExternalDriftPolicy(genuine)
    time = policy.event_times[0]
    policy._last_drift_attempt_at = time - timedelta(hours=hours)
    at = context(time)
    policy.observe(at)
    assert policy.should_update(at).should_retrain is allowed
    assert policy.events[0]["retrain"]["cooldown_windows"] == 4


def test_weekly_is_not_blocked_by_drift_cooldown(genuine):
    drift = ExternalDriftPolicy(genuine)
    time = drift.event_times[0]
    policy = ExternalHybridPolicy(genuine, start_at=time - timedelta(days=7))
    previous = time - timedelta(hours=23)
    policy._last_drift_attempt_at = previous
    at = context(time)
    policy.observe(at)
    assert policy.should_update(at).should_retrain
    policy.on_update_result(feedback(time))
    assert policy._last_drift_attempt_at == previous
    assert policy.periodic.next_update_at == time + timedelta(days=7)
    assert policy.event_audit[0]["status"] == "cooldown_active"


def test_simultaneous_weekly_and_external_event_produce_one_attempt(genuine):
    time = ExternalDriftPolicy(genuine).event_times[0]
    policy = ExternalHybridPolicy(genuine, start_at=time - timedelta(days=7))
    at = context(time)
    policy.observe(at)
    assert policy.should_update(at).reason == "periodic_and_external_drift"
    policy.on_update_result(feedback(time))
    at = context(time, 1)
    policy.observe(at)
    assert not policy.should_update(at).should_retrain
    assert policy.state.retrain_attempts == 1
    assert policy._last_drift_attempt_at == time
    assert policy.periodic.next_update_at == time + timedelta(days=7)


@pytest.mark.parametrize("corruption", ["naive", "conflict", "flag", "window_end", "order"])
def test_reject_corrupted_real_exports(genuine, corruption):
    events = deepcopy(genuine)
    if corruption == "naive":
        events[0]["detected_at"]["time"] = events[0]["detected_at"]["time"].split("+")[0]
    elif corruption == "conflict":
        duplicate = deepcopy(events[0])
        duplicate["severity"] = "high"
        assert duplicate != events[0]
        events.append(duplicate)
    elif corruption == "flag":
        events[0]["retrain"]["trigger"] = "false"
    elif corruption == "window_end":
        events[0]["window"]["end_time"] = events[1]["window"]["end_time"]
    else:
        events.reverse()
    with pytest.raises((ValueError, TypeError)):
        ExternalDriftPolicy(events)


def test_no_fifth_evaluator_policy():
    assert len(BEIJING_POLICY_NAMES) == 4
    assert len(set(BEIJING_POLICY_NAMES.values())) == 4


def test_original_policy_implementations_unchanged_for_q1a_reuse():
    current = ast.parse((ROOT / "models/update_policies/policies.py").read_text())
    old = ast.parse(
        subprocess.check_output(
            [
                "git",
                "show",
                "cad2099623938e5352218d6408772e341b17cb4b:models/update_policies/policies.py",
            ],
            cwd=ROOT,
            text=True,
        )
    )
    originals = {node.name: node for node in old.body if isinstance(node, ast.ClassDef)}
    latest = {node.name: node for node in current.body if isinstance(node, ast.ClassDef)}
    for name, node in originals.items():
        assert ast.dump(node, include_attributes=False) == ast.dump(
            latest[name], include_attributes=False
        )


def test_replay_logs_unknown_error_for_label_free_forecast_tick(genuine):
    # Existing unit replay fixture exercises control flow, never benchmark data.
    from dataclasses import replace

    from test_update_policies import SyntheticTrainer, synthetic_config, synthetic_stream

    from models.update_policies.replay import run_replay

    policy = ExternalDriftPolicy(genuine, min_training_samples=2)
    history, stream = synthetic_stream()
    shift = policy.event_times[0] - stream[0].forecast_at
    history = tuple(
        replace(
            s,
            forecast_at=s.forecast_at + shift,
            label_available_at=s.label_available_at + shift + timedelta(hours=24),
        )
        for s in history
    )
    stream = tuple(
        replace(
            s,
            forecast_at=s.forecast_at + shift,
            label_available_at=s.label_available_at + shift + timedelta(hours=24),
        )
        for s in stream
    )
    history = (replace(history[0], baseline=None), *history[1:])
    result = run_replay(
        SyntheticTrainer(), policy, history, stream, synthetic_config(elec2_label_delay_hours=24)
    )
    assert result.drift_events[0].error is None
    assert result.drift_events[0].timestamp == policy.event_times[0]


def test_owner_zip_loader_checks_original_bytes(tmp_path):
    import importlib.util

    archive = Path.home() / "Downloads/HKDN_Khiem_Drift_Export.zip"
    if not archive.is_file():
        pytest.skip("Owner ZIP required for checksum verification")
    spec = importlib.util.spec_from_file_location(
        "full_q1", ROOT / "models/reports/update_policies/sprint3-final/reproduce.py"
    )
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    events = runner.load_events(archive, tmp_path)
    assert len(events) == 5 and sum(e["retrain"]["trigger"] for e in events) == 1
    assert all(e["detected_at"]["time"].endswith("+00:00") for e in events)
    damaged = tmp_path / "corrupted.zip"
    damaged.write_bytes(archive.read_bytes() + b"corruption-for-negative-test")
    with pytest.raises(AssertionError):
        runner.load_events(damaged, tmp_path)
