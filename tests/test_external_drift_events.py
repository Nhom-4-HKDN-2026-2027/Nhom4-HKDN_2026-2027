"""External-event control tests on the checksummed genuine five-event export.

Restore the artifact referenced by the Q1-A metadata if these local tests skip.
Corrupted copies below are validation tests, never experimental observations.
"""

import ast
import hashlib
import json
import os
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from models.update_policies.evaluation import BEIJING_POLICY_NAMES
from models.update_policies.policies import (
    ExternalDriftPolicy,
    ExternalHybridPolicy,
    K2OpportunityHybridPolicy,
    K2OpportunityPolicy,
    PolicyContext,
    UpdateResult,
)

ROOT = Path(__file__).resolve().parents[1]


def test_k2_source_artifact_remains_unmodified_and_unready_for_replay():
    path = ROOT / (
        "notebooks/label_free_detection_prototype/drift_events_beijing_all12_2016_k2.json"
    )
    payload = path.read_bytes()
    assert hashlib.sha256(payload).hexdigest() == (
        "4801480857441d490e1f54eab2141d1d17fdeed1021aeeaf96d02ba6f3a57cb5"
    )
    events = json.loads(payload)
    assert len({event["event_id"] for event in events}) == len(events)
    for event in events:
        assert event["dataset"] == "Beijing-" + event["station"]
        assert event["schema_version"] == "drift_event/1.0"
        assert event["detector"] == "ks_harmonic_neff_k2"
        assert event["detected_at"]["time"] == event["window"]["end_time"]
        assert datetime.fromisoformat(event["detected_at"]["time"]).tzinfo is None
    with pytest.raises(ValueError, match="Expected Beijing ks_harmonic_neff events"):
        ExternalDriftPolicy(events)
    assert path.read_bytes() == payload


def test_k2_runner_pins_official_global_opportunity_source():
    from scripts.run_k2_quarterly_benchmark import official_opportunities

    opportunities, digest = official_opportunities()
    assert digest == "9c03399148ca2bd409ed4f84b0c2d423d68f872f1b7db25506effa45534caca1"
    assert len(opportunities) == 4
    assert [event["available_at_utc"] for event in opportunities] == [
        "2016-01-02T16:00:00Z",
        "2016-02-06T16:00:00Z",
        "2016-04-16T16:00:00Z",
        "2016-07-09T16:00:00Z",
    ]


def test_k2_runner_uses_pinned_metadata_when_source_commit_is_not_fetched(monkeypatch):
    import subprocess

    from scripts.run_k2_quarterly_benchmark import official_opportunities

    def unavailable(*_args, **_kwargs):
        raise subprocess.CalledProcessError(128, "git show")

    monkeypatch.setattr(subprocess, "check_output", unavailable)
    opportunities, digest = official_opportunities()
    assert digest == "9c03399148ca2bd409ed4f84b0c2d423d68f872f1b7db25506effa45534caca1"
    assert len(opportunities) == 4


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


def global_opportunity(name, detected, available, support=3, triggers=2):
    return {
        "opportunity_id": f"global:{name}",
        "detected_at_utc": detected,
        "available_at_utc": available,
        "n_stations_alarm": support,
        "n_station_triggers": triggers,
    }


def test_k2_global_opportunity_waits_for_availability_and_keeps_provenance():
    detected = datetime(2016, 1, 2, 15, tzinfo=UTC)
    available = datetime(2016, 1, 2, 16, tzinfo=UTC)
    policy = K2OpportunityPolicy(
        [global_opportunity("w0144", detected.isoformat(), available.isoformat())]
    )
    early = context(detected, 0)
    policy.observe(early)
    assert policy.should_update(early).reason == "no_global_opportunity"
    at = context(available, 1)
    policy.observe(at)
    assert policy.should_update(at).reason == "global_opportunity"
    policy.on_update_result(feedback(available))
    assert policy.event_audit[0]["detected_at"] == detected
    assert policy.event_audit[0]["available_at"] == available
    assert policy.event_audit[0]["observed_at"] == available
    assert policy.event_audit[0]["opportunity_id"] == "global:w0144"


def test_k2_consumer_cooldown_is_24_hours_and_q4_can_have_no_opportunities():
    first = datetime(2016, 1, 2, 16, tzinfo=UTC)
    second = first + timedelta(hours=12)
    policy = K2OpportunityPolicy(
        [
            global_opportunity(
                "w0144", (first - timedelta(hours=1)).isoformat(), first.isoformat()
            ),
            global_opportunity(
                "w0149", (second - timedelta(hours=1)).isoformat(), second.isoformat()
            ),
        ]
    )
    at = context(first, 0)
    policy.observe(at)
    assert policy.should_update(at).should_retrain
    policy.on_update_result(feedback(first))
    at = context(second, 1)
    policy.observe(at)
    assert policy.should_update(at).reason == "cooldown_active"
    assert policy.event_audit[-1]["status"] == "cooldown_active"
    empty = K2OpportunityPolicy([])
    empty.observe(context(second, 0))
    assert empty.should_update(context(second, 0)).reason == "no_global_opportunity"


def test_k2_weekly_overlap_is_one_attempt_and_reset_replays_schedule():
    available = datetime(2016, 1, 2, 16, tzinfo=UTC)
    opportunity = global_opportunity(
        "w0144", (available - timedelta(hours=1)).isoformat(), available.isoformat()
    )
    policy = K2OpportunityHybridPolicy([opportunity], start_at=available - timedelta(days=7))
    at = context(available, 0)
    policy.observe(at)
    assert policy.should_update(at).reason == "periodic_and_global_opportunity"
    policy.on_update_result(feedback(available))
    assert policy.state.retrain_attempts == policy.periodic.state.retrain_attempts == 1
    assert policy.event_audit[0]["status"] == "attempted"
    policy.reset()
    at = context(available, 0)
    policy.observe(at)
    assert policy.should_update(at).reason == "periodic_and_global_opportunity"


@pytest.mark.parametrize(
    "changes,match",
    [
        ({"available_at_utc": "2016-01-02T16:00:00"}, "timezone-aware"),
        ({"n_stations_alarm": 2}, "3-of-12 quorum"),
    ],
)
def test_k2_opportunity_validation_rejects_naive_time_and_subquorum(changes, match):
    detected = datetime(2016, 1, 2, 15, tzinfo=UTC)
    available = datetime(2016, 1, 2, 16, tzinfo=UTC)
    event = global_opportunity("w0144", detected.isoformat(), available.isoformat())
    event.update(changes)
    with pytest.raises(ValueError, match=match):
        K2OpportunityPolicy([event])


def test_simultaneous_distinct_legacy_events_keep_ids_and_make_one_attempt(genuine):
    # Unit control only; this does not approve station aggregation for K2.
    first = deepcopy(genuine[0])
    second = deepcopy(first)
    second["event_id"] += ":simultaneous-control"
    policy = ExternalDriftPolicy([first, second, deepcopy(first)])
    time = policy.event_times[0]
    at = context(time)
    policy.observe(at)
    assert policy.should_update(at).should_retrain
    policy.on_update_result(feedback(time))
    assert policy.state.retrain_attempts == 1
    assert {event["event_id"] for event in policy.event_audit} == {
        first["event_id"],
        second["event_id"],
    }
    assert all(event["status"] == "attempted" for event in policy.event_audit)
    again = context(time, 1)
    policy.observe(again)
    assert not policy.should_update(again).should_retrain


def test_legacy_naive_time_is_rejected_at_timestamp_boundary(genuine):
    events = deepcopy(genuine)
    for block, field in [("detected_at", "time"), ("window", "end_time")]:
        events[0][block][field] = (
            datetime.fromisoformat(events[0][block][field]).replace(tzinfo=None).isoformat()
        )
    with pytest.raises(ValueError, match="timezone-aware"):
        ExternalDriftPolicy(events)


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
    metadata = json.loads(
        (ROOT / "models/reports/update_policies/sprint3-final/run_metadata.json").read_text()
    )
    latest = {node.name: node for node in current.body if isinstance(node, ast.ClassDef)}
    for name, expected in metadata["original_policy_class_AST_sha256"].items():
        node = ast.dump(latest[name], include_attributes=False).encode()
        assert hashlib.sha256(node).hexdigest() == expected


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
