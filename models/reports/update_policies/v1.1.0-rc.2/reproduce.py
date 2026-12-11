"""Reproduce the bounded November Beijing handoff using official MinIO inputs.

Run in the source project's existing Python 3.11 environment, with MinIO access
already configured. --output must be a new directory. No model publication.
"""

import argparse
import hashlib
import json
import math
import subprocess
import sys
import uuid
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

FIRST = pd.Timestamp("2015-11-01T00:00:00Z")
END = pd.Timestamp("2015-12-01T00:00:00Z")
CUTOFF = pd.Timestamp("2015-11-27T23:00:00Z")
MANIFEST_SHA = "2d96ff038f45418781cf1758797881fb590953e4a24caa86ec750f254871f547"
POLICIES = ("No update", "Weekly", "Drift-triggered", "Periodic + drift")
HISTORY_COLUMNS = (
    "sim_time",
    "policy",
    "delay_hours",
    "matched",
    "mae",
    "rmse",
    "retrain_cpu_seconds",
    "training_attempts",
    "accepted_updates",
)
EVENT_COLUMNS = (
    "experiment_id",
    "execution_id",
    "run_id",
    "attempt_id",
    "dataset",
    "policy",
    "training_window_days",
    "label_delay_hours",
    "simulation_timestamp",
    "execution_started_at",
    "execution_finished_at",
    "trigger_reason",
    "detector",
    "model_version_before",
    "training_start",
    "training_end",
    "training_samples",
    "validation_start",
    "validation_end",
    "validation_samples",
    "training_succeeded",
    "accepted",
    "outcome",
    "outcome_reason",
    "candidate_version",
    "champion_version_before",
    "champion_version_after",
    "fit_cpu_seconds",
    "candidate_evaluation_cpu_seconds",
    "update_attempt_cpu_seconds",
    "cpu_scope",
    "training_ids_sha256",
    "validation_ids_sha256",
    "validation_metrics",
)
DRIFT_COLUMNS = (
    "experiment_id",
    "execution_id",
    "run_id",
    "drift_event_id",
    "dataset",
    "policy",
    "training_window_days",
    "label_delay_hours",
    "timestamp",
    "event_index",
    "sample_ids",
    "detector",
    "model_version",
    "error",
    "cooldown_active",
    "trigger_retraining",
    "reason",
)


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + "\n")


def csv(path, rows, columns=None):
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False, lineterminator="\n")


def cumulative(predictions, events, drifts, metadata):
    history, extended = [], []
    for meta in metadata:
        run_id = meta["run_id"]
        pred = predictions.loc[predictions.run_id.eq(run_id)].copy()
        pred["arrival"] = pd.to_datetime(pred.label_available_time, utc=True)
        error = pred.y_pred - pred.y_true
        pred["absolute"] = error.abs()
        pred["squared"] = error**2
        pred = pred.sort_values("arrival")
        attempts = [e for e in events if e["run_id"] == run_id]
        alarms = [e for e in drifts if e["run_id"] == run_id]
        for now in pd.date_range(FIRST, END, freq="h", inclusive="left"):
            released = pred.loc[pred.arrival.le(now)]
            occurred = [e for e in attempts if pd.Timestamp(e["simulation_timestamp"]) <= now]
            drift_count = sum(pd.Timestamp(e["timestamp"]) <= now for e in alarms)
            matched = len(released)
            fit = [e["fit_cpu_seconds"] for e in occurred]
            evaluation = [e["candidate_evaluation_cpu_seconds"] for e in occurred]
            row = {
                "sim_time": now.isoformat(),
                "policy": meta["policy"],
                "delay_hours": meta["label_delay_hours"],
                "matched": matched,
                "mae": math.fsum(released.absolute) / matched if matched else None,
                "rmse": math.sqrt(math.fsum(released.squared) / matched) if matched else None,
                "retrain_cpu_seconds": math.fsum(fit) if all(x is not None for x in fit) else None,
                "training_attempts": len(occurred),
                "accepted_updates": sum(e["outcome"] == "accepted" for e in occurred),
            }
            history.append(row)
            extended.append(
                {
                    **row,
                    "experiment_id": meta["handoff_experiment_id"],
                    "execution_id": meta["execution_id"],
                    "run_id": run_id,
                    "training_window_days": meta["window_days"],
                    "rejected_updates": sum(e["outcome"] == "rejected" for e in occurred),
                    "failed_updates": sum(e["outcome"] == "failed" for e in occurred),
                    "candidate_evaluation_cpu_seconds": (
                        math.fsum(evaluation) if all(x is not None for x in evaluation) else None
                    ),
                    "update_attempt_cpu_seconds": math.fsum(
                        e["update_attempt_cpu_seconds"] for e in occurred
                    ),
                    "drift_events": drift_count,
                }
            )
        assert matched == len(pred)
        assert len(occurred) == meta["attempts"]
        assert drift_count == meta["drift_events"]
        assert math.isclose(history[-1]["mae"], meta["mae"], abs_tol=1e-10)
        assert math.isclose(history[-1]["rmse"], meta["rmse"], abs_tol=1e-10)
    return history, extended


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = args.project_root.resolve()
    sys.path.insert(0, str(root))
    from ingest.minio_storage import create_client
    from models.update_policies.acceptance import BEIJING_FEATURES
    from models.update_policies.beijing import (
        BeijingTrainer,
        load_beijing,
        prepare_features,
        to_beijing_stream,
    )
    from models.update_policies.evaluation import build_beijing_evaluator_tables
    from models.update_policies.policies import (
        DriftTriggeredPolicy,
        HybridPolicy,
        NoUpdatePolicy,
        PeriodicPolicy,
    )
    from models.update_policies.replay import ReplayConfig, run_replay

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "monitoring").mkdir()
    (output / "execution_receipts").mkdir()
    rc1 = root / "models/reports/update_policies/v1.1.0-rc.1"
    for line in (rc1 / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        assert sha((rc1 / name).read_bytes()) == digest, name
    reference = pd.read_csv(
        root / "models/reports/update_policies/beijing/development_predictions.csv"
    )
    reference = reference.drop_duplicates("prediction_id")
    reference_ids = set(reference.prediction_id)
    manifest = (
        create_client().get_object(Bucket="raw", Key="beijing_pm25/manifest.json")["Body"].read()
    )
    assert sha(manifest) == MANIFEST_SHA
    data = prepare_features(load_beijing())
    source_paths = ["models/train.py", "scripts/verify_champion.py", "evaluate.py"] + [
        str(p.relative_to(root)) for p in sorted((root / "models/update_policies").glob("*.py"))
    ]
    sources = {p: sha((root / p).read_bytes()) for p in source_paths}
    revision = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    environment = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (output / "execution_receipts/environment.txt").write_text(environment)
    write_json(output / "execution_receipts/source_hashes.json", sources)
    write_json(output / "execution_receipts/dataset_manifest.json", json.loads(manifest))
    historic = json.loads((rc1 / "beijing/training_window_comparison.json").read_text())
    assert isinstance(historic, list) and len(historic) == 24
    all_reconciliation = []
    # Priority A first, followed by remaining groups. No configuration is executed twice.
    groups = [(90, 0), (90, 24), (90, 72), (365, 0), (365, 24), (365, 72)]
    by_window = {
        w: {"predictions": [], "runs": [], "metadata": [], "events": [], "drifts": []}
        for w in (90, 365)
    }
    for window, delay in groups:
        subset = data.loc[
            (data.event_time >= FIRST - pd.Timedelta(days=374 if delay == 0 else 380))
            & (data.event_time < END)
        ]
        samples = to_beijing_stream(subset, label_delay_hours=delay)
        history = tuple(
            s for s in samples if s.forecast_at < FIRST and s.label_available_at <= FIRST
        )
        pending = tuple(
            s for s in samples if s.forecast_at < FIRST and s.label_available_at > FIRST
        )
        stream = tuple(s for s in samples if FIRST <= s.forecast_at < END)
        assert min(s.label_available_at for s in history) <= FIRST - pd.Timedelta(days=372)
        config = ReplayConfig(training_window_days=window, beijing_label_delay_hours=delay)
        old_metadata = json.loads((rc1 / f"beijing/{window}d/run_metadata.json").read_text())
        old_predictions = pd.read_csv(
            rc1 / f"beijing/{window}d/development_predictions.csv", float_precision="round_trip"
        )
        old_runs = pd.read_csv(
            rc1 / f"beijing/{window}d/development_runs.csv", float_precision="round_trip"
        )
        initial_fingerprints = set()
        for policy in POLICIES:
            previous = next(
                r
                for r in historic
                if r["window_days"] == window
                and r["label_delay_hours"] == delay
                and r["policy"] == ("Hybrid" if policy == "Periodic + drift" else policy)
            )
            reuse = policy == "No update" and (window, delay) != (90, 0)
            receipt = by_window[window]
            experiment_id = f"nov2015_ai_rc2_{window}d"
            if reuse:
                original = next(
                    r
                    for r in old_metadata
                    if r["policy"] == policy and r["label_delay_hours"] == delay
                )
                assert (
                    original["attempts"]
                    == original["accepted"]
                    == original["rejected"]
                    == original["failed"]
                    == original["drift_events"]
                    == 0
                )
                assert original["initial_fingerprint"] == original["final_fingerprint"]
                assert original["retraining_cpu"] == 0
                run_id = original["run_id"]
                pred = old_predictions.loc[old_predictions.run_id.eq(run_id)].copy()
                for column in ("forecast_time", "label_available_time"):
                    pred[column] = pd.to_datetime(pred[column], utc=True, errors="raise")
                run = old_runs.loc[old_runs.run_id.eq(run_id)].copy()
                meta = {
                    **original,
                    "execution_id": original["run_id"],
                    "execution_identity_kind": original.get(
                        "run_id_note", "recorded P012 execution ID"
                    ),
                    "handoff_experiment_id": experiment_id,
                    "evidence": "reused RC1 no-update",
                    "original_metadata": original,
                    "initial_fit_cpu_seconds": None,
                    "fit_cpu_seconds": 0.0,
                    "candidate_evaluation_cpu_seconds": 0.0,
                    "update_attempt_cpu_seconds": 0.0,
                }
                events, drifts = [], []
            else:
                factories = {
                    "No update": lambda: NoUpdatePolicy(),
                    "Weekly": lambda: PeriodicPolicy(
                        FIRST.to_pydatetime(), interval_days=7, min_training_samples=720
                    ),
                    "Drift-triggered": lambda: DriftTriggeredPolicy(
                        detector_name="ADWIN", cooldown_hours=24, min_training_samples=720
                    ),
                    "Periodic + drift": lambda: HybridPolicy(
                        FIRST.to_pydatetime(),
                        interval_days=7,
                        detector_name="ADWIN",
                        cooldown_hours=24,
                        min_training_samples=720,
                    ),
                }
                execution_id = uuid.uuid4().hex
                run_id = f"p016-w{window}-d{delay}-{execution_id}"
                print("START", window, delay, policy, run_id, flush=True)
                started = datetime.now(UTC)
                result = run_replay(
                    BeijingTrainer(),
                    factories[policy](),
                    history,
                    stream,
                    config,
                    pending_history=pending,
                    replay_end_exclusive=END.to_pydatetime(),
                )
                finished = datetime.now(UTC)
                common = tuple(
                    p
                    for p in result.predictions
                    if p.sample_id in reference_ids
                    and p.forecast_at <= CUTOFF
                    and p.label_available_at < END
                )
                assert (
                    len(common) == len(reference_ids)
                    and {p.sample_id for p in common} == reference_ids
                )
                identity = {
                    "experiment_id": experiment_id,
                    "execution_id": execution_id,
                    "run_id": run_id,
                    "dataset": "beijing",
                    "policy": policy,
                    "training_window_days": window,
                    "label_delay_hours": delay,
                }
                events = []
                lookup = {s.sample_id: s for s in (*history, *pending, *stream)}
                for event in result.retrain_events:
                    training = tuple(lookup[i] for i in event.training_ids)
                    validation = tuple(lookup[i] for i in event.validation_ids)
                    assert not set(event.training_ids) & set(event.validation_ids)
                    assert all(
                        s.label_available_at <= event.timestamp for s in (*training, *validation)
                    )
                    assert event.fit_cpu_seconds is not None or event.outcome == "failed"
                    assert event.cpu_seconds >= (event.fit_cpu_seconds or 0) + (
                        event.candidate_evaluation_cpu_seconds or 0
                    )
                    events.append(
                        {
                            **identity,
                            "attempt_id": f"{run_id}-a{event.attempt_id}",
                            "simulation_timestamp": event.timestamp.isoformat(),
                            "execution_started_at": event.execution_started_at.isoformat(),
                            "execution_finished_at": event.execution_finished_at.isoformat(),
                            "trigger_reason": event.trigger_reason,
                            "detector": event.detector,
                            "model_version_before": event.champion_before,
                            "training_start": event.training_start.isoformat(),
                            "training_end": event.training_end.isoformat(),
                            "training_samples": len(training),
                            "validation_start": event.validation_start.isoformat(),
                            "validation_end": event.validation_end.isoformat(),
                            "validation_samples": len(validation),
                            "training_succeeded": event.training_succeeded,
                            "accepted": event.accepted,
                            "outcome": event.outcome,
                            "outcome_reason": event.reason,
                            "candidate_version": event.candidate_version,
                            "champion_version_before": event.champion_before,
                            "champion_version_after": event.champion_after,
                            "fit_cpu_seconds": event.fit_cpu_seconds,
                            "candidate_evaluation_cpu_seconds": event.candidate_evaluation_cpu_seconds,
                            "update_attempt_cpu_seconds": event.cpu_seconds,
                            "cpu_scope": "process_cpu_fit_nested_in_attempt;replay_validation_and_gates",
                            "training_ids_sha256": sha(canonical(event.training_ids).encode()),
                            "validation_ids_sha256": sha(canonical(event.validation_ids).encode()),
                            "validation_metrics": canonical(dict(event.validation_metrics)),
                        }
                    )
                drifts = [
                    {
                        **identity,
                        "drift_event_id": f"{run_id}-d{i}",
                        **asdict(event),
                        "timestamp": event.timestamp.isoformat(),
                        "sample_ids": canonical(event.sample_ids),
                    }
                    for i, event in enumerate(result.drift_events, 1)
                ]
                # Preserve failed evidence before the strict evaluator adapter can reject it.
                write_json(
                    output / f"execution_receipts/{run_id}-events.json",
                    {"events": events, "drifts": drifts},
                )
                pred, run = build_beijing_evaluator_tables(
                    [(run_id, delay, 42, replace(result, predictions=common))],
                    allow_incomplete_matrix=True,
                )

                def metrics(column):
                    return (
                        math.fsum(e[column] for e in events)
                        if all(e[column] is not None for e in events)
                        else None
                    )

                cfg = {
                    "replay": asdict(config),
                    "policy": policy,
                    "seed": 42,
                    "adwin_delta": 0.002,
                    "weekly_interval_days": 7,
                    "cooldown_hours": 24,
                    "start": FIRST.isoformat(),
                    "end_exclusive": END.isoformat(),
                    "forecast_cutoff": CUTOFF.isoformat(),
                    "feature_order": BEIJING_FEATURES,
                    "history_days": 374 if delay == 0 else 380,
                    "trainer_params": {
                        "n_estimators": 300,
                        "learning_rate": 0.05,
                        "num_leaves": 31,
                        "random_state": 42,
                        "n_jobs": 2,
                        "verbosity": -1,
                    },
                    "gate1": "both errors strictly below persistence",
                    "gate2": {"mae_gain_pct": 2, "rmse_max_increase_pct": 1},
                }
                meta = {
                    **identity,
                    "window_days": window,
                    "handoff_experiment_id": experiment_id,
                    "evidence": "new P016 execution",
                    "source_revision": revision,
                    "source_hashes": sources,
                    "runner_sha256": sha(Path(__file__).read_bytes()),
                    "environment_sha256": sha(environment.encode()),
                    "configuration": cfg,
                    "configuration_sha256": sha(canonical(cfg).encode()),
                    "historical_configuration_sha256": previous["configuration_sha256"],
                    "dataset_manifest_sha256": sha(manifest),
                    "execution_started_at": started.isoformat(),
                    "execution_finished_at": finished.isoformat(),
                    "initial_fingerprint": result.initial_fingerprint,
                    "final_fingerprint": result.final_fingerprint,
                    "attempts": result.retrain_count,
                    "accepted": result.accepted_updates,
                    "rejected": result.rejected_updates,
                    "failed": result.failed_updates,
                    "drift_events": len(drifts),
                    "initial_training_cpu": result.initial_training_cpu_seconds,
                    "initial_fit_cpu_seconds": result.initial_fit_cpu_seconds,
                    "retraining_cpu": result.retraining_cpu_seconds,
                    "replay_cpu": result.total_cpu_seconds,
                    "fit_cpu_seconds": metrics("fit_cpu_seconds"),
                    "candidate_evaluation_cpu_seconds": metrics("candidate_evaluation_cpu_seconds"),
                    "update_attempt_cpu_seconds": result.retraining_cpu_seconds,
                    "released_predictions": len(result.predictions),
                }
                assert math.isclose(
                    math.fsum(e["update_attempt_cpu_seconds"] for e in events),
                    result.retraining_cpu_seconds,
                    abs_tol=1e-10,
                )
                print("DONE", window, delay, policy, "attempts", result.retrain_count, flush=True)
            assert set(pred.prediction_id) == reference_ids and len(pred) == len(reference_ids)
            aligned = pred.set_index("prediction_id").loc[reference.prediction_id]
            for col in ["y_true", "y_pred_persistence"]:
                assert aligned[col].to_numpy().tolist() == reference[col].to_numpy().tolist()
            err = pred.y_pred - pred.y_true
            base = pred.y_pred_persistence - pred.y_true
            meta.update(
                samples=len(pred),
                mae=math.fsum(err.abs()) / len(pred),
                rmse=math.sqrt(math.fsum(err**2) / len(pred)),
                persistence_mae=math.fsum(base.abs()) / len(pred),
                persistence_rmse=math.sqrt(math.fsum(base**2) / len(pred)),
                evaluation_population_sha256=sha("\n".join(pred.prediction_id).encode()),
            )
            assert meta["attempts"] == meta["accepted"] + meta["rejected"] + meta["failed"]
            initial_fingerprints.add(meta["initial_fingerprint"])
            old_match = old_predictions.loc[
                old_predictions.policy.eq(policy) & old_predictions.label_delay_hours.eq(delay)
            ]
            max_diff = None
            if len(old_match):
                max_diff = float(
                    (
                        pred.set_index("prediction_id").y_pred
                        - old_match.set_index("prediction_id").y_pred
                    )
                    .abs()
                    .max()
                )
            all_reconciliation.append(
                {
                    "run_id": meta["run_id"],
                    "window_days": window,
                    "policy": policy,
                    "label_delay_hours": delay,
                    "evidence": meta["evidence"],
                    "mae_delta": meta["mae"] - previous["mae"],
                    "rmse_delta": meta["rmse"] - previous["rmse"],
                    "attempts_delta": meta["attempts"] - previous["attempts"],
                    "accepted_delta": meta["accepted"] - previous["accepted"],
                    "drift_delta": meta["drift_events"] - previous["drift_events"],
                    "max_prediction_delta_from_rc1": max_diff,
                    "historical_replay_cpu": previous["replay_cpu"],
                    "execution_replay_cpu": meta["replay_cpu"],
                }
            )
            receipt["predictions"].append(pred)
            receipt["runs"].append(run)
            receipt["metadata"].append(meta)
            receipt["events"].extend(events)
            receipt["drifts"].extend(drifts)
            write_json(output / f"execution_receipts/{meta['run_id']}-metadata.json", meta)
            pred.to_csv(
                output / f"execution_receipts/{meta['run_id']}-predictions.csv", index=False
            )
        assert len(initial_fingerprints) == 1, "Comparable policies have different initial models"
    for window, receipt in by_window.items():
        folder = output / f"beijing/{window}d"
        folder.mkdir(parents=True)
        pred = pd.concat(receipt["predictions"], ignore_index=True)
        runs = pd.concat(receipt["runs"], ignore_index=True)
        assert (
            len(runs) == 12 and not runs.duplicated(["policy", "label_delay_hours", "seed"]).any()
        )
        assert len(pred) == 12 * len(reference_ids)
        assert not pred.duplicated(["run_id", "prediction_id"]).any()
        pred.to_csv(
            folder / "development_predictions.csv", index=False, date_format="%Y-%m-%dT%H:%M:%SZ"
        )
        runs.to_csv(folder / "development_runs.csv", index=False)
        write_json(folder / "run_metadata.json", receipt["metadata"])
        csv(folder / "retraining_events.csv", receipt["events"], EVENT_COLUMNS)
        csv(folder / "development_drift_points.csv", receipt["drifts"], DRIFT_COLUMNS)
        diagnostics = [
            {k: v for k, v in e.items() if k not in {"cpu_scope", "validation_metrics"}}
            | json.loads(e["validation_metrics"])
            for e in receipt["events"]
        ]
        csv(folder / "development_training_diagnostics.csv", diagnostics)
        csv(
            folder / "development_metrics.csv",
            [
                {
                    k: v
                    for k, v in m.items()
                    if k not in {"configuration", "source_hashes", "original_metadata"}
                }
                for m in receipt["metadata"]
            ],
        )
        history, extended = cumulative(
            pred, receipt["events"], receipt["drifts"], receipt["metadata"]
        )
        csv(output / f"monitoring/policy_history_{window}d.csv", history, HISTORY_COLUMNS)
        csv(output / f"monitoring/extended_history_{window}d.csv", extended)
    csv(output / "historical_reconciliation.csv", all_reconciliation)
    print("COMPLETE", len(reference_ids), "common IDs; 19 new and 5 retained runs", flush=True)


if __name__ == "__main__":
    main()
