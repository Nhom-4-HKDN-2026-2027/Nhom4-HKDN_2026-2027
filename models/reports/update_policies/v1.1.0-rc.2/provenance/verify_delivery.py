"""Independently reconcile RC2 artifacts; read-only, no model execution."""

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


def close(left, right):
    assert math.isclose(float(left), float(right), rel_tol=1e-10, abs_tol=1e-9), (left, right)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    package, root = args.package.resolve(), args.project_root.resolve()
    sources = json.loads((package / "provenance/source_hashes.json").read_text())
    for path, digest in sources.items():
        assert hashlib.sha256((root / path).read_bytes()).hexdigest() == digest, path
    reference = pd.read_csv(
        root / "models/reports/update_policies/beijing/development_predictions.csv"
    )
    ids = set(reference.prediction_id)
    assert len(ids) == 7556
    contract = json.loads((package / "provenance/monitoring_contract.json").read_text())
    modules = {}
    for path in ("retraining/policy_history_validation.py", "retraining/ai_monitoring.py"):
        source = subprocess.check_output(
            ["git", "-C", str(root), "show", f"{contract['revision']}:{path}"]
        )
        assert hashlib.sha256(source).hexdigest() == contract["files"][path]
        modules[path] = {}
        exec(compile(source, path, "exec"), modules[path])
    results, all_attempt_ids, all_drift_ids = [], [], []
    for window in (90, 365):
        folder = package / f"beijing/{window}d"
        pred = pd.read_csv(folder / "development_predictions.csv", float_precision="round_trip")
        runs = pd.read_csv(folder / "development_runs.csv", float_precision="round_trip").set_index(
            "run_id"
        )
        meta = json.loads((folder / "run_metadata.json").read_text())
        attempts = pd.read_csv(folder / "retraining_events.csv", float_precision="round_trip")
        drift = pd.read_csv(folder / "development_drift_points.csv", float_precision="round_trip")
        history_path = package / f"monitoring/policy_history_{window}d.csv"
        validate = modules["retraining/policy_history_validation.py"]["validate_history"]
        assert validate(history_path) == 12 * 720
        history = pd.read_csv(history_path, float_precision="round_trip")
        extended = pd.read_csv(
            package / f"monitoring/extended_history_{window}d.csv", float_precision="round_trip"
        )
        assert len(meta) == len(runs) == 12
        assert len(pred) == len(ids) * 12
        assert not pred.duplicated(["run_id", "prediction_id"]).any()
        assert not attempts.attempt_id.duplicated().any()
        all_attempt_ids.extend(attempts.attempt_id)
        all_drift_ids.extend(drift.drift_event_id)
        combinations = {(m["policy"], m["label_delay_hours"]) for m in meta}
        assert combinations == {
            (p, d)
            for p in ("No update", "Weekly", "Drift-triggered", "Periodic + drift")
            for d in (0, 24, 72)
        }
        for delay in (0, 24, 72):
            assert (
                len({m["initial_fingerprint"] for m in meta if m["label_delay_hours"] == delay})
                == 1
            )
        for m in meta:
            run_id, delay, policy = m["run_id"], m["label_delay_hours"], m["policy"]
            p = pred.loc[pred.run_id.eq(run_id)].copy()
            assert len(p) == len(ids) and set(p.prediction_id) == ids
            forecast = pd.to_datetime(p.forecast_time, utc=True)
            arrival = pd.to_datetime(p.label_available_time, utc=True)
            assert (arrival - forecast).eq(pd.Timedelta(hours=delay + 1)).all()
            target = pd.to_datetime([json.loads(i)[1] for i in p.prediction_id], utc=True)
            assert (target - forecast).eq(pd.Timedelta(hours=1)).all()
            assert forecast.ge(pd.Timestamp("2015-11-01T00:00:00Z")).all()
            assert forecast.le(pd.Timestamp("2015-11-27T23:00:00Z")).all()
            assert arrival.le(pd.Timestamp("2015-11-30T23:00:00Z")).all()
            err = p.y_pred.to_numpy() - p.y_true.to_numpy()
            baseline = p.y_pred_persistence.to_numpy() - p.y_true.to_numpy()
            mae, rmse = float(np.abs(err).mean()), float(np.sqrt(np.square(err).mean()))
            close(mae, m["mae"])
            close(rmse, m["rmse"])
            close(np.abs(baseline).mean(), m["persistence_mae"])
            close(np.sqrt(np.square(baseline).mean()), m["persistence_rmse"])
            e = attempts.loc[attempts.run_id.eq(run_id)]
            alarms = drift.loc[drift.run_id.eq(run_id)]
            assert not e.simulation_timestamp.duplicated().any()
            assert not alarms.timestamp.duplicated().any()
            assert len(e) == m["attempts"] == runs.loc[run_id, "retrain_count"]
            assert len(alarms) == m["drift_events"]
            assert e.outcome.isin(["accepted", "rejected", "failed"]).all()
            for outcome in ("accepted", "rejected", "failed"):
                assert int(e.outcome.eq(outcome).sum()) == m[outcome]
            assert m["attempts"] == m["accepted"] + m["rejected"] + m["failed"]
            close(e.update_attempt_cpu_seconds.sum(), m["update_attempt_cpu_seconds"])
            close(m["update_attempt_cpu_seconds"], runs.loc[run_id, "retrain_cpu_seconds"])
            close(m["initial_training_cpu"], runs.loc[run_id, "initial_train_cpu_seconds"])
            assert (
                m["initial_training_cpu"] + m["update_attempt_cpu_seconds"]
                <= m["replay_cpu"] + 1e-8
            )
            for event in e.itertuples():
                now = pd.Timestamp(event.simulation_timestamp)
                assert now.tzinfo is not None and now == now.floor("h")
                assert pd.Timestamp(event.training_start) > now - pd.Timedelta(days=window + 7)
                assert (
                    pd.Timestamp(event.training_start)
                    <= pd.Timestamp(event.training_end)
                    <= now - pd.Timedelta(days=7)
                )
                assert (
                    now - pd.Timedelta(days=7)
                    < pd.Timestamp(event.validation_start)
                    <= pd.Timestamp(event.validation_end)
                    <= now
                )
                assert event.training_samples >= 720 and event.validation_samples >= 24
                assert (
                    pd.Timestamp(m["execution_started_at"])
                    <= pd.Timestamp(event.execution_started_at)
                    <= pd.Timestamp(event.execution_finished_at)
                    <= pd.Timestamp(m["execution_finished_at"])
                )
                assert event.fit_cpu_seconds >= 0 and event.candidate_evaluation_cpu_seconds >= 0
                assert (
                    event.fit_cpu_seconds + event.candidate_evaluation_cpu_seconds
                    <= event.update_attempt_cpu_seconds + 1e-9
                )
                assert event.accepted == (event.outcome == "accepted")
                assert event.champion_version_before == event.model_version_before
                assert event.champion_version_after == (
                    event.candidate_version if event.accepted else event.champion_version_before
                )
            close(e.fit_cpu_seconds.sum(), m["fit_cpu_seconds"])
            close(e.candidate_evaluation_cpu_seconds.sum(), m["candidate_evaluation_cpu_seconds"])
            h = history.loc[history.policy.eq(policy) & history.delay_hours.eq(delay)].copy()
            h["time"] = pd.to_datetime(h.sim_time, utc=True)
            assert len(h) == 720
            assert (
                h.time.tolist()
                == pd.date_range("2015-11-01T00:00:00Z", periods=720, freq="h").tolist()
            )
            p["time"] = arrival
            p["absolute"] = np.abs(err)
            p["square"] = np.square(err)
            aggregates = (
                p.groupby("time")[["absolute", "square"]]
                .sum()
                .reindex(h.time, fill_value=0)
                .cumsum()
            )
            counts = p.groupby("time").size().reindex(h.time, fill_value=0).cumsum()
            np.testing.assert_array_equal(h.matched, counts)
            mask = counts.gt(0).to_numpy()
            assert h.loc[~mask, ["mae", "rmse"]].isna().all().all()
            np.testing.assert_allclose(
                h.loc[mask, "mae"], (aggregates.absolute / counts).loc[mask], rtol=1e-11, atol=1e-10
            )
            np.testing.assert_allclose(
                h.loc[mask, "rmse"],
                np.sqrt(aggregates.square / counts).loc[mask],
                rtol=1e-11,
                atol=1e-10,
            )
            ex = extended.loc[extended.run_id.eq(run_id)]
            for row in h.itertuples():
                due = e.loc[pd.to_datetime(e.simulation_timestamp, utc=True).le(row.time)]
                assert row.training_attempts == len(due)
                assert row.accepted_updates == int(due.outcome.eq("accepted").sum())
                close(row.retrain_cpu_seconds, due.fit_cpu_seconds.sum())
            last = h.iloc[-1]
            close(last.mae, mae)
            close(last.rmse, rmse)
            close(ex.iloc[-1].update_attempt_cpu_seconds, m["update_attempt_cpu_seconds"])
            assert int(ex.iloc[-1].drift_events) == len(alarms)
            snapshot = modules["retraining/ai_monitoring.py"]["summarize_ai_replay"](
                SimpleNamespace(
                    predictions=tuple(p.itertuples()),
                    retrain_events=tuple(
                        SimpleNamespace(
                            attempt_id=v.attempt_id,
                            training_succeeded=bool(v.training_succeeded),
                            accepted=bool(v.accepted),
                            cpu_seconds=v.update_attempt_cpu_seconds,
                        )
                        for v in e.itertuples()
                    ),
                    drift_events=tuple(alarms.itertuples()),
                    retraining_cpu_seconds=m["update_attempt_cpu_seconds"],
                    initial_training_cpu_seconds=m["initial_training_cpu"],
                    dataset="beijing",
                    policy=policy,
                )
            )
            assert snapshot["training_attempts"] == m["attempts"]
            assert snapshot["accepted_experimental_updates"] == m["accepted"]
            results.append(
                {
                    "window_days": window,
                    "policy": policy,
                    "delay_hours": delay,
                    "run_id": run_id,
                    "predictions": len(p),
                    "mae": mae,
                    "rmse": rmse,
                    "attempts": len(e),
                    "accepted": m["accepted"],
                    "rejected": m["rejected"],
                    "failed": m["failed"],
                    "drift_events": len(alarms),
                    "fit_cpu_seconds": m["fit_cpu_seconds"],
                    "candidate_evaluation_cpu_seconds": m["candidate_evaluation_cpu_seconds"],
                    "update_attempt_cpu_seconds": m["update_attempt_cpu_seconds"],
                    "validation": "PASS",
                }
            )
    assert len(all_attempt_ids) == len(set(all_attempt_ids))
    assert len(all_drift_ids) == len(set(all_drift_ids))
    args.output.write_text(
        json.dumps(
            {
                "status": "PASS",
                "common_prediction_ids": len(ids),
                "prediction_rows": sum(r["predictions"] for r in results),
                "attempts": len(all_attempt_ids),
                "drift_events": len(all_drift_ids),
                "importer_revision": contract["revision"],
                "checks": "strict importer, snapshot summary, independent predictions/label timing/cumulative error/outcome/CPU reconciliation",
                "runs": results,
            },
            indent=2,
        )
        + "\n"
    )
    print(
        "PASS",
        len(results),
        "runs",
        len(all_attempt_ids),
        "attempts",
        len(all_drift_ids),
        "drift events",
    )


if __name__ == "__main__":
    main()
