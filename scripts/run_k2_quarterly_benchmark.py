"""Run one quarter of the owner-approved K2 All12 offline benchmark."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import pandas as pd

from ingest.sources import load_observations
from models.update_policies.beijing import (
    SOURCE_CONFIG,
    BeijingTrainer,
    prepare_features,
    to_beijing_stream,
)
from models.update_policies.policies import K2OpportunityHybridPolicy, K2OpportunityPolicy
from models.update_policies.replay import ReplayConfig, run_replay

SOURCE_COMMIT = "ae0d61eb8eab003c6b415e89503492a2d201142d"
SOURCE_PATH = (
    "notebooks/label_free_detection_prototype/ket_qua/global_retraining_opportunities.json"
)
DELAYED_POLICIES = ("Drift-triggered", "Periodic + drift")
DELAYS = (0, 24, 72)
QUARTERS = {
    "Q1": ("2016-01-01T00:00:00Z", "2016-04-01T00:00:00Z"),
    "Q2": ("2016-04-01T00:00:00Z", "2016-07-01T00:00:00Z"),
    "Q3": ("2016-07-01T00:00:00Z", "2016-10-01T00:00:00Z"),
    "Q4": ("2016-10-01T00:00:00Z", "2017-01-01T00:00:00Z"),
}


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def official_opportunities():
    try:
        payload = subprocess.check_output(["git", "show", f"{SOURCE_COMMIT}:{SOURCE_PATH}"])
    except subprocess.CalledProcessError:
        metadata = Path(__file__).resolve().parents[1] / (
            "models/reports/update_policies/sprint3-final/run_metadata.json"
        )
        record = json.loads(metadata.read_text())["final_k2_all12_handoff"]
        if record["k2_source_commit"] != SOURCE_COMMIT:
            raise ValueError("K2 metadata source commit mismatch")
        payload = record["official_opportunities_json"].encode()
    digest = sha(payload)
    if digest != "9c03399148ca2bd409ed4f84b0c2d423d68f872f1b7db25506effa45534caca1":
        raise ValueError("Official K2 opportunity checksum mismatch")
    return json.loads(payload), digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quarter", choices=QUARTERS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--historical-package", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    quarter_start = pd.Timestamp(QUARTERS[args.quarter][0])
    quarter_end = pd.Timestamp(QUARTERS[args.quarter][1])
    common_cutoff = quarter_end - pd.Timedelta(days=3)
    old_metadata = json.loads(
        (args.historical_package / args.quarter / "handoff_quyen" / "run_metadata.json").read_text()
    )
    reference_ids = set(
        pd.read_csv(
            args.historical_package / args.quarter / "handoff_quyen" / "predictions.csv",
            usecols=["prediction_id"],
        )["prediction_id"].astype(str)
    )
    opportunities, opportunities_sha = official_opportunities()
    quarter_opportunities = [
        item
        for item in opportunities
        if quarter_start <= pd.Timestamp(item["available_at_utc"]) < quarter_end
    ]

    raw = load_observations("beijing", SOURCE_CONFIG)
    data = prepare_features(raw)
    data = data.loc[
        (data.event_time >= quarter_start - pd.Timedelta(days=380))
        & (data.event_time < quarter_end)
    ]
    samples_by_delay = {delay: to_beijing_stream(data, label_delay_hours=delay) for delay in DELAYS}

    for policy_name in DELAYED_POLICIES:
        for delay in DELAYS:
            run_id = f"k2-all12-{args.quarter.lower()}-{policy_name.lower().replace(' ', '-')}-d{delay}-s42"
            run_dir = args.output / run_id
            done = run_dir / "complete.json"
            if done.exists():
                old = json.loads(done.read_text())
                if old["source_opportunities_sha256"] != opportunities_sha:
                    raise ValueError(f"Checkpoint provenance changed: {run_id}")
                print(f"SKIP_COMPLETE {run_id}", flush=True)
                continue
            if run_dir.exists():
                raise FileExistsError(f"Incomplete run directory requires investigation: {run_dir}")
            run_dir.mkdir(parents=True, exist_ok=False)

            samples = samples_by_delay[delay]
            history = tuple(
                s
                for s in samples
                if s.forecast_at < quarter_start and s.label_available_at <= quarter_start
            )
            pending = tuple(
                s
                for s in samples
                if s.forecast_at < quarter_start and s.label_available_at > quarter_start
            )
            stream = tuple(s for s in samples if quarter_start <= s.forecast_at < quarter_end)
            config = ReplayConfig(
                training_window_days=365,
                validation_window_days=7,
                min_training_samples=720,
                min_validation_samples=24,
                beijing_label_delay_hours=delay,
            )
            if policy_name == "Drift-triggered":
                policy = K2OpportunityPolicy(
                    quarter_opportunities, cooldown_hours=24, min_training_samples=720
                )
            else:
                policy = K2OpportunityHybridPolicy(
                    quarter_opportunities,
                    start_at=quarter_start.to_pydatetime(),
                    interval_days=7,
                    cooldown_hours=24,
                    min_training_samples=720,
                )
            print(f"START {run_id}", flush=True)
            result = run_replay(
                BeijingTrainer(),
                policy,
                history,
                stream,
                config,
                pending_history=pending,
                replay_end_exclusive=quarter_end.to_pydatetime(),
            )
            expected_initial = next(
                row["initial_fingerprint"]
                for row in old_metadata["runs"]
                if row["policy"] == "No update" and row["label_delay_hours"] == delay
            )
            if result.initial_fingerprint != expected_initial:
                raise ValueError(
                    f"Initial model mismatch for {run_id}: {result.initial_fingerprint} != {expected_initial}"
                )
            predictions = [
                {
                    "run_id": run_id,
                    "policy": policy_name,
                    "label_delay_hours": delay,
                    "seed": 42,
                    "prediction_id": prediction.sample_id,
                    "forecast_time": prediction.forecast_at.isoformat(),
                    "label_available_time": prediction.label_available_at.isoformat(),
                    "y_true": prediction.actual,
                    "y_pred": prediction.prediction,
                    "y_pred_persistence": prediction.baseline_prediction,
                    "model_version": prediction.model_version,
                }
                for prediction in result.predictions
                if prediction.forecast_at >= quarter_start
                and prediction.forecast_at + pd.Timedelta(hours=1) < common_cutoff
            ]
            ids = {row["prediction_id"] for row in predictions}
            if len(predictions) != len(reference_ids) or ids != reference_ids:
                raise ValueError(f"Common-ID population mismatch for {run_id}")
            attempt_rows = [
                {
                    "timestamp": event.timestamp.isoformat(),
                    "attempt_id": event.attempt_id,
                    "training_succeeded": event.training_succeeded,
                    "accepted": event.accepted,
                    "cpu_seconds": event.cpu_seconds,
                    "reason": event.reason,
                    "trigger_reason": event.trigger_reason,
                    "fit_cpu_seconds": event.fit_cpu_seconds,
                    "candidate_evaluation_cpu_seconds": event.candidate_evaluation_cpu_seconds,
                    "outcome": event.outcome,
                    "training_ids": event.training_ids,
                    "validation_ids": event.validation_ids,
                }
                for event in result.retrain_events
            ]
            summary = {
                "run_id": run_id,
                "quarter": args.quarter,
                "policy": policy_name,
                "label_delay_hours": delay,
                "seed": 42,
                "training_window_days": 365,
                "validation_window_days": 7,
                "weekly_interval_days": 7,
                "consumer_cooldown_hours": 24,
                "source_commit": SOURCE_COMMIT,
                "source_opportunities_sha256": opportunities_sha,
                "opportunities": quarter_opportunities,
                "initial_fingerprint": result.initial_fingerprint,
                "final_fingerprint": result.final_fingerprint,
                "metrics": result.metrics,
                "persistence_metrics": result.baseline_metrics,
                "prediction_count": len(predictions),
                "common_prediction_ids_sha256": sha(
                    "".join(x + "\n" for x in sorted(ids)).encode()
                ),
                "retrain_count": result.retrain_count,
                "accepted_count": result.accepted_updates,
                "rejected_count": result.rejected_updates,
                "failed_count": result.failed_updates,
                "initial_train_cpu_seconds": result.initial_training_cpu_seconds,
                "retrain_cpu_seconds": result.retraining_cpu_seconds,
                "total_cpu_seconds": result.total_cpu_seconds,
            }
            if summary["retrain_count"] != sum(
                summary[k] for k in ("accepted_count", "rejected_count", "failed_count")
            ):
                raise ValueError(f"Attempt accounting mismatch for {run_id}")
            pd.DataFrame(predictions).to_csv(run_dir / "predictions.csv", index=False)
            (run_dir / "attempts.json").write_text(json.dumps(attempt_rows, indent=2) + "\n")
            (run_dir / "run.json").write_text(json.dumps(summary, indent=2) + "\n")
            # Completion is written last; incomplete directories are never silently rerun.
            (run_dir / "complete.json").write_text(json.dumps(summary, indent=2) + "\n")
            print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
