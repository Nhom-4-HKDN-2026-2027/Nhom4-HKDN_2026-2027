"""Compare fixed and weekly models using matured labels only."""

import json
import os
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from dotenv import load_dotenv

from models.train import load_feature_table, train_model
from retraining.policy_gate import passes_quality_gate
from retraining.replay_data import prepare_matured_training_data

START = pd.Timestamp("2016-01-01T00:00:00Z")
END = pd.Timestamp("2016-02-01T00:00:00Z")
CUTOFF = END - pd.Timedelta(hours=72)

FEATURES = [
    "station_id",
    "pm25_ug_m3",
    "pm25_lag_1h",
    "pm25_lag_3h",
    "pm25_lag_24h",
    "hour",
    "weekday",
    "month",
    "temperature_c",
    "relative_humidity_pct",
    "wind_speed_m_s",
    "wind_direction_deg",
    "precipitation_mm",
]


def configure():
    load_dotenv(".env")
    access = os.getenv("AWS_ACCESS_KEY_ID") or os.getenv("MINIO_ROOT_USER", "minioadmin")
    secret = os.getenv("AWS_SECRET_ACCESS_KEY") or os.getenv("MINIO_ROOT_PASSWORD", "minioadmin123")
    os.environ.update(
        {
            "AWS_ACCESS_KEY_ID": access,
            "AWS_SECRET_ACCESS_KEY": secret,
            "MINIO_ROOT_USER": access,
            "MINIO_ROOT_PASSWORD": secret,
            "MINIO_ENDPOINT": "http://localhost:9000",
            "MLFLOW_S3_ENDPOINT_URL": "http://localhost:9000",
            "MLFLOW_TRACKING_URI": "http://localhost:5000",
        }
    )
    mlflow.set_tracking_uri("http://localhost:5000")


def predict_checked(predictor, inputs):
    values = np.asarray(predictor(inputs), dtype=float)
    if values.shape != (len(inputs),):
        raise ValueError("Unexpected prediction shape")
    if not np.isfinite(values).all() or ((values < 0) | (values > 1000)).any():
        raise ValueError("Invalid model outputs")
    return values


def run_scenario(features, initial, *, policy, delay):
    directory = Path(f"data/raw/replay/monitoring_jan2016_delay{delay}h")
    labels = pd.read_parquet(directory / "delayed_labels.parquet")
    for column in ("target_time", "label_available_at"):
        labels[column] = pd.to_datetime(labels[column], utc=True)

    batches = pd.read_parquet(directory / "hourly_batches.parquet")
    batches["event_time"] = pd.to_datetime(batches["event_time"], utc=True)

    inputs = batches[["station_id", "event_time"]].merge(
        features,
        on=["station_id", "event_time"],
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    if not inputs["_merge"].eq("both").all():
        raise ValueError("Replay observations missing feature rows")

    usable = np.isfinite(inputs["pm25_ug_m3"].to_numpy(dtype=float))
    inputs = inputs.loc[usable].sort_values(["event_time", "station_id"])
    by_hour = {timestamp: group for timestamp, group in inputs.groupby("event_time")}
    released = {timestamp: group for timestamp, group in labels.groupby("label_available_at")}

    predictor = initial.predict
    next_update = START + pd.Timedelta(days=7)
    cpu_total = 0.0
    attempts = updates = matched = 0
    absolute_sum = squared_sum = 0.0
    pending = {}
    scored_keys = set()
    history = []
    training_events = []

    for now in pd.date_range(START, END, freq="h", inclusive="left"):
        # Evaluate only labels that have actually arrived.
        arrived = released.get(now)
        if arrived is not None:
            for row in arrived.itertuples(index=False):
                key = (row.station_id, row.target_time)
                if key not in pending:
                    continue
                prediction = pending.pop(key)
                actual = float(row.actual_pm25_ug_m3)
                if not np.isfinite(actual):
                    continue
                if key in scored_keys:
                    raise ValueError("Prediction scored twice")
                scored_keys.add(key)
                error = prediction - actual
                matched += 1
                absolute_sum += abs(error)
                squared_sum += error * error

        # Do not spend retraining CPU on forecasts outside the scoring horizon.
        if policy == "weekly" and now >= next_update and now + pd.Timedelta(hours=1) < CUTOFF:
            matured = prepare_matured_training_data(features, labels, as_of=now)
            validation_end = now - pd.Timedelta(hours=delay)
            validation_start = validation_end - pd.Timedelta(days=7)

            candidate = train_model(
                matured,
                {
                    "publish": False,
                    "validation_start": validation_start.isoformat(),
                    "validation_end": validation_end.isoformat(),
                    "training_window_days": 90,
                    "min_train_samples": 720,
                },
            )
            metrics = candidate["metrics"]
            cpu = float(metrics["train_cpu_seconds"])
            if not np.isfinite(cpu) or cpu < 0:
                raise ValueError("Invalid training CPU")
            attempts += 1
            cpu_total += cpu

            # Compare the current model on exactly the candidate's validation.
            actual = candidate["evaluation"]["target"].to_numpy(dtype=float)
            current = predict_checked(predictor, candidate["validation_inputs"])
            error = current - actual

            accepted = passes_quality_gate(
                candidate_mae=float(metrics["mae"]),
                candidate_rmse=float(metrics["rmse"]),
                persistence_mae=float(metrics["persistence_mae"]),
                persistence_rmse=float(metrics["persistence_rmse"]),
                champion_mae=float(np.abs(error).mean()),
                champion_rmse=float(np.sqrt(np.square(error).mean())),
            )

            if accepted:

                def predict_candidate(frame, model=candidate["model"]):
                    return model.predict(None, frame)

                predict_checked(predict_candidate, candidate["validation_inputs"])
                predictor = predict_candidate
                updates += 1

            training_events.append(
                {
                    "sim_time": now.isoformat(),
                    "policy": policy,
                    "delay_hours": delay,
                    "train_cpu_seconds": cpu,
                    "accepted_quality_gate": accepted,
                    "mae": float(metrics["mae"]),
                    "rmse": float(metrics["rmse"]),
                }
            )
            print(
                f"{policy} delay={delay} time={now} cpu={cpu:.4f} accepted={accepted}",
                flush=True,
            )
            next_update += pd.Timedelta(days=7)

        target = now + pd.Timedelta(hours=1)
        group = by_hour.get(now)
        if target < CUTOFF and group is not None:
            values = predict_checked(predictor, group[FEATURES])
            for station, value in zip(group["station_id"], values, strict=True):
                key = (station, target)
                if key in pending:
                    raise ValueError("Duplicate prediction")
                pending[key] = float(value)

        history.append(
            {
                "sim_time": now.isoformat(),
                "policy": policy,
                "delay_hours": delay,
                "matched": matched,
                "mae": absolute_sum / matched if matched else None,
                "rmse": np.sqrt(squared_sum / matched) if matched else None,
                "retrain_cpu_seconds": cpu_total,
                "training_attempts": attempts,
                "accepted_updates": updates,
            }
        )

    if not matched:
        raise ValueError("No scorable predictions")
    if pending:
        raise ValueError("Common-cohort predictions still awaiting labels")

    summary = history[-1]
    return summary, history, training_events, scored_keys


def main():
    configure()
    output = Path("logs/policy-comparison")
    receipt = json.loads((output / "shared_initial_model.json").read_text(encoding="utf-8"))
    initial = mlflow.pyfunc.load_model(receipt["model_uri"])
    features = load_feature_table("s3://features/pm25_hourly_features/")
    features["event_time"] = pd.to_datetime(features["event_time"], utc=True)

    summaries, history, events = [], [], []
    reference_keys = None

    for delay in (0, 24, 72):
        for policy in ("no_update", "weekly"):
            summary, trace, training, keys = run_scenario(
                features, initial, policy=policy, delay=delay
            )
            if reference_keys is None:
                reference_keys = keys
            elif keys != reference_keys:
                raise ValueError("Scoring cohorts differ across scenarios")
            summaries.append(summary)
            history.extend(trace)
            events.extend(training)
            print(json.dumps(summary), flush=True)

    pd.DataFrame(summaries).to_csv(output / "policy_summary.csv", index=False)
    pd.DataFrame(history).to_csv(output / "policy_history.csv", index=False)
    pd.DataFrame(events).to_csv(output / "training_events.csv", index=False)
    print("Saved comparison:", output.resolve())
    print("Initial training CPU is excluded from retraining totals.")
    print("No Registry promotion or Serving changes performed.")


if __name__ == "__main__":
    main()
