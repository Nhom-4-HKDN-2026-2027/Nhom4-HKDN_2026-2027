import os

from dotenv import load_dotenv


def main():
    load_dotenv(".env")

    access_key = os.getenv("AWS_ACCESS_KEY_ID") or os.getenv("MINIO_ROOT_USER", "minioadmin")
    secret_key = os.getenv("AWS_SECRET_ACCESS_KEY") or os.getenv(
        "MINIO_ROOT_PASSWORD", "minioadmin123"
    )

    os.environ["AWS_ACCESS_KEY_ID"] = access_key
    os.environ["AWS_SECRET_ACCESS_KEY"] = secret_key
    os.environ["MINIO_ROOT_USER"] = access_key
    os.environ["MINIO_ROOT_PASSWORD"] = secret_key
    os.environ["MINIO_ENDPOINT"] = "http://localhost:9000"
    os.environ["MLFLOW_S3_ENDPOINT_URL"] = "http://localhost:9000"

    import json
    import math
    import urllib.request
    from pathlib import Path

    import numpy as np
    import pandas as pd

    from ingest.replay_simulator import join_predictions_with_available_labels
    from models.train import load_feature_table

    def call_api(path, payload=None):
        body = None
        if payload is not None:
            body = json.dumps(payload, allow_nan=False).encode("utf-8")
        request = urllib.request.Request(
            "http://localhost:8000" + path,
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.load(response)

    health = call_api("/health")
    if not health.get("model_loaded"):
        raise RuntimeError("Model is not loaded")
    model_name = health["model_name"]
    model_version = str(health["model_version"])

    features = load_feature_table("s3://features/pm25_hourly_features/")
    features["event_time"] = pd.to_datetime(features["event_time"], utc=True)

    folder = Path("data/raw/replay/monitoring_7d_delay0h")
    batches = pd.read_parquet(folder / "hourly_batches.parquet")
    batches["event_time"] = pd.to_datetime(batches["event_time"], utc=True)

    # Chỉ lấy feature của các quan sát mà simulator đã phát.
    frame = batches[["station_id", "event_time"]].merge(
        features,
        on=["station_id", "event_time"],
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    if not frame["_merge"].eq("both").all():
        raise ValueError("Some replay observations have no feature row")

    columns = [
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
    valid = np.isfinite(frame["pm25_ug_m3"].to_numpy(dtype=float))
    print("Skipped missing/nonfinite current PM2.5:", int((~valid).sum()))
    frame = frame.loc[valid].sort_values(["event_time", "station_id"])

    records = []
    for index, (event_time, group) in enumerate(frame.groupby("event_time"), 1):
        payload = {
            "timestamp": event_time.isoformat(),
            "features": json.loads(group[columns].to_json(orient="records")),
        }
        response = call_api("/predict", payload)

        if response["model_name"] != model_name or str(response["model_version"]) != model_version:
            raise RuntimeError("Model changed during no_update run")

        values = response["predictions"]
        if len(values) != len(group):
            raise ValueError("Prediction count differs from input count")
        if not all(math.isfinite(float(v)) and 0 <= float(v) <= 1000 for v in values):
            raise ValueError("Invalid API prediction")

        for station, value in zip(group["station_id"], values, strict=True):
            records.append(
                {
                    "station_id": station,
                    "target_time": event_time + pd.Timedelta(hours=1),
                    "predicted_pm25_ug_m3": float(value),
                    "model_name": model_name,
                    "model_version": model_version,
                }
            )

        if index % 24 == 0:
            print("Hours predicted:", index, flush=True)

    predictions = pd.DataFrame(records)
    output = Path("logs/replay-no-update")
    output.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(output / "predictions.parquet", index=False)

    reference_keys = None
    results = []
    for delay in (0, 24, 72):
        labels = Path(f"data/raw/replay/monitoring_7d_delay{delay}h/delayed_labels.parquet")
        scored = join_predictions_with_available_labels(
            predictions,
            labels,
            as_of_utc="2016-01-07T23:00:00Z",
            target_end_utc="2016-01-05T00:00:00Z",
        )
        if scored.empty:
            raise ValueError("No matched labels")

        keys = set(zip(scored["station_id"], scored["target_time"]))
        if reference_keys is None:
            reference_keys = keys
        elif keys != reference_keys:
            raise ValueError("Delay runs have different scoring cohorts")

        error = scored["predicted_pm25_ug_m3"] - scored["actual_pm25_ug_m3"]
        result = {
            "policy": "no_update",
            "delay_hours": delay,
            "matched": len(scored),
            "mae": float(error.abs().mean()),
            "rmse": float(np.sqrt(error.pow(2).mean())),
        }
        results.append(result)
        print(json.dumps(result))

    (output / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Saved:", output.resolve())


if __name__ == "__main__":
    main()
