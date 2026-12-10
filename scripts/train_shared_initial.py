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
    from pathlib import Path

    import pandas as pd

    from models.train import load_feature_table, train_model
    from retraining.replay_data import prepare_matured_training_data

    features = load_feature_table("s3://features/pm25_hourly_features/")

    labels = pd.read_parquet("data/raw/replay/monitoring_jan2016_delay72h/delayed_labels.parquet")

    initial_clock = pd.Timestamp("2016-01-01T00:00:00Z")

    matured = prepare_matured_training_data(
        features,
        labels,
        as_of=initial_clock,
    )

    validation_end = initial_clock - pd.Timedelta(hours=72)

    validation_start = validation_end - pd.Timedelta(days=7)

    result = train_model(
        matured,
        {
            "publish": True,
            "tracking_uri": "http://localhost:5000",
            "validation_start": validation_start.isoformat(),
            "validation_end": validation_end.isoformat(),
            "training_window_days": 90,
            "min_train_samples": 720,
        },
    )

    summary = {
        "purpose": "shared_initial_model_for_policy_comparison",
        "initial_clock": initial_clock.isoformat(),
        "label_delay_hours_used": 72,
        "validation_start": validation_start.isoformat(),
        "validation_end": validation_end.isoformat(),
        "run_id": result["run_id"],
        "model_uri": result["model_uri"],
        "train_samples": result["train_samples"],
        "validation_samples": result["validation_samples"],
        "metrics": result["metrics"],
    }

    folder = Path("logs/policy-comparison")

    folder.mkdir(parents=True, exist_ok=True)

    (folder / "shared_initial_model.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
