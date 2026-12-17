"""Đọc feature từ MinIO, train LightGBM và đánh giá theo thời gian."""

import argparse
import io
import os
from urllib.parse import urlsplit

import boto3
import mlflow.pyfunc
import numpy as np
import pandas as pd
from botocore.config import Config


def load_feature_table(uri):
    """Đọc một file Parquet hoặc CSV từ s3://bucket/key."""
    location = urlsplit(uri)
    bucket = location.netloc
    key = location.path.lstrip("/")

    if location.scheme != "s3" or not bucket or not key:
        raise ValueError("Đường dẫn phải có dạng s3://bucket/file.parquet")
    if location.query or location.fragment:
        raise ValueError("Đường dẫn S3 không được có query hoặc fragment")
    if not key.endswith("/") and not key.lower().endswith((".parquet", ".csv")):
        raise ValueError("Dùng file .parquet/.csv hoặc prefix kết thúc bằng /")

    endpoint = os.getenv("MLFLOW_S3_ENDPOINT_URL")
    if not endpoint:
        raise ValueError("Chưa đặt MLFLOW_S3_ENDPOINT_URL cho MinIO")

    client = boto3.client(
        "s3",
        endpoint_url=endpoint,
        region_name=os.getenv("AWS_DEFAULT_REGION", "us-east-1"),
        config=Config(
            signature_version="s3v4",
            connect_timeout=10,
            read_timeout=60,
            s3={"addressing_style": "path"},
        ),
    )

    from urllib.parse import unquote

    keys = [key]
    if key.endswith("/"):
        keys = sorted(
            obj["Key"]
            for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=key)
            for obj in page.get("Contents", [])
            if obj["Key"].lower().endswith(".parquet")
        )
        if not keys:
            raise ValueError(f"Không có file Parquet dưới {uri}")
    frames = []
    expected_columns = None
    for object_key in keys:
        body = client.get_object(Bucket=bucket, Key=object_key)["Body"]
        try:
            content = io.BytesIO(body.read())
        finally:
            body.close()
        if object_key.lower().endswith(".parquet"):
            frame = pd.read_parquet(content)
        else:
            frame = pd.read_csv(content, dtype={"station_id": "string"})
        # Cột partition có thể không nằm trong nội dung Parquet của DuckDB.
        stations = [
            unquote(part.split("=", 1)[1])
            for part in object_key.split("/")[:-1]
            if part.startswith("station_id=")
        ]
        if len(stations) > 1:
            raise ValueError(f"Partition không rõ ràng: {object_key}")
        if stations:
            if "station_id" in frame:
                if (
                    frame["station_id"].isna().any()
                    or not frame["station_id"].eq(stations[0]).all()
                ):
                    raise ValueError(f"station_id không khớp partition: {object_key}")
            else:
                frame["station_id"] = stations[0]
        columns = set(frame.columns)
        if expected_columns is not None and columns != expected_columns:
            raise ValueError(f"Schema giữa các file không khớp: {object_key}")
        expected_columns = columns
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def prepare_labelled_data(data):
    """Ghép nhãn offline đúng trạm và +1h; không xác nhận nhãn đã đến trong replay."""
    frame = data.copy()
    if frame.empty or not frame.columns.is_unique:
        raise ValueError("Bảng rỗng hoặc có cột trùng.")
    present = {"target", "target_time"} & set(frame.columns)
    if present and len(present) != 2:
        raise ValueError("Cần cả target và target_time, hoặc không có cả hai để tự tạo nhãn.")
    if present:
        frame["target_time"] = pd.to_datetime(frame["target_time"].map(parse_utc_time), utc=True)
        return frame, False
    missing = {"station_id", "event_time", "pm25_ug_m3"} - set(frame.columns)
    if missing:
        raise ValueError(f"Thiếu cột tạo nhãn: {sorted(missing)}")
    station = frame["station_id"]
    if station.isna().any() or not station.map(lambda x: isinstance(x, str)).all():
        raise ValueError("station_id phải là chuỗi không thiếu.")
    frame["station_id"] = station.str.strip()
    if frame["station_id"].eq("").any():
        raise ValueError("station_id không được rỗng.")
    frame["event_time"] = pd.to_datetime(frame["event_time"].map(parse_utc_time), utc=True)
    if frame["event_time"].dt.floor("h").ne(frame["event_time"]).any():
        raise ValueError("event_time phải nằm đúng giờ.")
    if frame.duplicated(["station_id", "event_time"]).any():
        raise ValueError("Trùng station_id và event_time.")
    frame["target_time"] = frame["event_time"] + pd.Timedelta(hours=1)
    labels = frame[["station_id", "event_time", "pm25_ug_m3"]].rename(
        columns={"event_time": "target_time", "pm25_ug_m3": "target"}
    )
    return frame.merge(
        labels, on=["station_id", "target_time"], how="left", validate="one_to_one"
    ), True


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

CALENDAR_RANGES = {
    "hour": (0, 23),
    "weekday": (0, 6),
    "month": (1, 12),
}


def parse_utc_time(value):
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp) or timestamp.tzinfo is None:
        raise ValueError("Thời gian phải hợp lệ và có múi giờ.")
    return timestamp.tz_convert("UTC")


def validate_training_data(data):
    import numpy as np

    frame = data.copy()
    if frame.empty or not frame.columns.is_unique:
        raise ValueError("Bảng rỗng hoặc có tên cột trùng.")

    missing = set(FEATURES + ["target", "target_time"]) - set(frame.columns)
    if missing:
        raise ValueError(f"Thiếu cột: {sorted(missing)}")

    station = frame["station_id"]
    if station.isna().any() or not station.map(lambda value: isinstance(value, str)).all():
        raise ValueError("station_id phải là chuỗi, không được thiếu.")

    frame["station_id"] = station.str.strip()
    if frame["station_id"].eq("").any():
        raise ValueError("station_id không được rỗng.")

    for name in FEATURES[1:] + ["target"]:
        if frame[name].map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError(f"{name} không được chứa giá trị boolean.")

        frame[name] = pd.to_numeric(frame[name], errors="raise").astype("float64")
        values = frame[name]

        if np.isinf(values).any():
            raise ValueError(f"{name} chứa inf hoặc -inf.")

        if name in {"pm25_ug_m3", "target", *CALENDAR_RANGES}:
            if values.isna().any():
                raise ValueError(f"{name} không được thiếu.")

        if name in CALENDAR_RANGES:
            lower, upper = CALENDAR_RANGES[name]
            if (~values.between(lower, upper) | values.mod(1).ne(0)).any():
                raise ValueError(f"{name} phải là số nguyên từ {lower} đến {upper}.")
            frame[name] = values.astype("int64")

        elif name.startswith("pm25_") or name in {
            "target",
            "wind_speed_m_s",
            "precipitation_mm",
        }:
            if values.lt(0).any():
                raise ValueError(f"{name} không được âm.")

        elif name in {"relative_humidity_pct", "wind_direction_deg"}:
            upper = 100 if name == "relative_humidity_pct" else 360
            if (~values.dropna().between(0, upper)).any():
                raise ValueError(f"{name} phải nằm trong khoảng 0–{upper}.")

    frame["target_time"] = pd.to_datetime(frame["target_time"].map(parse_utc_time), utc=True)
    if frame["target_time"].dt.floor("h").ne(frame["target_time"]).any():
        raise ValueError("target_time phải nằm đúng mốc giờ.")

    if frame.duplicated(["station_id", "target_time"]).any():
        raise ValueError("Trùng station_id và target_time.")

    if "event_time" in frame:
        frame["event_time"] = pd.to_datetime(frame["event_time"].map(parse_utc_time), utc=True)
        if (frame["target_time"] - frame["event_time"]).ne(pd.Timedelta(hours=1)).any():
            raise ValueError("target_time phải bằng event_time + 1 giờ.")

    return frame.sort_values(["target_time", "station_id"]).reset_index(drop=True)


def split_training_data(
    data,
    validation_start,
    validation_end,
    training_window_days=365,
    min_train_samples=720,
):
    """Chia theo target_time; không shuffle và không dùng validation để train."""
    if training_window_days <= 0 or min_train_samples <= 0:
        raise ValueError("Cửa sổ train và số mẫu tối thiểu phải lớn hơn 0.")

    start = parse_utc_time(validation_start)
    end = parse_utc_time(validation_end)

    if start >= end:
        raise ValueError("validation_end phải sau validation_start.")
    if start.floor("h") != start or end.floor("h") != end:
        raise ValueError("Mốc chia phải nằm đúng giờ.")

    frame, generated_labels = prepare_labelled_data(data)
    train_start = start - pd.Timedelta(days=training_window_days)

    frame = frame.loc[frame["target_time"].ge(train_start) & frame["target_time"].lt(end)].copy()
    if generated_labels:
        import warnings

        unusable = frame["target"].isna() | frame["pm25_ug_m3"].isna()
        if unusable.any():
            dropped_train = int((unusable & frame["target_time"].lt(start)).sum())
            dropped_val = int((unusable & frame["target_time"].ge(start)).sum())
            warnings.warn(
                f"Thiếu PM2.5 hiện tại hoặc nhãn +1h: bỏ {dropped_train} dòng train, "
                f"{dropped_val} dòng validation; không điền nhãn giả.",
                UserWarning,
                stacklevel=2,
            )
        frame = frame.loc[~unusable].copy()
    frame = validate_training_data(frame)

    train = frame.loc[frame["target_time"].ge(train_start) & frame["target_time"].lt(start)].copy()

    validation = frame.loc[frame["target_time"].ge(start) & frame["target_time"].lt(end)].copy()

    if len(train) < min_train_samples:
        raise ValueError(f"Chỉ có {len(train)} dòng train, cần ít nhất {min_train_samples}.")
    if validation.empty:
        raise ValueError("Không có dữ liệu trong kỳ validation.")

    return train, validation


def prepare_prediction_features(data):
    """Kiểm tra feature dự đoán bằng cùng quy tắc của dữ liệu train."""
    frame = pd.DataFrame(data).copy()
    if frame.empty or not frame.columns.is_unique:
        raise ValueError("Đầu vào rỗng hoặc có tên cột trùng.")

    required = {"station_id", "pm25_ug_m3", *CALENDAR_RANGES}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Thiếu feature bắt buộc: {sorted(missing)}")

    for name in set(FEATURES) - set(frame.columns):
        frame[name] = np.nan

    # Chỉ dùng phần kiểm tra kiểu/range; không yêu cầu nhãn khi dự đoán.
    result = frame[FEATURES].copy()
    station = result["station_id"]
    if station.isna().any() or not station.map(lambda value: isinstance(value, str)).all():
        raise ValueError("station_id phải là chuỗi, không được thiếu.")
    result["station_id"] = station.str.strip()
    if result["station_id"].eq("").any():
        raise ValueError("station_id không được rỗng.")

    for name in FEATURES[1:]:
        if result[name].map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError(f"{name} không được chứa boolean.")

        values = pd.to_numeric(result[name], errors="raise").astype("float64")
        if np.isinf(values).any():
            raise ValueError(f"{name} chứa inf hoặc -inf.")
        if name in required and values.isna().any():
            raise ValueError(f"{name} không được thiếu.")

        if name in CALENDAR_RANGES:
            lower, upper = CALENDAR_RANGES[name]
            if (~values.between(lower, upper) | values.mod(1).ne(0)).any():
                raise ValueError(f"{name} phải là số nguyên từ {lower} đến {upper}.")
            values = values.astype("int64")
        elif name.startswith("pm25_") or name in {"wind_speed_m_s", "precipitation_mm"}:
            if values.lt(0).any():
                raise ValueError(f"{name} không được âm.")
        elif name in {"relative_humidity_pct", "wind_direction_deg"}:
            upper = 100 if name == "relative_humidity_pct" else 360
            if (~values.dropna().between(0, upper)).any():
                raise ValueError(f"{name} phải nằm trong khoảng 0–{upper}.")

        result[name] = values

    return result


class PM25ServingModel(mlflow.pyfunc.PythonModel):
    """Model và bảng mã trạm được lưu cùng nhau."""

    def __init__(self, fitted_model, station_mapping):
        self.fitted_model = fitted_model
        self.station_mapping = dict(station_mapping)

    def predict(self, context, model_input, params=None):
        frame = prepare_prediction_features(model_input)

        # Trạm chưa thấy -> NaN; dùng nguyên mapping đã học khi train.
        frame["station_id"] = frame["station_id"].map(self.station_mapping)
        predictions = np.asarray(
            self.fitted_model.predict(frame.astype("float64")),
            dtype=float,
        )
        if not np.isfinite(predictions).all():
            raise ValueError("Model trả dự đoán NaN hoặc vô cực.")

        return np.maximum(predictions, 0.0)


def train_model(train_data, config):
    """Train và đánh giá; chưa đăng ký version hoặc chọn champion."""
    import time

    from lightgbm import LGBMRegressor

    if not isinstance(config, dict):
        raise TypeError("config phải là dictionary.")

    publish = config.get("publish", False)
    if not isinstance(publish, bool):
        raise ValueError("publish phải là True hoặc False.")

    tracking_uri = config.get("tracking_uri")
    if tracking_uri is None:
        tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "")

    if publish:
        if not isinstance(tracking_uri, str) or not tracking_uri.strip():
            raise ValueError("Bật publish cần cung cấp tracking_uri.")
        if os.getenv("MLFLOW_RUN_ID", "").strip():
            raise ValueError("Hãy bỏ MLFLOW_RUN_ID để tránh ghi vào run cũ.")
        if mlflow.active_run() is not None:
            raise ValueError("Hãy kết thúc MLflow run đang mở trước khi train.")

    train, validation = split_training_data(
        train_data,
        validation_start=config["validation_start"],
        validation_end=config["validation_end"],
        training_window_days=config.get("training_window_days", 365),
        min_train_samples=config.get("min_train_samples", 720),
    )

    # Chỉ học bảng mã trạm từ tập train.
    station_mapping = {
        name: index for index, name in enumerate(sorted(train["station_id"].unique()))
    }
    x_train = prepare_prediction_features(train)
    x_train["station_id"] = x_train["station_id"].map(station_mapping)

    params = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "random_state": 42,
        "n_jobs": 2,
        "verbosity": -1,
    }
    overrides = config.get("model_params", {})
    unknown = set(overrides) - set(params)
    if unknown:
        raise ValueError(f"Tham số chưa hỗ trợ: {sorted(unknown)}")
    params.update(overrides)

    estimator = LGBMRegressor(**params)

    cpu_start = time.process_time()
    wall_start = time.perf_counter()
    estimator.fit(
        x_train.astype("float64"),
        train["target"],
        categorical_feature=["station_id"],
    )
    train_cpu_seconds = time.process_time() - cpu_start
    train_wall_seconds = time.perf_counter() - wall_start

    model = PM25ServingModel(estimator, station_mapping)
    validation_inputs = prepare_prediction_features(validation)
    predictions = model.predict(None, validation_inputs)

    actual = validation["target"].to_numpy(dtype=float)
    persistence = validation["pm25_ug_m3"].to_numpy(dtype=float)

    metrics = {
        "train_cpu_seconds": train_cpu_seconds,
        "train_wall_seconds": train_wall_seconds,
    }
    for prefix, values in [
        ("", predictions),
        ("persistence_", persistence),
    ]:
        errors = values - actual
        metrics[prefix + "mae"] = float(np.abs(errors).mean())
        metrics[prefix + "rmse"] = float(np.sqrt(np.square(errors).mean()))

    if not np.isfinite(list(metrics.values())).all():
        raise ValueError("Metric có giá trị không hữu hạn.")

    evaluation = validation[["station_id", "target_time", "target"]].copy()
    evaluation["prediction"] = predictions
    evaluation["persistence_prediction"] = persistence

    result = {
        "model": model,
        "params": params,
        "metrics": metrics,
        "train_samples": len(train),
        "validation_samples": len(validation),
        "validation_inputs": validation_inputs,
        "evaluation": evaluation,
        "run_id": None,
        "model_uri": None,
    }

    if publish:
        result = publish_training_result(result, config, tracking_uri)
    return result


def publish_training_result(result, config, tracking_uri):
    """Log model và kiểm tra reload; không register hoặc promote."""
    import sys
    import tempfile
    from importlib.metadata import version
    from pathlib import Path

    import cloudpickle
    import mlflow
    from mlflow.models import ModelSignature
    from mlflow.types import ColSpec, Schema

    if not tracking_uri or not tracking_uri.strip():
        raise ValueError("Chưa cung cấp địa chỉ MLflow.")
    if mlflow.active_run() is not None:
        raise ValueError("Hãy kết thúc MLflow run đang mở trước khi publish.")
    if os.getenv("MLFLOW_RUN_ID", "").strip():
        raise ValueError("Hãy bỏ MLFLOW_RUN_ID để tránh ghi vào run cũ.")

    required = {"station_id", "pm25_ug_m3", *CALENDAR_RANGES}
    signature = ModelSignature(
        inputs=Schema(
            [
                ColSpec(
                    "string"
                    if name == "station_id"
                    else "long"
                    if name in CALENDAR_RANGES
                    else "double",
                    name,
                    required=name in required,
                )
                for name in FEATURES
            ]
        ),
        outputs=Schema([ColSpec("double")]),
    )

    inputs = result["validation_inputs"]
    example = inputs.head(2).copy()
    expected = result["model"].predict(None, inputs)

    mlflow.set_tracking_uri(tracking_uri.strip())
    mlflow.set_experiment("pm25_forecasting")

    training_days = config.get("training_window_days", 365)
    with mlflow.start_run(run_name=f"lightgbm-{training_days}day-retraining") as run:
        mlflow.log_params(result["params"])
        mlflow.log_params(
            {
                "training_window_days": config.get("training_window_days", 365),
                "validation_start": str(config["validation_start"]),
                "validation_end": str(config["validation_end"]),
                "train_samples": result["train_samples"],
                "validation_samples": result["validation_samples"],
                "forecast_horizon_hours": 1,
            }
        )
        mlflow.log_metrics(result["metrics"])
        mlflow.set_tags(
            {
                "model_name": "pm25_forecasting",
                "feature_schema_version": "pm25-13-v2-int64-calendar",
                "prediction_postprocessing": "clip_at_zero",
            }
        )

        with tempfile.TemporaryDirectory(prefix="pm25-handoff-") as directory:
            folder = Path(directory)
            result["evaluation"].to_csv(folder / "validation_predictions.csv", index=False)
            inputs.to_parquet(folder / "validation_inputs.parquet", index=False)
            mlflow.log_artifacts(str(folder), artifact_path="handoff")

        # Nhúng code wrapper để model không phụ thuộc file train.py
        # có tồn tại trên máy người nhận hay không.
        module = sys.modules[type(result["model"]).__module__]
        cloudpickle.register_pickle_by_value(module)
        try:
            info = mlflow.pyfunc.log_model(
                name="model",
                python_model=result["model"],
                signature=signature,
                input_example=example,
                pip_requirements=[
                    f"{package}=={version(package)}"
                    for package in [
                        "mlflow",
                        "lightgbm",
                        "numpy",
                        "pandas",
                        "cloudpickle",
                        "scikit-learn",
                    ]
                ],
            )
        finally:
            cloudpickle.unregister_pickle_by_value(module)

        reloaded = mlflow.pyfunc.load_model(info.model_uri)
        np.testing.assert_allclose(
            reloaded.predict(inputs),
            expected,
            rtol=1e-7,
            atol=1e-9,
        )

        # Kiểm tra thêm tên trạm chưa có trong tập train.
        unseen = example.iloc[[0]].copy()
        unseen["station_id"] = "__unseen_station_smoke_test__"
        np.testing.assert_allclose(
            reloaded.predict(unseen),
            result["model"].predict(None, unseen),
            rtol=1e-7,
            atol=1e-9,
        )

        result["run_id"] = run.info.run_id
        result["model_uri"] = info.model_uri

    return result


def main():
    import json

    parser = argparse.ArgumentParser(
        description="Đọc feature từ MinIO, train LightGBM và so với Persistence."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="s3://bucket/file.parquet hoặc s3://bucket/prefix/",
    )
    parser.add_argument("--validation-start", required=True)
    parser.add_argument("--validation-end", required=True)
    parser.add_argument("--training-window-days", type=int, default=365)
    parser.add_argument("--min-train-samples", type=int, default=720)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=2)
    parser.add_argument("--publish", action="store_true", help="Log model và kết quả lên MLflow")
    args = parser.parse_args()

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    if args.publish and not tracking_uri:
        parser.error("Bật --publish cần đặt MLFLOW_TRACKING_URI trước.")
    if args.publish and os.getenv("MLFLOW_RUN_ID", "").strip():
        parser.error("Hãy bỏ MLFLOW_RUN_ID để tránh ghi vào run cũ.")

    if args.n_estimators <= 0 or args.n_jobs <= 0:
        parser.error("--n-estimators và --n-jobs phải lớn hơn 0.")

    config = {
        "publish": args.publish,
        "tracking_uri": tracking_uri,
        "validation_start": args.validation_start,
        "validation_end": args.validation_end,
        "training_window_days": args.training_window_days,
        "min_train_samples": args.min_train_samples,
        "model_params": {
            "n_estimators": args.n_estimators,
            "random_state": args.seed,
            "n_jobs": args.n_jobs,
        },
    }

    try:
        data = load_feature_table(args.input)
        result = train_model(data, config)
    except Exception as exc:
        raise SystemExit(f"Training thất bại: {exc}") from exc

    summary = {
        "input": args.input,
        "train_samples": result["train_samples"],
        "validation_samples": result["validation_samples"],
        "params": result["params"],
        "metrics": result["metrics"],
        "run_id": result["run_id"],
        "model_uri": result["model_uri"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False))
    if args.publish:
        print("Đã log và kiểm tra reload; chưa đăng ký version hoặc gán champion.")
    else:
        print("Chỉ train và đánh giá; chưa lưu model hoặc log MLflow.")


if __name__ == "__main__":
    main()
