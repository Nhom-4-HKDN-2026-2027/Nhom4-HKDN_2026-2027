import numpy as np
import pandas as pd
import pytest

from models.train import FEATURES, split_training_data

START = pd.Timestamp("2016-10-01T00:00:00Z")
END = START + pd.Timedelta(days=7)


@pytest.fixture
def hourly_features():
    # Đủ dữ liệu cho cả hai cửa sổ và dư giờ để kiểm tra biên.
    times = pd.date_range(
        START - pd.Timedelta(days=366),
        END,
        freq="h",
    )
    frames = []
    for station, offset in [("beijing_A", 0), ("beijing_B", 100)]:
        frame = pd.DataFrame(np.nan, index=range(len(times)), columns=FEATURES[1:])
        frame["station_id"] = station
        frame["event_time"] = times
        frame["pm25_ug_m3"] = 20 + offset + np.arange(len(times)) % 60
        local = frame["event_time"].dt.tz_convert("Asia/Shanghai")
        frame["hour"] = local.dt.hour
        frame["weekday"] = local.dt.dayofweek
        frame["month"] = local.dt.month
        frames.append(frame)

    return pd.concat(frames, ignore_index=True).sample(frac=1, random_state=42)


def split(frame, **kwargs):
    return split_training_data(
        frame,
        validation_start=START.isoformat(),
        validation_end=END.isoformat(),
        **kwargs,
    )


def check_window(train, validation, days):
    expected_train = pd.date_range(
        START - pd.Timedelta(days=days),
        START,
        freq="h",
        inclusive="left",
    )
    expected_validation = pd.date_range(START, END, freq="h", inclusive="left")

    assert len(train) == 2 * days * 24
    assert len(validation) == 2 * 7 * 24
    for station in ["beijing_A", "beijing_B"]:
        actual_train = train.loc[train["station_id"].eq(station), "target_time"].sort_values()
        actual_validation = validation.loc[
            validation["station_id"].eq(station), "target_time"
        ].sort_values()
        assert actual_train.tolist() == expected_train.tolist()
        assert actual_validation.tolist() == expected_validation.tolist()

    assert set(train["target_time"]).isdisjoint(validation["target_time"])


def test_default_training_window_is_365_days(hourly_features):
    train, validation = split(hourly_features)
    check_window(train, validation, 365)


@pytest.mark.parametrize("days", [90, 365])
def test_explicit_training_window_is_preserved(hourly_features, days):
    train, validation = split(hourly_features, training_window_days=days)
    check_window(train, validation, days)


def test_both_windows_use_identical_validation(hourly_features):
    _, validation_90 = split(hourly_features, training_window_days=90)
    _, validation_365 = split(hourly_features, training_window_days=365)

    keys = ["station_id", "target_time"]
    # So sánh toàn bộ dòng, gồm khóa, feature, target và PM hiện tại
    # được dùng làm Persistence; không chỉ so sánh số mẫu.
    pd.testing.assert_frame_equal(
        validation_90.sort_values(keys).reset_index(drop=True),
        validation_365.sort_values(keys).reset_index(drop=True),
    )


def test_train_model_default_matches_explicit_365(hourly_features):
    from models.train import train_model

    config = {
        "validation_start": START.isoformat(),
        "validation_end": END.isoformat(),
        "publish": False,
        # Ít cây để kiểm tra hành vi nhanh, không đánh giá chất lượng model.
        "model_params": {
            "n_estimators": 5,
            "random_state": 42,
            "n_jobs": 1,
        },
    }
    default = train_model(hourly_features, config)
    explicit = train_model(
        hourly_features,
        {**config, "training_window_days": 365},
    )

    assert default["train_samples"] == explicit["train_samples"] == 2 * 365 * 24
    assert default["validation_samples"] == explicit["validation_samples"] == 2 * 7 * 24

    pd.testing.assert_frame_equal(default["validation_inputs"], explicit["validation_inputs"])
    pd.testing.assert_frame_equal(default["evaluation"], explicit["evaluation"])
    assert default["run_id"] is None
    assert default["model_uri"] is None


@pytest.mark.parametrize(
    ("extra_args", "expected_days"),
    [
        ([], 365),
        (["--training-window-days", "90"], 90),
    ],
)
def test_training_cli_passes_correct_window(monkeypatch, capsys, extra_args, expected_days):
    import json
    import sys

    import models.train as training

    captured = {}
    sentinel = object()

    def fake_load(uri):
        assert uri == "s3://features/test.parquet"
        return sentinel

    def fake_train(data, config):
        assert data is sentinel
        captured.update(config)
        return {
            "train_samples": 1000,
            "validation_samples": 100,
            "params": config["model_params"],
            "metrics": {},
            "run_id": None,
            "model_uri": None,
        }

    monkeypatch.setattr(training, "load_feature_table", fake_load)
    monkeypatch.setattr(training, "train_model", fake_train)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "models/train.py",
            "--input",
            "s3://features/test.parquet",
            "--validation-start",
            START.isoformat(),
            "--validation-end",
            END.isoformat(),
            *extra_args,
        ],
    )

    training.main()

    assert captured["training_window_days"] == expected_days
    assert captured["publish"] is False
    # CLI xuất JSON rồi mới in dòng thông báo cuối.
    summary, _ = json.JSONDecoder().raw_decode(capsys.readouterr().out.lstrip())
    assert summary["run_id"] is None
    assert summary["model_uri"] is None
