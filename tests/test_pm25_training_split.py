import numpy as np
import pandas as pd
import pytest

from models.train import FEATURES, prepare_labelled_data, split_training_data

START = pd.Timestamp("2016-10-01T00:00:00Z")
END = START + pd.Timedelta(days=7)
TRAIN_START = START - pd.Timedelta(days=90)


def make_features():
    # Dư thêm giờ ở hai đầu để kiểm tra biên và tạo đủ nhãn.
    times = pd.date_range(
        TRAIN_START - pd.Timedelta(hours=2),
        END,
        freq="h",
    )
    frame = pd.DataFrame(np.nan, index=range(len(times)), columns=FEATURES[1:])
    frame["station_id"] = "beijing_test"
    frame["event_time"] = times
    frame["pm25_ug_m3"] = 50.0

    local = frame["event_time"].dt.tz_convert("Asia/Shanghai")
    frame["hour"] = local.dt.hour
    frame["weekday"] = local.dt.dayofweek
    frame["month"] = local.dt.month
    return frame


def split(frame):
    return split_training_data(
        frame,
        validation_start=START.isoformat(),
        validation_end=END.isoformat(),
        training_window_days=90,
    )


def test_labels_match_station_and_exact_next_hour():
    frame = pd.DataFrame(
        {
            "station_id": ["A", "B", "A", "B", "A"],
            "event_time": pd.to_datetime(
                [
                    "2015-12-31T23:00:00Z",
                    "2015-12-31T23:00:00Z",
                    "2016-01-01T00:00:00Z",
                    "2016-01-01T00:00:00Z",
                    "2016-01-01T02:00:00Z",
                ]
            ),
            "pm25_ug_m3": [10.0, 100.0, 20.0, 200.0, 40.0],
        }
    )
    labelled, generated = prepare_labelled_data(frame)
    indexed = labelled.set_index(["station_id", "event_time"])

    assert generated
    midnight_before = pd.Timestamp("2015-12-31T23:00:00Z")
    assert indexed.loc[("A", midnight_before), "target"] == 20.0
    assert indexed.loc[("B", midnight_before), "target"] == 200.0

    # A thiếu giờ 01:00: không được lấy giá trị giờ 02:00 làm nhãn.
    assert pd.isna(indexed.loc[("A", pd.Timestamp("2016-01-01T00:00:00Z")), "target"])


def test_duplicate_station_hour_is_rejected():
    frame = make_features()
    frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="Trùng station_id"):
        prepare_labelled_data(frame)


def test_exact_90_day_train_and_7_day_validation():
    # Xáo thứ tự đầu vào để kiểm tra chia theo thời gian, không theo vị trí dòng.
    frame = make_features().sample(frac=1, random_state=42)
    train, validation = split(frame)

    expected_train = pd.date_range(TRAIN_START, START, freq="h", inclusive="left")
    expected_validation = pd.date_range(START, END, freq="h", inclusive="left")

    assert train["target_time"].tolist() == expected_train.tolist()
    assert validation["target_time"].tolist() == expected_validation.tolist()
    assert len(train) == 90 * 24
    assert len(validation) == 7 * 24
    assert set(train["target_time"]).isdisjoint(validation["target_time"])
    assert END not in set(validation["target_time"])

    # Feature tùy chọn được phép thiếu, không làm mất dòng hợp lệ.
    assert train["pm25_lag_1h"].isna().all()


def test_missing_current_value_and_generated_label_are_dropped():
    frame = make_features()
    missing_time = START + pd.Timedelta(hours=5)
    frame.loc[frame["event_time"].eq(missing_time), "pm25_ug_m3"] = np.nan

    with pytest.warns(UserWarning, match="bỏ 0 dòng train, 2 dòng validation"):
        train, validation = split(frame)

    # Thiếu PM tại t: mất nhãn của t-1 và feature hiện tại của t.
    assert len(train) == 2160
    assert len(validation) == 166
    assert missing_time not in set(validation["target_time"])
    assert missing_time + pd.Timedelta(hours=1) not in set(validation["target_time"])
    assert validation[["pm25_ug_m3", "target"]].notna().all().all()


def test_missing_supplied_label_is_rejected():
    labelled, _ = prepare_labelled_data(make_features())
    labelled.loc[labelled["target_time"].eq(START), "target"] = np.nan

    with pytest.raises(ValueError, match="target không được thiếu"):
        split(labelled)
