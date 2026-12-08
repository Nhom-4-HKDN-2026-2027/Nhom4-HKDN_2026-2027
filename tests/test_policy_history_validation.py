import csv

import pytest

from retraining.policy_history_validation import COLUMNS, validate_history


def write_history(tmp_path, rows):
    path = tmp_path / "history.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        writer.writerows(rows)
    return path


def valid_row():
    return ["2015-11-01T01:00:00Z", "Weekly", 0, 2, 1.0, 2.0, 0.5, 1, 0]


def test_valid_cumulative_history(tmp_path):
    first = valid_row()
    second = first.copy()
    second[0] = "2015-11-01T02:00:00Z"
    second[3] = 3
    assert validate_history(write_history(tmp_path, [first, second])) == 2


@pytest.mark.parametrize(
    "column,value",
    [
        (0, "2015-11-01T01:00:00"),
        (1, ""),
        (2, -1),
        (4, "nan"),
        (5, "inf"),
        (6, -0.1),
        (8, 2),
    ],
)
def test_invalid_observation_is_rejected(tmp_path, column, value):
    row = valid_row()
    row[column] = value
    with pytest.raises(ValueError, match="History line 2"):
        validate_history(write_history(tmp_path, [row]))


def test_duplicate_key_is_rejected(tmp_path):
    row = valid_row()
    with pytest.raises(ValueError, match="Duplicate"):
        validate_history(write_history(tmp_path, [row, row]))


def test_decreasing_count_is_rejected(tmp_path):
    first = valid_row()
    second = first.copy()
    second[0] = "2015-11-01T02:00:00Z"
    second[3] = 1
    with pytest.raises(ValueError, match="decrease"):
        validate_history(write_history(tmp_path, [first, second]))


def test_empty_history_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="empty"):
        validate_history(write_history(tmp_path, []))


def test_missing_labels_have_no_error(tmp_path):
    row = valid_row()
    row[3:6] = [0, "", ""]
    assert validate_history(write_history(tmp_path, [row])) == 1
