import csv
from unittest.mock import Mock

import pytest

from scripts import import_ai_prediction_history as importer


def write_history(tmp_path, rows):
    path = tmp_path / "history.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(importer.COLUMNS)
        writer.writerows(rows)
    return path


def observation():
    return ["2015-11-01T01:00:00Z", "run-1", "Weekly", 24, 2, 1.0, 2.0]


def test_dry_run_does_not_call_docker(tmp_path, monkeypatch):
    path = write_history(tmp_path, [observation()])
    compose = Mock()
    monkeypatch.setattr(importer, "compose", compose)

    importer.main(
        [
            "--input",
            str(path),
            "--experiment-id",
            "test_90d",
            "--training-window-days",
            "90",
            "--dry-run",
        ]
    )

    compose.assert_not_called()


def test_import_targets_separate_table(tmp_path, monkeypatch):
    path = write_history(tmp_path, [observation()])
    compose = Mock()
    monkeypatch.setattr(importer, "compose", compose)

    importer.main(
        [
            "--input",
            str(path),
            "--experiment-id",
            "test_365d",
            "--training-window-days",
            "365",
        ]
    )

    sql_calls = [call for call in compose.call_args_list if "input_text" in call.kwargs]
    assert len(sql_calls) == 1
    sql = sql_calls[0].kwargs["input_text"]
    assert "INSERT INTO monitoring.ai_prediction_history" in sql
    assert "'test_365d', 365" in sql
    assert "PRIMARY KEY (experiment_id, run_id, sim_time)" in sql
    assert "Experiment already uses a different training window" in sql
    assert "monitoring.policy_history" not in sql
    assert "retrain_cpu_seconds" not in sql


@pytest.mark.parametrize(
    "column,value",
    [
        (0, "2015-11-01T01:00:00"),
        (1, ""),
        (3, -1),
        (4, -1),
        (5, "nan"),
        (6, "inf"),
    ],
)
def test_invalid_csv_stops_before_docker(tmp_path, monkeypatch, column, value):
    row = observation()
    row[column] = value
    path = write_history(tmp_path, [row])
    compose = Mock()
    monkeypatch.setattr(importer, "compose", compose)

    with pytest.raises(SystemExit) as error:
        importer.main(
            [
                "--input",
                str(path),
                "--experiment-id",
                "test_90d",
                "--training-window-days",
                "90",
            ]
        )

    assert error.value.code == 2
    compose.assert_not_called()


def test_duplicate_time_is_rejected(tmp_path):
    row = observation()
    with pytest.raises(ValueError, match="Duplicate"):
        importer.validate_history(write_history(tmp_path, [row, row]))


def test_metadata_change_is_rejected(tmp_path):
    first = observation()
    second = first.copy()
    second[0] = "2015-11-01T02:00:00Z"
    second[2] = "No update"

    with pytest.raises(ValueError, match="metadata"):
        importer.validate_history(write_history(tmp_path, [first, second]))


def test_no_labels_requires_empty_errors(tmp_path):
    row = observation()
    row[4:] = [0, "", ""]
    assert importer.validate_history(write_history(tmp_path, [row])) == (1, 1)


def test_empty_history_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Empty"):
        importer.validate_history(write_history(tmp_path, []))
