from unittest.mock import Mock

import pytest

from scripts import import_policy_history as importer


@pytest.mark.parametrize("experiment_id", ["beijing_dev_90d", "beijing_dev_365d"])
def test_import_uses_selected_experiment(tmp_path, monkeypatch, experiment_id):
    source = tmp_path / "history.csv"
    source.write_text(
        "sim_time,policy,delay_hours,matched,mae,rmse,"
        "retrain_cpu_seconds,training_attempts,accepted_updates\n"
        "2015-11-01T01:00:00Z,Weekly,0,2,1.0,2.0,0.5,1,0\n",
        encoding="utf-8",
    )

    compose = Mock()
    monkeypatch.setattr(importer, "compose", compose)
    monkeypatch.setattr(importer, "load_dotenv", Mock())
    monkeypatch.setenv("REPLAY_DB_PASSWORD", "test-password")
    monkeypatch.setattr(
        "sys.argv",
        [
            "import_policy_history",
            "--input",
            str(source),
            "--experiment-id",
            experiment_id,
        ],
    )

    importer.main()

    sql = compose.call_args.kwargs["input_text"]
    assert f"SET DEFAULT '{experiment_id}'" in sql
    assert f"WHERE experiment_id = '{experiment_id}'" in sql
    assert "__IMPORT_EXPERIMENT_ID__" not in sql
    assert "DROP TABLE" not in sql
    assert "TRUNCATE" not in sql
    assert "DELETE FROM" not in sql


@pytest.mark.parametrize("experiment_id", ["", "bad id", "x'; DROP TABLE x;--"])
def test_invalid_experiment_stops_before_docker(monkeypatch, experiment_id):
    compose = Mock()
    monkeypatch.setattr(importer, "compose", compose)
    monkeypatch.setattr(
        "sys.argv",
        ["import_policy_history", "--experiment-id", experiment_id],
    )

    with pytest.raises(SystemExit) as error:
        importer.main()

    assert error.value.code == 2
    compose.assert_not_called()


def test_invalid_csv_stops_before_docker(tmp_path, monkeypatch):
    source = tmp_path / "invalid.csv"
    source.write_text("wrong,header\n1,2\n", encoding="utf-8")
    compose = Mock()
    monkeypatch.setattr(importer, "compose", compose)
    monkeypatch.setattr(
        "sys.argv",
        [
            "import_policy_history",
            "--input",
            str(source),
            "--experiment-id",
            "invalid_csv_test",
        ],
    )

    with pytest.raises(SystemExit) as error:
        importer.main()

    assert error.value.code == 2
    compose.assert_not_called()
