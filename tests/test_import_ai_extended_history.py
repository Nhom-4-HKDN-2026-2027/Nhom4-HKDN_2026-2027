from unittest.mock import Mock

import pytest

from scripts import import_ai_extended_history as importer


def arguments(source, *extra):
    return [
        "--input",
        str(source),
        "--experiment-id",
        "nov2015_ai_rc2_90d",
        "--training-window-days",
        "90",
        *extra,
    ]


def prepare(tmp_path, monkeypatch):
    source = tmp_path / "extended.csv"
    source.write_text("fixture", encoding="utf-8")
    compose = Mock()
    validator = Mock(return_value=(8640, 12))
    monkeypatch.setattr(importer, "compose", compose)
    monkeypatch.setattr(importer, "validate_extended_history", validator)
    return source, compose, validator


def test_dry_run_validates_without_docker(tmp_path, monkeypatch):
    source, compose, validator = prepare(tmp_path, monkeypatch)

    importer.main(arguments(source, "--dry-run"))

    validator.assert_called_once_with(
        source.resolve(),
        experiment_id="nov2015_ai_rc2_90d",
        training_window_days=90,
    )
    compose.assert_not_called()


def test_invalid_history_stops_before_docker(tmp_path, monkeypatch):
    source, compose, validator = prepare(tmp_path, monkeypatch)
    validator.side_effect = ValueError("CPU accounting invalid")

    with pytest.raises(SystemExit) as error:
        importer.main(arguments(source))

    assert error.value.code == 2
    compose.assert_not_called()


def test_import_copies_file_and_targets_extended_table(tmp_path, monkeypatch):
    source, compose, _ = prepare(tmp_path, monkeypatch)

    importer.main(arguments(source))

    copy_calls = [call for call in compose.call_args_list if call.args and call.args[0] == "cp"]
    assert len(copy_calls) == 1
    assert copy_calls[0].args[1] == str(source.resolve())

    sql_calls = [call for call in compose.call_args_list if "input_text" in call.kwargs]
    assert len(sql_calls) == 1
    sql = sql_calls[0].kwargs["input_text"]
    assert "INSERT INTO monitoring.ai_extended_history" in sql
    assert "monitoring.policy_history" not in sql
    assert "monitoring.ai_prediction_history" not in sql
    assert "candidate_evaluation_cpu_seconds" in sql
    assert "update_attempt_cpu_seconds" in sql
    assert "drift_events" in sql

    remote_path = copy_calls[0].args[2].removeprefix("postgres:")
    assert f"FROM '{remote_path}'" in sql
    assert compose.call_args.args == ("exec", "-T", "postgres", "rm", "-f", remote_path)


def test_sql_has_transaction_and_metadata_guard():
    sql = importer.build_sql("/tmp/test_extended.csv")

    assert "BEGIN;" in sql and "COMMIT;" in sql
    assert "PRIMARY KEY (experiment_id, run_id, sim_time)" in sql
    assert "saved.training_window_days <> incoming.training_window_days" in sql
    assert "saved.execution_id <> incoming.execution_id" in sql
    assert "RAISE EXCEPTION" in sql


@pytest.mark.parametrize("experiment_id", ["", "bad id", "x'; DROP TABLE x;--"])
def test_invalid_experiment_stops_before_docker(tmp_path, monkeypatch, experiment_id):
    source, compose, validator = prepare(tmp_path, monkeypatch)
    args = arguments(source)
    args[args.index("--experiment-id") + 1] = experiment_id

    with pytest.raises(SystemExit) as error:
        importer.main(args)

    assert error.value.code == 2
    validator.assert_not_called()
    compose.assert_not_called()
