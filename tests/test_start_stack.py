"""Unit tests for the draft scripts/start_stack.py launcher."""

import subprocess

import pytest

from scripts.start_stack import (
    build_compose_command,
    ensure_env_file,
    main,
    parse_env_file,
)


def test_build_compose_command_variants():
    assert build_compose_command(action="up") == [
        "docker",
        "compose",
        "-f",
        "docker-compose.yml",
        "up",
        "-d",
    ]
    assert build_compose_command(action="up", with_history_dashboards=True, build=True) == [
        "docker",
        "compose",
        "-f",
        "docker-compose.yml",
        "-f",
        "docker-compose.dashboard-history.yml",
        "up",
        "-d",
        "--build",
    ]
    assert build_compose_command(action="status") == [
        "docker",
        "compose",
        "-f",
        "docker-compose.yml",
        "ps",
        "-a",
    ]
    assert build_compose_command(action="down") == [
        "docker",
        "compose",
        "-f",
        "docker-compose.yml",
        "down",
    ]


def test_ensure_env_file_never_overwrites_existing(tmp_path):
    example = tmp_path / ".env.example"
    example.write_text("KEY=example\n", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="--init-env"):
        ensure_env_file(tmp_path, init_env=False)

    created = ensure_env_file(tmp_path, init_env=True)
    assert created.read_text(encoding="utf-8") == "KEY=example\n"

    created.write_text("KEY=custom\n", encoding="utf-8")
    ensure_env_file(tmp_path, init_env=True)
    assert created.read_text(encoding="utf-8") == "KEY=custom\n"


def test_parse_env_file_handles_comments_and_quotes(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        '# comment\n\nMODEL_NAME="pm25_forecasting"\nMINIO_ENDPOINT=http://localhost:9000\n',
        encoding="utf-8",
    )
    assert parse_env_file(env_file) == {
        "MODEL_NAME": "pm25_forecasting",
        "MINIO_ENDPOINT": "http://localhost:9000",
    }


def test_main_dry_run_does_not_invoke_runner(tmp_path, capsys):
    called = False

    def fake_runner(*args, **kwargs):  # noqa: ANN002, ANN003
        nonlocal called
        called = True
        return subprocess.CompletedProcess(args=args, returncode=0)

    rc = main(
        ["--dry-run", "--with-history-dashboards", "--ingest-historical"],
        repo_root=tmp_path,
        runner=fake_runner,
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert not called
    assert "docker-compose.dashboard-history.yml" in out
    assert "ingest.historical_datasets" in out


def test_main_up_waits_for_health_and_runs_optional_ingest(tmp_path):
    (tmp_path / ".env").write_text("MINIO_ENDPOINT=http://localhost:9000\n", encoding="utf-8")
    calls: list[list[str]] = []

    def fake_runner(cmd, **kwargs):  # noqa: ANN001, ANN003
        calls.append(cmd)
        return subprocess.CompletedProcess(args=cmd, returncode=0)

    rc = main(
        ["--ingest-historical", "--wait-timeout", "5"],
        repo_root=tmp_path,
        runner=fake_runner,
        probe_fn=lambda _url: True,
    )
    assert rc == 0
    assert calls[0] == ["docker", "compose", "-f", "docker-compose.yml", "up", "-d"]
    assert calls[1][1:] == ["-m", "ingest.historical_datasets", "--all"]
