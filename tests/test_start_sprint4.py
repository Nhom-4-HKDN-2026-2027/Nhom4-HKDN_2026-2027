"""Ensure the opt-in Sprint 4 layer leaves the shared launcher unchanged."""

from unittest.mock import patch

import pytest

from scripts.import_sprint4_quarters import load
from scripts.start_sprint4 import SERVICES, command, compose_prefix, main
from scripts.start_stack import build_compose_command


@pytest.mark.parametrize(
    "action,flags", [("up", ["up", "-d", "--wait"]), ("status", ["ps", "-a"]), ("stop", ["stop"])]
)
def test_overlay(action, flags):
    base = build_compose_command(action="up", with_history_dashboards=True)
    assert command(action, "team_test") == base[:-2] + [
        "-f",
        "docker-compose.sprint4.yml",
        "-p",
        "team_test",
        *flags,
        *SERVICES,
    ]
    assert build_compose_command(action="up") == [
        "docker",
        "compose",
        "-f",
        "docker-compose.yml",
        "up",
        "-d",
    ]


@pytest.mark.parametrize("name", [None, "", "-p", "two projects", "../bad"])
def test_invalid_project(monkeypatch, name):
    monkeypatch.delenv("COMPOSE_PROJECT_NAME", raising=False)
    with pytest.raises(ValueError):
        compose_prefix(name)


def test_import_uses_same_project(monkeypatch):
    monkeypatch.setenv("COMPOSE_PROJECT_NAME", "team-check")
    with patch("scripts.import_sprint4_quarters.subprocess.run") as run:
        load({}, "test")
    cmd = run.call_args.args[0]
    assert cmd[: cmd.index("exec")] == compose_prefix("team-check")
    assert b"ALTER ROLE" not in run.call_args.kwargs["input"]


def test_explicit_project_overrides_env(monkeypatch, capsys):
    monkeypatch.setenv("COMPOSE_PROJECT_NAME", "other")
    main(["--dry-run", "--project", "team-review"])
    text = capsys.readouterr().out
    assert "-p team-review up" in text and "other" not in text
