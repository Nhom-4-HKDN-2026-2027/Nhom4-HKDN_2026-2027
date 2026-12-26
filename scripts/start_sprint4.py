"""Start the monitoring subset using the shared launcher from #95."""

import argparse
import os
import re
import subprocess

from scripts.start_stack import REPO_ROOT, build_compose_command

SERVICES = ["postgres", "otel-collector", "prometheus", "grafana"]


def compose_prefix(project=None):
    name = project or os.getenv("COMPOSE_PROJECT_NAME")
    if not name or not re.fullmatch("[a-z0-9][a-z0-9_-]*", name):
        raise ValueError("Set --project or COMPOSE_PROJECT_NAME to a valid Compose project name")
    cmd = build_compose_command(action="up", with_history_dashboards=True)
    return [*cmd[: cmd.index("up")], "-f", "docker-compose.sprint4.yml", "-p", name]


def command(action, project=None):
    args = {"up": ["up", "-d", "--wait"], "status": ["ps", "-a"], "stop": ["stop"]}
    return [*compose_prefix(project), *args[action], *SERVICES]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("up", "status", "stop"), nargs="?", default="up")
    parser.add_argument("--project")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        cmd = command(args.action, args.project)
    except ValueError as exc:
        parser.error(str(exc))
    if args.dry_run:
        print("[DRY-RUN]", *cmd)
    else:
        subprocess.run(cmd, cwd=REPO_ROOT, check=True)


if __name__ == "__main__":
    main()
