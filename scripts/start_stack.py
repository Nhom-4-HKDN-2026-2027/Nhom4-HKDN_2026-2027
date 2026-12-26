"""Draft one-command startup script for the full local stack (Sprint 5 follow-up).

Examples:
    python scripts/start_stack.py
    python scripts/start_stack.py --init-env --with-history-dashboards
    python scripts/start_stack.py --ingest-historical
    python scripts/start_stack.py --dry-run
    python scripts/start_stack.py --status
    python scripts/start_stack.py --down
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_COMPOSE_FILE = "docker-compose.yml"
HISTORY_COMPOSE_FILE = "docker-compose.dashboard-history.yml"

SERVICE_HEALTH_CHECKS: list[tuple[str, str]] = [
    ("MinIO", "http://localhost:9000/minio/health/live"),
    ("MLflow", "http://localhost:5000/health"),
    ("Serving API", "http://localhost:8000/health"),
    ("Prometheus", "http://localhost:9090/-/ready"),
    ("Grafana", "http://localhost:3000/api/health"),
]

SERVICE_ENDPOINTS: list[tuple[str, str]] = [
    ("MinIO Console", "http://localhost:9001"),
    ("MinIO S3 API", "http://localhost:9000"),
    ("MLflow UI", "http://localhost:5000"),
    ("Serving API", "http://localhost:8000/health"),
    ("Prometheus", "http://localhost:9090"),
    ("Grafana", "http://localhost:3000"),
    ("Redpanda (Kafka)", "localhost:19092"),
]


def build_compose_command(
    *,
    action: str,
    with_history_dashboards: bool = False,
    build: bool = False,
) -> list[str]:
    """Build the docker compose command list for start/status/down actions."""
    cmd = ["docker", "compose", "-f", BASE_COMPOSE_FILE]
    if with_history_dashboards:
        cmd.extend(["-f", HISTORY_COMPOSE_FILE])

    if action == "up":
        cmd.extend(["up", "-d"])
        if build:
            cmd.append("--build")
    elif action == "status":
        cmd.extend(["ps", "-a"])
    elif action == "down":
        cmd.append("down")
    else:
        raise ValueError(f"Unsupported action: {action}")
    return cmd


def ensure_env_file(repo_root: Path, *, init_env: bool) -> Path:
    """Verify .env exists; copy from .env.example only when --init-env is requested."""
    env_path = repo_root / ".env"
    example_path = repo_root / ".env.example"
    if env_path.exists():
        return env_path
    if init_env:
        if not example_path.exists():
            raise FileNotFoundError(f"Missing template file: {example_path}")
        shutil.copyfile(example_path, env_path)
        print(f"[*] Created {env_path.name} from {example_path.name} (review credentials locally).")
        return env_path
    raise FileNotFoundError(
        "Missing .env file. Create one from .env.example or re-run with --init-env."
    )


def parse_env_file(env_path: Path) -> dict[str, str]:
    """Parse simple KEY=VALUE lines from .env without printing secret values."""
    values: dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        cleaned = value.strip()
        if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {"'", '"'}:
            cleaned = cleaned[1:-1]
        values[key.strip()] = cleaned
    return values


def _default_probe(url: str, timeout: float = 3.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return 200 <= getattr(resp, "status", 200) < 400
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def wait_for_services(
    *,
    timeout_seconds: int = 120,
    interval_seconds: float = 3.0,
    probe_fn: Callable[[str], bool] = _default_probe,
) -> dict[str, bool]:
    """Poll local service health URLs until all respond healthy or timeout expires."""
    deadline = time.monotonic() + timeout_seconds
    results = {name: False for name, _ in SERVICE_HEALTH_CHECKS}

    while True:
        for name, url in SERVICE_HEALTH_CHECKS:
            if not results[name]:
                results[name] = probe_fn(url)
        if all(results.values()) or time.monotonic() >= deadline:
            return results
        time.sleep(interval_seconds)


def print_endpoints() -> None:
    """Print local endpoints for the running stack."""
    print("\nLocal stack endpoints:")
    for name, url in SERVICE_ENDPOINTS:
        print(f"  - {name:<18} {url}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Draft one-command launcher for the Nhom4 Docker Compose stack."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true", help="Show container status (compose ps -a)")
    mode.add_argument(
        "--down", action="store_true", help="Stop containers without removing volumes"
    )

    parser.add_argument(
        "--init-env",
        action="store_true",
        help="Copy .env.example to .env if .env does not exist yet (never overwrites existing .env)",
    )
    parser.add_argument(
        "--with-history-dashboards",
        action="store_true",
        help="Include docker-compose.dashboard-history.yml overlay for Sprint 3 Grafana dashboards",
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="Rebuild Docker images before starting containers",
    )
    parser.add_argument(
        "--ingest-historical",
        action="store_true",
        help="Run 'python -m ingest.historical_datasets --all' after services start",
    )
    parser.add_argument(
        "--skip-wait",
        action="store_true",
        help="Do not wait for HTTP health checks after 'docker compose up -d'",
    )
    parser.add_argument(
        "--wait-timeout",
        type=int,
        default=120,
        help="Maximum seconds to wait for HTTP health checks (default: 120)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned commands without executing Docker or ingestion",
    )
    return parser


def main(
    argv: list[str] | None = None,
    *,
    repo_root: Path = REPO_ROOT,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    probe_fn: Callable[[str], bool] = _default_probe,
) -> int:
    args = build_parser().parse_args(argv)
    action = "status" if args.status else "down" if args.down else "up"
    compose_cmd = build_compose_command(
        action=action,
        with_history_dashboards=args.with_history_dashboards,
        build=args.build,
    )

    if args.dry_run:
        print("[DRY-RUN]", " ".join(compose_cmd))
        if action == "up" and args.ingest_historical:
            print("[DRY-RUN]", sys.executable, "-m", "ingest.historical_datasets", "--all")
        return 0

    if action == "up":
        try:
            env_path = ensure_env_file(repo_root, init_env=args.init_env)
        except FileNotFoundError as exc:
            print(f"[!] {exc}", file=sys.stderr)
            return 1
    else:
        env_path = repo_root / ".env"

    completed = runner(compose_cmd, cwd=repo_root, check=False)
    if completed.returncode != 0:
        print(
            "[!] Docker Compose command failed. Ensure Docker Desktop is running.",
            file=sys.stderr,
        )
        return completed.returncode or 1

    if action != "up":
        return 0

    if not args.skip_wait:
        print(f"[*] Waiting up to {args.wait_timeout}s for service health checks...")
        results = wait_for_services(timeout_seconds=args.wait_timeout, probe_fn=probe_fn)
        for name, healthy in results.items():
            state = "OK" if healthy else "TIMEOUT"
            print(f"  - {name:<14} {state}")
        if not all(results.values()):
            print(
                "[!] One or more services did not respond healthy in time. "
                "Check 'python scripts/start_stack.py --status' or 'docker compose logs'.",
                file=sys.stderr,
            )
            return 1

    if args.ingest_historical:
        import os

        merged_env = {**os.environ, **parse_env_file(env_path)}
        ingest_cmd = [sys.executable, "-m", "ingest.historical_datasets", "--all"]
        print("[*] Running historical dataset ingestion into local MinIO...")
        ingest_res = runner(ingest_cmd, cwd=repo_root, env=merged_env, check=False)
        if ingest_res.returncode != 0:
            print("[!] Historical dataset ingestion failed.", file=sys.stderr)
            return ingest_res.returncode or 1

    print_endpoints()
    return 0


if __name__ == "__main__":
    sys.exit(main())
