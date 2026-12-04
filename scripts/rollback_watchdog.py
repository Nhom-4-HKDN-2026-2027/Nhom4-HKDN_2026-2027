# CLI entrypoint mỏng cho Rollback Watchdog (gọi thư viện watchdog/).

import argparse
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mlflow  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402

from scripts.rollback_champion import DEFAULT_COOLDOWN_MINUTES, DEFAULT_PREVIOUS_ALIAS  # noqa: E402
from watchdog import (  # noqa: E402
    FastPathConfig,
    SlowPathConfig,
    WatchdogContext,
    WatchdogDecision,
    load_dataframe,
    load_smoke_payloads,
    run_fast_path_check,
    run_slow_path_check,
    run_smoke_check,
)


def build_parser() -> argparse.ArgumentParser:
    # Khởi tạo CLI parser gọn (các tham số nâng cao nạp qua biến môi trường).
    fast_defaults = FastPathConfig.from_env()
    slow_defaults = SlowPathConfig.from_env()

    parser = argparse.ArgumentParser(
        description=(
            "CLI chạy Rollback Watchdog 2 tốc độ (Smoke Test, Fast Path Prometheus, "
            "Slow Path Rolling 24h + 72h Bake Window)."
        )
    )
    parser.add_argument("--mode", choices=("smoke", "fast", "slow", "all"), default="fast")
    parser.add_argument("--model-name", default=os.getenv("MODEL_NAME", "pm25_forecasting"))
    parser.add_argument("--alias", default=os.getenv("MODEL_ALIAS", "champion"))
    parser.add_argument(
        "--previous-alias", default=os.getenv("PREVIOUS_MODEL_ALIAS", DEFAULT_PREVIOUS_ALIAS)
    )
    parser.add_argument("--serving-url", default=os.getenv("SERVING_URL", "http://localhost:8000"))
    parser.add_argument(
        "--prometheus-url", default=os.getenv("PROMETHEUS_URL", "http://localhost:9090")
    )

    # Tham số Smoke & Fast Path (tên metric PromQL nạp từ PROM_METRIC_* env)
    parser.add_argument(
        "--smoke-data",
        type=Path,
        default=REPO_ROOT / "data" / "sample" / "beijing_multisite_features.csv",
    )
    parser.add_argument("--smoke-samples", type=int, default=fast_defaults.smoke_max_samples)
    parser.add_argument("--window", default=fast_defaults.window)
    parser.add_argument("--min-requests", type=int, default=fast_defaults.min_requests)
    parser.add_argument(
        "--consecutive-breaches", type=int, default=fast_defaults.consecutive_breaches
    )
    parser.add_argument("--poll-interval", type=int, default=fast_defaults.poll_interval_sec)
    parser.add_argument("--p95-ms", type=float, default=fast_defaults.p95_latency_ms)
    parser.add_argument("--error-5xx-pct", type=float, default=fast_defaults.error_5xx_rate_pct)
    parser.add_argument("--invalid-pct", type=float, default=fast_defaults.invalid_output_rate_pct)
    parser.add_argument("--prom-selector", default=fast_defaults.metric_selector)

    # Tham số Slow Path & Bake Window
    parser.add_argument("--slow-data", type=Path, default=None)
    parser.add_argument("--dynamic-thresholds", action="store_true")
    parser.add_argument("--bake-window-hours", type=float, default=slow_defaults.bake_window_hours)
    parser.add_argument("--promoted-at", default=None)

    # Điều khiển vòng chạy & Guardrails
    run_group = parser.add_mutually_exclusive_group()
    run_group.add_argument("--once", action="store_true")
    run_group.add_argument("--loop", action="store_true")
    parser.add_argument("--max-cycles", type=int, default=None)
    parser.add_argument(
        "--cooldown-minutes",
        type=int,
        default=int(os.getenv("ROLLBACK_COOLDOWN_MINUTES", str(DEFAULT_COOLDOWN_MINUTES))),
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-reload", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    # Entrypoint CLI.
    load_dotenv(REPO_ROOT / ".env")
    args = build_parser().parse_args(argv)

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    fast_cfg = FastPathConfig.from_env()
    fast_cfg.smoke_max_samples = args.smoke_samples
    fast_cfg.window = args.window
    fast_cfg.min_requests = args.min_requests
    fast_cfg.consecutive_breaches = args.consecutive_breaches
    fast_cfg.poll_interval_sec = args.poll_interval
    fast_cfg.p95_latency_ms = args.p95_ms
    fast_cfg.error_5xx_rate_pct = args.error_5xx_pct
    fast_cfg.invalid_output_rate_pct = args.invalid_pct
    fast_cfg.metric_selector = args.prom_selector

    slow_cfg = SlowPathConfig.from_env()
    slow_cfg.dynamic_thresholds = args.dynamic_thresholds
    slow_cfg.bake_window_hours = args.bake_window_hours

    ctx = WatchdogContext(
        model_name=args.model_name,
        alias=args.alias,
        previous_alias=args.previous_alias,
        serving_url=args.serving_url,
        prometheus_url=args.prometheus_url,
        trigger_reload=not args.no_reload,
        cooldown_minutes=args.cooldown_minutes,
        force=args.force,
        dry_run=args.dry_run,
        admin_token=os.getenv("ADMIN_API_TOKEN"),
    )

    fast_streak = 0
    cycle = 0
    decisions: list[WatchdogDecision] = []

    while True:
        cycle += 1
        decisions = []

        if args.mode in ("smoke", "all"):
            payloads = load_smoke_payloads(args.smoke_data, max_samples=fast_cfg.smoke_max_samples)
            decisions.append(run_smoke_check(client, ctx, payloads, fast_cfg))

        if args.mode in ("fast", "all"):
            fast_decision, fast_streak = run_fast_path_check(
                client, ctx, fast_cfg, current_streak=fast_streak
            )
            decisions.append(fast_decision)

        if args.mode in ("slow", "all"):
            if args.slow_data is None:
                print("[!] Chế độ slow yêu cầu truyền --slow-data <path_csv_or_parquet>.")
                return 1
            decisions.append(
                run_slow_path_check(
                    client,
                    ctx,
                    load_dataframe(args.slow_data),
                    slow_cfg,
                    promoted_at_override=args.promoted_at,
                )
            )

        if not args.loop or (args.max_cycles is not None and cycle >= args.max_cycles):
            break
        time.sleep(max(1, fast_cfg.poll_interval_sec))

    bad_actions = {"ESCALATE_P1", "COOLDOWN_BLOCKED", "ERROR"}
    return 1 if any(d.action in bad_actions for d in decisions) else 0


if __name__ == "__main__":
    sys.exit(main())
