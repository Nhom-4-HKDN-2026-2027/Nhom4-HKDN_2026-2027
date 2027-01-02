"""Demo chạy Rollback Watchdog (Slow Path) trực tiếp trên Beijing Replay của Tường.

Chứng minh 2 kịch bản trên MLflow thật:
1. Model tốt (Control): không bị rollback nhầm trong 72h đầu.
2. Model tệ (bơm lỗi bias/suy thoái): Watchdog tự phát hiện & rollback về @previous_champion
   cho cả 3 mức độ trễ nhãn (0h, 24h, 72h), ghi rõ số giờ từ lúc lỗi đến lúc rollback.
"""

import argparse
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from dotenv import load_dotenv
from mlflow.tracking import MlflowClient

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ingest.replay_simulator import (  # noqa: E402
    join_predictions_with_available_labels,
    read_available_batches,
)
from watchdog import SlowPathConfig, WatchdogContext, run_slow_path_check  # noqa: E402
from watchdog.models import TAG_PROMOTED_AT  # noqa: E402


class _DemoLinearModel(mlflow.pyfunc.PythonModel):
    """Model nhẹ dùng để đăng ký version tốt/tệ lên MLflow phục vụ demo rollback."""

    def __init__(self, bias: float = 0.0):
        self.bias = float(bias)

    def predict(self, context, model_input, params=None):
        df = pd.DataFrame(model_input)
        base = pd.to_numeric(df["pm25_ug_m3"], errors="coerce").fillna(0.0)
        return (base + self.bias).clip(lower=0.0).to_numpy(dtype=float)


def _ensure_demo_versions(
    client: MlflowClient,
    model_name: str,
    deploy_time_iso: str,
    bad_bias: float,
) -> tuple[str, str]:
    """Tạo/chuẩn bị v_good (@previous_champion) và v_bad (@champion) trên MLflow."""
    mlflow.set_experiment(f"{model_name}_exp")
    versions = sorted(
        client.search_model_versions(f"name='{model_name}'"),
        key=lambda mv: int(mv.version),
    )

    if len(versions) < 2:
        for label, bias, mae, rmse in (
            ("good_baseline", 0.0, 9.02, 17.39),
            ("bad_candidate", bad_bias, 28.5, 42.0),
        ):
            with mlflow.start_run(run_name=f"replay-demo-{label}"):
                mlflow.log_metrics(
                    {
                        "mae": mae,
                        "rmse": rmse,
                        "persistence_mae": 10.5,
                        "persistence_rmse": 19.5,
                    }
                )
                info = mlflow.pyfunc.log_model(
                    name="model",
                    python_model=_DemoLinearModel(bias=bias),
                )
                mlflow.register_model(info.model_uri, model_name)

        versions = sorted(
            client.search_model_versions(f"name='{model_name}'"),
            key=lambda mv: int(mv.version),
        )

    v_good = str(versions[0].version)
    v_bad = str(versions[-1].version)

    # Đặt lại trạng thái sạch trước mỗi lượt mô phỏng:
    # @previous_champion = v_good, @champion = v_bad (với promoted_at = deploy_time_iso)
    client.set_registered_model_alias(model_name, "previous_champion", v_good)
    client.set_registered_model_alias(model_name, "champion", v_bad)
    client.set_model_version_tag(model_name, v_bad, TAG_PROMOTED_AT, deploy_time_iso)
    try:
        client.delete_model_version_tag(model_name, v_bad, "rollback_rejected")
    except Exception:
        pass
    return v_good, v_bad


def _build_predictions(
    batches_path: Path,
    deploy_ts: pd.Timestamp,
    bias: float,
    scale: float,
) -> pd.DataFrame:
    """Sinh bảng dự báo 1h-ahead từ hourly_batches của Tường kể từ deploy_ts."""
    obs = read_available_batches(batches_path)
    obs["event_time"] = pd.to_datetime(obs["event_time"], utc=True)
    obs = obs.loc[obs["event_time"] >= deploy_ts].copy()
    obs = obs.dropna(subset=["pm25_ug_m3"]).reset_index(drop=True)
    return pd.DataFrame(
        {
            "station_id": obs["station_id"],
            "event_time": obs["event_time"],
            "target_time": obs["event_time"] + pd.Timedelta(hours=1),
            "y_pred_persistence": obs["pm25_ug_m3"].astype(float),
            "predicted_pm25_ug_m3": (obs["pm25_ug_m3"].astype(float) * scale + bias).clip(
                lower=0.0
            ),
        }
    )


def run_replay_scenario(
    client: MlflowClient,
    model_name: str,
    replay_dir: Path,
    deploy_ts: pd.Timestamp,
    delay_hours: int,
    *,
    scenario_name: str,
    bias: float,
    scale: float = 1.0,
    max_hours: int = 120,
    trigger_reload: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Chạy Watchdog Slow Path theo từng giờ mô phỏng của Tường và đo số giờ rollback."""
    batches_path = replay_dir / "hourly_batches.parquet"
    labels_path = replay_dir / "delayed_labels.parquet"
    if not batches_path.exists() or not labels_path.exists():
        raise FileNotFoundError(f"Thiếu file replay trong {replay_dir}")

    v_good, v_bad = _ensure_demo_versions(
        client, model_name, deploy_ts.isoformat(), bad_bias=max(bias, 25.0)
    )
    preds = _build_predictions(batches_path, deploy_ts, bias=bias, scale=scale)
    slow_cfg = SlowPathConfig.from_env()

    with tempfile.TemporaryDirectory(prefix=f"watchdog-replay-{delay_hours}h-") as tmp_dir:
        tmp_path = Path(tmp_dir)
        ctx = WatchdogContext(
            model_name=model_name,
            alias="champion",
            previous_alias="previous_champion",
            trigger_reload=trigger_reload,
            cooldown_minutes=0,
            dry_run=dry_run,
            watchdog_audit_file=tmp_path / "watchdog_audit.jsonl",
            rollback_audit_file=tmp_path / "rollback_audit.jsonl",
            drift_event_file=tmp_path / "drift_events.jsonl",
        )

        for hour in range(1, max_hours + 1):
            as_of = deploy_ts + pd.Timedelta(hours=hour)
            preds_so_far = preds.loc[preds["event_time"] <= as_of]
            scored = join_predictions_with_available_labels(
                preds_so_far,
                labels_path,
                as_of_utc=as_of,
            )
            if scored.empty:
                continue

            watchdog_df = scored.rename(
                columns={
                    "actual_pm25_ug_m3": "actual",
                    "predicted_pm25_ug_m3": "prediction",
                }
            )
            decision = run_slow_path_check(
                client=client,
                ctx=ctx,
                df=watchdog_df,
                slow_config=slow_cfg,
                promoted_at_override=deploy_ts,
                now=as_of.to_pydatetime(),
            )
            if decision.action != "NO_ACTION":
                champ_after = client.get_model_version_by_alias(model_name, "champion")
                bad_ver_obj = client.get_model_version(model_name, v_bad)
                return {
                    "scenario": scenario_name,
                    "delay_hours": delay_hours,
                    "deploy_time": deploy_ts.strftime("%Y-%m-%d %H:%MZ"),
                    "rollback_time": as_of.strftime("%Y-%m-%d %H:%MZ"),
                    "hours_to_rollback": hour,
                    "breach_event_time": decision.details.get("breach_event_time"),
                    "hours_since_promotion_event": decision.details.get("hours_since_promotion"),
                    "action": decision.action,
                    "champion_before": v_bad,
                    "champion_after": str(champ_after.version),
                    "bad_rejected_tag": (bad_ver_obj.tags or {}).get("rollback_rejected", "false"),
                    "reason": decision.reason,
                }

    champ_after = client.get_model_version_by_alias(model_name, "champion")
    return {
        "scenario": scenario_name,
        "delay_hours": delay_hours,
        "deploy_time": deploy_ts.strftime("%Y-%m-%d %H:%MZ"),
        "rollback_time": "N/A",
        "hours_to_rollback": None,
        "breach_event_time": None,
        "hours_since_promotion_event": None,
        "action": "NO_ACTION",
        "champion_before": v_bad,
        "champion_after": str(champ_after.version),
        "bad_rejected_tag": "false",
        "reason": f"Không vi phạm trong {max_hours}h mô phỏng.",
    }


def main() -> int:
    load_dotenv(REPO_ROOT / ".env")
    parser = argparse.ArgumentParser(
        description="Demo chạy Rollback Watchdog trên dữ liệu Beijing Replay (0h / 24h / 72h)."
    )
    parser.add_argument(
        "--replay-root",
        type=Path,
        default=REPO_ROOT / "data" / "raw" / "replay",
    )
    parser.add_argument("--prefix", default="beijing_2016_feb_delay")
    parser.add_argument("--deploy-time", default="2016-02-01T00:00:00Z")
    parser.add_argument("--bad-bias", type=float, default=25.0)
    parser.add_argument("--model-name", default="pm25_forecasting_replay_demo")
    parser.add_argument("--max-hours", type=int, default=120)
    parser.add_argument("--trigger-reload", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    deploy_ts = pd.Timestamp(args.deploy_time).tz_convert("UTC")

    results: list[dict[str, Any]] = []

    # Kịch bản A: Model tốt (Control, delay 0h / 24h / 72h) -> Không được rollback nhầm
    # Dùng max_hours = delay + 72 để bao phủ trọn vẹn Bake Window 72h sau khi nhãn bắt đầu mở khóa.
    for delay in (0, 24, 72):
        results.append(
            run_replay_scenario(
                client,
                args.model_name,
                args.replay_root / f"{args.prefix}{delay}h",
                deploy_ts,
                delay_hours=delay,
                scenario_name="Control (Model tốt)",
                bias=0.0,
                max_hours=delay + 72,
                trigger_reload=args.trigger_reload,
                dry_run=args.dry_run,
            )
        )

    # Kịch bản B: Model tệ (+bad_bias µg/m³) trên cả 3 mức delay 0h, 24h, 72h
    for delay in (0, 24, 72):
        results.append(
            run_replay_scenario(
                client,
                args.model_name,
                args.replay_root / f"{args.prefix}{delay}h",
                deploy_ts,
                delay_hours=delay,
                scenario_name=f"Model tệ (+{args.bad_bias:.0f} µg/m³)",
                bias=args.bad_bias,
                max_hours=args.max_hours,
                trigger_reload=args.trigger_reload,
                dry_run=args.dry_run,
            )
        )

    print("\n" + "=" * 110)
    print("KẾT QUẢ CHẠY WATCHDOG TRÊN BEIJING REPLAY (0h / 24h / 72h)")
    print("=" * 110)
    header = (
        f"{'Kịch bản':<24} | {'Delay':>5} | {'Action':<10} | "
        f"{'Số giờ -> Rollback':>18} | {'Bake elapsed':>12} | {'Champion':>10} | {'Rejected':>8}"
    )
    print(header)
    print("-" * 110)
    for r in results:
        hrs = f"{r['hours_to_rollback']}h" if r["hours_to_rollback"] is not None else "N/A"
        bake = (
            f"{r['hours_since_promotion_event']}h"
            if r["hours_since_promotion_event"] is not None
            else "N/A"
        )
        champ_str = f"v{r['champion_before']}->v{r['champion_after']}"
        print(
            f"{r['scenario']:<24} | {r['delay_hours']:>4}h | {r['action']:<10} | "
            f"{hrs:>18} | {bake:>12} | {champ_str:>10} | {r['bad_rejected_tag']:>8}"
        )
    print("=" * 110)
    return 0


if __name__ == "__main__":
    sys.exit(main())
