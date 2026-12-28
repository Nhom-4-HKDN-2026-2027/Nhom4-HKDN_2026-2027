"""Compare the unchanged trainer with one extra holiday flag; local outputs only.

Run with the repository's Python environment. See --help for required paths.
No MLflow publishing, registry changes, or edits to the input/repository.
"""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

MONTHS = [2, 4, 6, 8, 10, 12]
EXTRA = "calendar_is_holiday"
KEYS = ["station_id", "target_time"]
PARAMS = dict(
    n_estimators=300,
    learning_rate=0.05,
    num_leaves=31,
    random_state=42,
    n_jobs=2,
    verbosity=-1,
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def metric(actual, prediction):
    error = np.asarray(prediction, dtype=float) - np.asarray(actual, dtype=float)
    require(np.isfinite(error).all(), "Non-finite prediction/target")
    return {"mae": float(np.abs(error).mean()), "rmse": float(np.sqrt((error**2).mean()))}


def check_old(path, evaluation, check_prediction):
    old = pd.read_csv(path, dtype={"station_id": "string"})
    old["target_time"] = pd.to_datetime(old["target_time"], utc=True)
    require(not old.duplicated(KEYS).any(), f"Duplicate historical keys: {path}")
    old = old.sort_values(KEYS).reset_index(drop=True)
    new = evaluation.sort_values(KEYS).reset_index(drop=True)
    require(len(new) == len(old), f"Historical sample count differs: {path}")
    require(new[KEYS].astype(str).equals(old[KEYS].astype(str)), "Historical keys differ")
    for name in ["target", "persistence_prediction"]:
        np.testing.assert_allclose(new[name], old[name], rtol=0, atol=0)
    np.testing.assert_array_equal(new[EXTRA], old["is_holiday"])
    if check_prediction:
        np.testing.assert_allclose(new["prediction"], old["prediction"], rtol=1e-7, atol=1e-7)
        return float(np.abs(new["prediction"].to_numpy() - old["prediction"].to_numpy()).max())
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="New directory; never overwritten"
    )
    parser.add_argument(
        "--old-results", type=Path, help="Optional local historical holiday run directory"
    )
    parser.add_argument(
        "--check-only", action="store_true", help="Audit all six splits without fitting"
    )
    args = parser.parse_args()
    repo, source, out = args.repo.resolve(), args.input.resolve(), args.output.resolve()
    require(not out.exists(), "Output exists; choose a new directory")
    require(source.is_file(), "Input Parquet does not exist")
    sys.path.insert(0, str(repo))
    from models import train as trainer

    require(Path(trainer.__file__).resolve() == repo / "models/train.py", "Wrong trainer imported")
    require(
        len(trainer.FEATURES) == 13 and EXTRA not in trainer.FEATURES, "Baseline schema changed"
    )
    history_path = repo / "docs/results/pm25_training_window/comparison.csv"
    seed_path = repo / "dbt/seeds/cn_holidays.csv"
    history = pd.read_csv(history_path).query("train_days == 365").set_index("month")
    require(len(history) == 6 and set(history.index) == set(MONTHS), "Invalid historical summary")
    tracked_inputs = [
        source,
        Path(__file__).resolve(),
        repo / "models/train.py",
        history_path,
        seed_path,
    ]
    if args.old_results:
        for month in MONTHS:
            for variant in ["baseline", "with_holiday"]:
                tracked_inputs.append(
                    args.old_results / f"predictions_m{month:02d}_365_{variant}.csv"
                )
    hashes = {str(path): sha256(path) for path in tracked_inputs}
    df = pd.read_parquet(source)
    require(df.shape == (420768, 23), "Unexpected input shape")
    require(df.columns.is_unique, "Duplicate columns")
    require(
        set(df.city) == {"Beijing"} and df.station_id.nunique() == 12, "Unexpected stations/city"
    )
    require(not df[["station_id", "event_time"]].isna().any().any(), "Missing keys")
    require(not df.duplicated(["station_id", "event_time"]).any(), "Duplicate keys")
    require(
        not {"target", "target_time"}.intersection(df.columns),
        "Expected raw features, not existing labels",
    )
    require(str(df.event_time.dt.tz) == "UTC", "Expected UTC-aware event_time")
    for name in [EXTRA, "calendar_is_event", "is_holiday"]:
        require(
            pd.api.types.is_bool_dtype(df[name]) and not df[name].isna().any(),
            f"Invalid flag {name}",
        )
    require(
        not df.calendar_is_event.any(), "Events now exist: revise experiment scope before fitting"
    )
    local = df.event_time.dt.tz_convert("Asia/Shanghai")
    covered = local.dt.year.between(2014, 2017)
    seed = pd.read_csv(seed_path)
    require(pd.api.types.is_bool_dtype(seed.is_day_off), "Invalid holiday seed flag")
    days_off = set(pd.to_datetime(seed.loc[seed.is_day_off, "holiday_date"]).dt.date)
    expected_holiday = local.dt.date.isin(days_off)
    require(
        df.loc[covered, EXTRA].equals(df.loc[covered, "is_holiday"]),
        "Old/new holiday differs in 2014-17",
    )
    require(
        np.array_equal(df.loc[covered, EXTRA], expected_holiday[covered]), "Holiday/date mismatch"
    )
    out.mkdir(parents=True)

    def git(*cmd):
        return subprocess.check_output(["git", "-C", str(repo), *cmd], text=True).strip()

    provenance = {
        "status": "running",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git("rev-parse", "HEAD"),
        "git_status": git("status", "--short"),
        "input_file": source.name,
        "input_bytes": source.stat().st_size,
        "input_sha256": hashes[str(source)],
        "file_sha256": hashes,
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ["numpy", "pandas", "lightgbm", "pyarrow", "mlflow"]
        },
        "base_features": trainer.FEATURES,
        "extra_feature": EXTRA,
        "params": PARAMS,
        "year": 2016,
        "months": MONTHS,
        "training_window_days": 365,
        "validation_days": 7,
        "split": "target_time UTC, [start,end); label joined at station_id + event_time + 1h",
        "holiday_time": "input event_time, Asia/Shanghai; public calendar assumed known in advance",
        "event_note": "calendar_is_event is constant False; event names/types not tested",
        "evaluation_note": "Known development periods, one seed; not independent holdout or causal evidence",
        "decision_rule": "Per-period: both errors strictly below Persistence and both <= current baseline; pooled separately reported",
        "timing": "One fit per variant per month; process_time around fit only; not full pipeline or repeated timing benchmark",
        "publish": False,
        "old_results_verified": bool(args.old_results),
    }
    write_json(out / "provenance.json", provenance)
    audits, rows, predictions, historical_checks = [], [], [], []
    for month in MONTHS:
        start = pd.Timestamp(year=2016, month=month, day=1, tz="UTC")
        end = start + pd.Timedelta(days=7)
        train, val = trainer.split_training_data(df, start, end, training_window_days=365)
        require(len(train) == history.loc[month, "train_samples"], "Train count differs")
        require(len(val) == history.loc[month, "validation_samples"], "Validation count differs")
        require(train.target_time.max() < val.target_time.min(), "Train/validation overlap")
        require(
            (train[EXTRA] == train.is_holiday).all() and (val[EXTRA] == val.is_holiday).all(),
            "Holiday mismatch in split",
        )
        evaluation = val[KEYS + ["target", EXTRA]].copy()
        evaluation["persistence_prediction"] = val.pm25_ug_m3.to_numpy()
        base_metrics = metric(val.target, val.pm25_ug_m3)
        for name, value in base_metrics.items():
            np.testing.assert_allclose(
                value, history.loc[month, "persistence_" + name], rtol=1e-7, atol=1e-7
            )
        if args.old_results:
            for variant in ["baseline", "with_holiday"]:
                check_old(
                    args.old_results / f"predictions_m{month:02d}_365_{variant}.csv",
                    evaluation,
                    False,
                )
        audits.append(
            {
                "month": month,
                "train_samples": len(train),
                "validation_samples": len(val),
                "train_start_utc": str(start - pd.Timedelta(days=365)),
                "validation_start_utc": str(start),
                "validation_end_exclusive_utc": str(end),
                "train_holiday_samples": int(train[EXTRA].sum()),
                "validation_holiday_samples": int(val[EXTRA].sum()),
            }
        )
        pd.DataFrame(audits).to_csv(out / "split_audit.csv", index=False)
        print(f"PASS split month={month}: train={len(train)}, validation={len(val)}", flush=True)
        if args.check_only:
            continue
        # Alternate fit order by period to reduce a fixed order effect on CPU readings.
        order = (
            ["baseline", "with_calendar"]
            if MONTHS.index(month) % 2 == 0
            else ["with_calendar", "baseline"]
        )
        for variant in order:
            print(f"Fitting month={month}, variant={variant}", flush=True)
            if variant == "baseline":
                result = trainer.train_model(
                    df,
                    {
                        "validation_start": start,
                        "validation_end": end,
                        "training_window_days": 365,
                        "model_params": PARAMS,
                        "publish": False,
                    },
                )
                pd.testing.assert_frame_equal(
                    result["evaluation"][KEYS + ["target"]], evaluation[KEYS + ["target"]]
                )
                pred = result["evaluation"].prediction.to_numpy()
                cpu, wall = (
                    result["metrics"]["train_cpu_seconds"],
                    result["metrics"]["train_wall_seconds"],
                )
            else:
                mapping = {name: i for i, name in enumerate(sorted(train.station_id.unique()))}
                frames = []
                for data in [train, val]:
                    x = trainer.prepare_prediction_features(data)
                    x["station_id"] = x.station_id.map(mapping)
                    x[EXTRA] = data[EXTRA].astype("int64")
                    frames.append(x.astype("float64"))
                model = LGBMRegressor(**PARAMS)
                cpu_start, wall_start = time.process_time(), time.perf_counter()
                model.fit(frames[0], train.target, categorical_feature=["station_id"])
                cpu, wall = time.process_time() - cpu_start, time.perf_counter() - wall_start
                pred = np.maximum(np.asarray(model.predict(frames[1]), dtype=float), 0.0)
            scores = metric(val.target, pred)
            if variant == "baseline":
                for name, value in scores.items():
                    np.testing.assert_allclose(
                        value, history.loc[month, name], rtol=1e-7, atol=1e-7
                    )
            ev = evaluation.copy()
            ev["prediction"] = pred
            ev.to_csv(out / f"predictions_m{month:02d}_{variant}.csv", index=False)
            if args.old_results:
                old_variant = "baseline" if variant == "baseline" else "with_holiday"
                difference = check_old(
                    args.old_results / f"predictions_m{month:02d}_365_{old_variant}.csv", ev, True
                )
                historical_checks.append(
                    {
                        "month": month,
                        "variant": variant,
                        "max_abs_prediction_difference": difference,
                    }
                )
            rows.append(
                {
                    "month": month,
                    "variant": variant,
                    "train_days": 365,
                    "feature_count": 13 + (variant != "baseline"),
                    "train_samples": len(train),
                    "validation_samples": len(val),
                    **scores,
                    "persistence_mae": base_metrics["mae"],
                    "persistence_rmse": base_metrics["rmse"],
                    "fit_cpu_seconds": cpu,
                    "fit_wall_seconds": wall,
                }
            )
            predictions.append(ev.assign(month=month, variant=variant))
            pd.DataFrame(rows).sort_values(["month", "variant"]).to_csv(
                out / "runs.csv", index=False
            )
    if not args.check_only:
        runs = pd.DataFrame(rows).sort_values(["month", "variant"])
        paired = []
        for month in MONTHS:
            a, b = [
                runs.loc[(runs.month == month) & (runs.variant == v)].iloc[0]
                for v in ["baseline", "with_calendar"]
            ]
            paired.append(
                {
                    "month": month,
                    "validation_samples": int(a.validation_samples),
                    "baseline_mae": a.mae,
                    "calendar_mae": b.mae,
                    "persistence_mae": a.persistence_mae,
                    "baseline_rmse": a.rmse,
                    "calendar_rmse": b.rmse,
                    "persistence_rmse": a.persistence_rmse,
                    "mae_change": b.mae - a.mae,
                    "rmse_change": b.rmse - a.rmse,
                    "passes_both_criteria": bool(
                        b.mae < b.persistence_mae
                        and b.rmse < b.persistence_rmse
                        and b.mae <= a.mae
                        and b.rmse <= a.rmse
                    ),
                }
            )
        pd.DataFrame(paired).to_csv(out / "paired_comparison.csv", index=False)
        combined = pd.concat(predictions, ignore_index=True)
        pooled = []
        for variant in ["baseline", "with_calendar", "persistence"]:
            group = combined.loc[
                combined.variant == ("baseline" if variant == "persistence" else variant)
            ]
            require(len(group) == 11788, "Wrong pooled sample count")
            prediction = (
                group.persistence_prediction if variant == "persistence" else group.prediction
            )
            pooled.append(
                {
                    "variant": variant,
                    "samples": len(group),
                    **metric(group.target, prediction),
                    "mean_fit_cpu_seconds": float(
                        runs.loc[runs.variant == variant, "fit_cpu_seconds"].mean()
                    )
                    if variant != "persistence"
                    else 0.0,
                }
            )
        pd.DataFrame(pooled).to_csv(out / "pooled_summary.csv", index=False)
        pd.DataFrame(
            historical_checks, columns=["month", "variant", "max_abs_prediction_difference"]
        ).to_csv(out / "historical_checks.csv", index=False)
        print(pd.DataFrame(paired).round(6).to_string(index=False))
        print(pd.DataFrame(pooled).round(6).to_string(index=False))
        a, b, p = pooled
        provenance["pooled_passes_both_criteria"] = (
            b["mae"] < p["mae"]
            and b["rmse"] < p["rmse"]
            and b["mae"] <= a["mae"]
            and b["rmse"] <= a["rmse"]
        )
        provenance["periods_passing_both_criteria"] = sum(
            row["passes_both_criteria"] for row in paired
        )
    for path, expected in hashes.items():
        require(sha256(path) == expected, f"Input/code changed during execution: {path}")
    provenance["status"] = "checks_passed" if args.check_only else "complete"
    provenance["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(out / "provenance.json", provenance)
    (out / "SHA256SUMS").write_text(
        "".join(
            f"{sha256(p)}  {p.name}\n"
            for p in sorted(out.iterdir())
            if p.is_file() and p.name != "SHA256SUMS"
        )
    )
    print(f"PASS: {provenance['status']}; output={out}")


if __name__ == "__main__":
    main()
