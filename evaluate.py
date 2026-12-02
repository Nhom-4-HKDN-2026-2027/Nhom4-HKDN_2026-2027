#!/usr/bin/env python3
"""Evaluate the 12 Beijing PM2.5 runs (part of the 24-run experiment).

This evaluator is ONLY for the Beijing PM2.5 regression branch:
4 adaptive policies x 3 label delays x 1 seed (42) = 12 runs.
The separate 12-run ELEC2 classification branch requires its own evaluator.

Input: predictions.csv (one row per prediction)
Required columns:
    run_id, policy, label_delay_hours, seed, prediction_id,
    forecast_time, label_available_time, y_true, y_pred, y_pred_persistence

Input: runs.csv (one row per experimental run)
Required columns:
    run_id, policy, label_delay_hours, seed, retrain_count,
    initial_train_cpu_seconds, retrain_cpu_seconds

Persistence is a benchmark prediction, not an adaptive policy. It is evaluated
on exactly the same common prediction instances as the model. Persistence
training CPU is not compared with model training CPU because Persistence is a
non-trained heuristic.

The final 72 forecast-hours are excluded for EVERY label-delay setting:
    forecast_time <= dataset_end - 72 hours
    label_available_time <= dataset_end

The script evaluates saved results only. It does not train models, detect drift,
or decide when retraining should occur.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


DELAYS = (0, 24, 72)
SEEDS = (42,)
# These labels must match the policy values written to the CSV files.
# "Weekly" means every 7 days; "Drift-triggered" means upon drift confirmation.
POLICIES = (
    "No update",
    "Weekly",
    "Drift-triggered",
    "Periodic + drift",
)

PRED_COLS = {
    "run_id", "policy", "label_delay_hours", "seed", "prediction_id",
    "forecast_time", "label_available_time", "y_true", "y_pred",
    "y_pred_persistence",
}
RUN_COLS = {
    "run_id", "policy", "label_delay_hours", "seed", "retrain_count",
    "initial_train_cpu_seconds", "retrain_cpu_seconds",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions", required=True, help="Prediction-level CSV file."
    )
    parser.add_argument(
        "--runs", required=True, help="Run-level metrics CSV file."
    )
    parser.add_argument(
        "--cutoff",
        default="2017-02-28T15:00:00+00:00",
        help="Dataset end / common label-availability cutoff (UTC).",
    )
    parser.add_argument("--output-dir", default="evaluation_output")
    parser.add_argument(
        "--allow-incomplete-matrix",
        action="store_true",
        help="Allow missing policy/delay combinations (not recommended for final results).",
    )
    return parser.parse_args()


def require_columns(frame, required, filename):
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(
            f"{filename} is missing required columns: {', '.join(missing)}"
        )


def require_finite_numeric(frame, columns, filename):
    for column in columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        values = frame[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(
                f"{filename}.{column} contains missing, non-numeric, or non-finite values."
            )


def load_inputs(args):
    pred = pd.read_csv(args.predictions)
    runs = pd.read_csv(args.runs)

    require_columns(pred, PRED_COLS, "predictions.csv")
    require_columns(runs, RUN_COLS, "runs.csv")

    require_finite_numeric(
        pred,
        ("label_delay_hours", "seed", "y_true", "y_pred", "y_pred_persistence"),
        "predictions.csv",
    )
    require_finite_numeric(
        runs,
        (
            "label_delay_hours", "seed", "retrain_count",
            "initial_train_cpu_seconds", "retrain_cpu_seconds",
        ),
        "runs.csv",
    )

    for column in ("label_delay_hours", "seed"):
        if not np.equal(pred[column], np.floor(pred[column])).all():
            raise ValueError(f"predictions.csv.{column} must contain integers.")
        if not np.equal(runs[column], np.floor(runs[column])).all():
            raise ValueError(f"runs.csv.{column} must contain integers.")
        pred[column] = pred[column].astype(int)
        runs[column] = runs[column].astype(int)

    if not np.equal(runs["retrain_count"], np.floor(runs["retrain_count"])).all():
        raise ValueError("runs.csv.retrain_count must contain integers.")
    runs["retrain_count"] = runs["retrain_count"].astype(int)

    pred["forecast_time"] = pd.to_datetime(
        pred["forecast_time"], errors="coerce", utc=True
    )
    pred["label_available_time"] = pd.to_datetime(
        pred["label_available_time"], errors="coerce", utc=True
    )
    if pred["forecast_time"].isna().any():
        raise ValueError("forecast_time contains invalid or missing timestamps.")
    if pred["label_available_time"].isna().any():
        raise ValueError("label_available_time contains invalid or missing timestamps.")

    if pred[["run_id", "prediction_id", "policy"]].isna().any().any():
        raise ValueError("Prediction run_id, prediction_id, and policy cannot be empty.")
    if runs[["run_id", "policy"]].isna().any().any():
        raise ValueError("Run run_id and policy cannot be empty.")

    pred["run_id"] = pred["run_id"].astype(str)
    pred["prediction_id"] = pred["prediction_id"].astype(str)
    runs["run_id"] = runs["run_id"].astype(str)

    if pred.duplicated(["run_id", "prediction_id"]).any():
        raise ValueError("Duplicate (run_id, prediction_id) rows in predictions.csv.")
    if runs["run_id"].duplicated().any():
        raise ValueError("runs.csv must contain exactly one row per run_id.")
    if runs.duplicated(["policy", "label_delay_hours", "seed"]).any():
        raise ValueError(
            "runs.csv contains more than one run for a policy/delay/seed combination."
        )
    if (
        runs[["retrain_count", "initial_train_cpu_seconds", "retrain_cpu_seconds"]]
        < 0
    ).any().any():
        raise ValueError("Retraining counts and CPU seconds cannot be negative.")

    if not set(pred["label_delay_hours"]).issubset(DELAYS):
        raise ValueError(f"Only label delays {DELAYS} are supported.")
    if not set(runs["label_delay_hours"]).issubset(DELAYS):
        raise ValueError(f"Only label delays {DELAYS} are supported.")
    if not set(pred["seed"]).issubset(SEEDS) or not set(runs["seed"]).issubset(SEEDS):
        raise ValueError(f"This Beijing evaluator is configured for seed(s) {SEEDS} only.")
    if not set(pred["policy"]).issubset(POLICIES):
        unexpected = sorted(set(pred["policy"]) - set(POLICIES))
        raise ValueError(f"Unexpected policy value(s) in predictions.csv: {unexpected}")
    if not set(runs["policy"]).issubset(POLICIES):
        unexpected = sorted(set(runs["policy"]) - set(POLICIES))
        raise ValueError(f"Unexpected policy value(s) in runs.csv: {unexpected}")

    # Every prediction run must have run-level metadata, and vice versa.
    pred_run_ids = set(pred["run_id"])
    run_ids = set(runs["run_id"])
    if pred_run_ids - run_ids:
        raise ValueError("Some prediction rows have no matching runs.csv metadata.")
    if run_ids - pred_run_ids:
        raise ValueError("Some runs.csv entries have no prediction rows.")

    descriptors = pred[
        ["run_id", "policy", "label_delay_hours", "seed"]
    ].drop_duplicates()
    if descriptors["run_id"].duplicated().any():
        raise ValueError("A run_id maps to multiple policy/delay/seed combinations.")

    check = descriptors.merge(
        runs[["run_id", "policy", "label_delay_hours", "seed"]],
        on="run_id",
        suffixes=("_pred", "_run"),
        validate="one_to_one",
    )
    for column in ("policy", "label_delay_hours", "seed"):
        if not (check[f"{column}_pred"] == check[f"{column}_run"]).all():
            raise ValueError(f"Prediction/run metadata mismatch for {column}.")

    expected = {
        (policy, delay, seed)
        for policy in POLICIES
        for delay in DELAYS
        for seed in SEEDS
    }
    actual = set(
        zip(runs["policy"], runs["label_delay_hours"], runs["seed"])
    )
    if not args.allow_incomplete_matrix:
        missing = sorted(expected - actual)
        unexpected = sorted(actual - expected)
        if missing or unexpected:
            raise ValueError(
                "The Beijing matrix must contain exactly 12 combinations "
                "(4 policies x 3 delays x seed 42). "
                f"Missing: {missing}; unexpected: {unexpected}."
            )

    return pred, runs


def calculate(pred, runs, dataset_end, allow_incomplete_matrix=False):
    # Apply the same 72-hour forecast cutoff to all three label-delay settings.
    forecast_cutoff = dataset_end - pd.Timedelta(hours=72)
    eligible = pred.loc[
        (pred["forecast_time"] <= forecast_cutoff)
        & (pred["label_available_time"] <= dataset_end)
    ].copy()

    if eligible.empty:
        raise ValueError(
            "No rows satisfy forecast_time <= dataset_end - 72h and "
            "label_available_time <= dataset_end."
        )

    # For a fair comparison, every policy x delay group must contribute rows.
    common_by_seed = {}
    expected_groups = {
        (policy, delay) for policy in POLICIES for delay in DELAYS
    }

    for seed, seed_rows in eligible.groupby("seed"):
        present_groups = set(
            zip(seed_rows["policy"], seed_rows["label_delay_hours"])
        )
        missing_groups = sorted(expected_groups - present_groups)
        if missing_groups and not allow_incomplete_matrix:
            raise ValueError(
                f"Seed {seed} has no label-ready predictions for groups: "
                f"{missing_groups}. Check label availability and the cutoff."
            )

        id_sets = [
            set(group["prediction_id"])
            for _, group in seed_rows.groupby(["policy", "label_delay_hours"])
        ]
        common_ids = set.intersection(*id_sets) if id_sets else set()
        if not common_ids:
            raise ValueError(
                f"No common prediction IDs remain for seed {seed} across all "
                "policy/delay combinations."
            )

        # A prediction ID must refer to the same forecast timestamp and actual
        # target across policies/delays. Label availability can differ by delay.
        common_rows = seed_rows[seed_rows["prediction_id"].isin(common_ids)]
        consistency = common_rows.groupby("prediction_id").agg(
            forecast_time_count=("forecast_time", "nunique"),
            y_true_count=("y_true", "nunique"),
        )
        inconsistent = consistency[
            (consistency["forecast_time_count"] != 1)
            | (consistency["y_true_count"] != 1)
        ]
        if not inconsistent.empty:
            raise ValueError(
                "Common prediction_id values do not map to consistent "
                "forecast_time/y_true values across settings."
            )

        common_by_seed[int(seed)] = common_ids

    eligible["common_sample"] = eligible.apply(
        lambda row: row["prediction_id"]
        in common_by_seed.get(int(row["seed"]), set()),
        axis=1,
    )
    scored = eligible.loc[eligible["common_sample"]].copy()
    if scored.empty:
        raise ValueError("No common prediction rows remain after intersection.")

    scored["abs_error"] = (scored["y_true"] - scored["y_pred"]).abs()
    scored["squared_error"] = (scored["y_true"] - scored["y_pred"]) ** 2
    scored["persistence_abs_error"] = (
        scored["y_true"] - scored["y_pred_persistence"]
    ).abs()
    scored["persistence_squared_error"] = (
        scored["y_true"] - scored["y_pred_persistence"]
    ) ** 2

    group_keys = ["run_id", "policy", "label_delay_hours", "seed"]
    metrics = scored.groupby(group_keys, as_index=False).agg(
        n_scored=("prediction_id", "nunique"),
        mae=("abs_error", "mean"),
        mse=("squared_error", "mean"),
        persistence_mae=("persistence_abs_error", "mean"),
        persistence_mse=("persistence_squared_error", "mean"),
    )
    metrics["rmse"] = np.sqrt(metrics.pop("mse"))
    metrics["persistence_rmse"] = np.sqrt(metrics.pop("persistence_mse"))

    metrics = metrics.merge(
        runs[
            [
                "run_id", "retrain_count", "initial_train_cpu_seconds",
                "retrain_cpu_seconds",
            ]
        ],
        on="run_id",
        validate="one_to_one",
    )
    metrics["total_cpu_seconds"] = (
        metrics["initial_train_cpu_seconds"] + metrics["retrain_cpu_seconds"]
    )
    metrics["mae_delta_vs_persistence"] = (
        metrics["mae"] - metrics["persistence_mae"]
    )
    metrics["rmse_delta_vs_persistence"] = (
        metrics["rmse"] - metrics["persistence_rmse"]
    )

    common_counts = pd.DataFrame(
        [
            {"seed": seed, "common_prediction_count": len(ids)}
            for seed, ids in common_by_seed.items()
        ]
    )
    metrics = metrics.merge(common_counts, on="seed", how="left")
    metrics = metrics.sort_values(
        ["label_delay_hours", "policy", "seed"]
    ).reset_index(drop=True)

    return metrics, scored, forecast_cutoff


def main():
    args = parse_args()
    try:
        cutoff = pd.to_datetime(args.cutoff, errors="coerce", utc=True)
        if pd.isna(cutoff):
            raise ValueError("Invalid --cutoff timestamp.")

        pred, runs = load_inputs(args)
        metrics, scored, forecast_cutoff = calculate(
            pred,
            runs,
            cutoff,
            allow_incomplete_matrix=args.allow_incomplete_matrix,
        )

        value_columns = [
            "n_scored", "mae", "rmse", "persistence_mae", "persistence_rmse",
            "mae_delta_vs_persistence", "rmse_delta_vs_persistence",
            "retrain_count", "initial_train_cpu_seconds",
            "retrain_cpu_seconds", "total_cpu_seconds",
        ]

        # There is one seed (42): report descriptive values only, with no
        # standard deviation or inferential-statistics claim.
        summary = (
            metrics.groupby(
                ["policy", "label_delay_hours"], as_index=False
            )[value_columns]
            .mean()
        )

        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        metrics.to_csv(output_dir / "metrics_by_run.csv", index=False)
        summary.to_csv(output_dir / "metrics_summary.csv", index=False)
        scored.to_csv(output_dir / "scored_predictions.csv", index=False)

        print(f"Beijing PM2.5 runs evaluated: {len(metrics)}")
        print("Experiment matrix: 4 policies x 3 label delays x 1 seed = 12 runs")
        print(f"Seed(s): {sorted(metrics['seed'].unique().tolist())}")
        print(f"Dataset end / label-availability cutoff (UTC): {cutoff}")
        print(f"Latest eligible forecast timestamp (UTC): {forecast_cutoff}")
        print("Rule: exclude the final 72 forecast-hours from ALL label-delay settings.")
        print(
            "Common-sample rule: intersect prediction_id across all 12 "
            "policy/delay combinations."
        )
        print(f"Scored prediction rows: {len(scored)}")
        print(
            "\n=== Per-run metrics; forecast quality compared with Persistence, "
            "policy CPU reported independently ==="
        )
        per_run_columns = [
            "policy", "label_delay_hours", "seed", "n_scored", "mae", "rmse",
            "persistence_mae", "persistence_rmse", "retrain_count",
            "initial_train_cpu_seconds", "retrain_cpu_seconds",
            "total_cpu_seconds",
        ]
        print(
            metrics[per_run_columns].to_string(
                index=False, float_format=lambda value: f"{value:.4f}"
            )
        )
        print(
            "\n=== Descriptive summary by policy and label delay "
            "(single seed; standard deviation omitted) ==="
        )
        print(
            summary.to_string(
                index=False, float_format=lambda value: f"{value:.4f}"
            )
        )
        print(f"\nCSV outputs saved to: {output_dir.resolve()}")
        return 0

    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
