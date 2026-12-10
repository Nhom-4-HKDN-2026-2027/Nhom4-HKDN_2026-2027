#!/usr/bin/env python3
"""Evaluate Beijing PM2.5 regression runs and run Friedman/Wilcoxon tests.

Supports two modes:
1. Full evaluation from --predictions and --runs CSVs (applies the mandatory
   72-hour tail cutoff and common-sample intersection, computes MAE/RMSE vs.
   Persistence, CPU seconds, per-station aggregates, and statistical tests).
2. Statistical-test mode from an existing result table via --results-csv
   (scored_predictions.csv or station_metrics.csv).
"""

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

DELAYS = (0, 24, 72)
SEEDS = (42,)

POLICIES = (
    "No update",
    "Weekly",
    "Drift-triggered",
    "Periodic + drift",
)

PRED_COLS = {
    "run_id",
    "policy",
    "label_delay_hours",
    "seed",
    "prediction_id",
    "forecast_time",
    "label_available_time",
    "y_true",
    "y_pred",
    "y_pred_persistence",
}

RUN_COLS = {
    "run_id",
    "policy",
    "label_delay_hours",
    "seed",
    "retrain_count",
    "initial_train_cpu_seconds",
    "retrain_cpu_seconds",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate the Beijing PM2.5 regression experiments."
    )

    parser.add_argument("--predictions", help="Prediction-level CSV file.")
    parser.add_argument("--runs", help="Run-level metrics CSV file.")

    parser.add_argument(
        "--results-csv",
        help="Run statistical tests using an existing scored_predictions.csv "
        "or station_metrics.csv.",
    )

    parser.add_argument(
        "--cutoff",
        default="2017-02-28T15:00:00+00:00",
        help="Dataset end and label-availability cutoff (UTC).",
    )

    parser.add_argument(
        "--output-dir",
        default="evaluation_output",
    )

    parser.add_argument(
        "--allow-incomplete-matrix",
        action="store_true",
        help="Allow missing policy/delay combinations.",
    )

    parser.add_argument(
        "--stat-unit",
        choices=("station", "station_hour", "both"),
        default="both",
        help="Statistical comparison unit.",
    )

    args = parser.parse_args(argv)

    if args.results_csv:
        return args

    if not args.predictions or not args.runs:
        parser.error(
            "Provide both --predictions and --runs, or --results-csv."
        )

    return args


def require_columns(frame, required, filename):
    missing = sorted(required - set(frame.columns))

    if missing:
        raise ValueError(
            f"{filename} is missing required columns: "
            f"{', '.join(missing)}"
        )


def require_finite_numeric(frame, columns, filename):
    for column in columns:
        frame[column] = pd.to_numeric(
            frame[column],
            errors="coerce",
        )

        values = frame[column].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                f"{filename}.{column} contains missing, "
                "non-numeric, or non-finite values."
            )


def load_inputs(args):
    pred = pd.read_csv(args.predictions)
    runs = pd.read_csv(args.runs)

    require_columns(pred, PRED_COLS, "predictions.csv")
    require_columns(runs, RUN_COLS, "runs.csv")

    require_finite_numeric(
        pred,
        (
            "label_delay_hours",
            "seed",
            "y_true",
            "y_pred",
            "y_pred_persistence",
        ),
        "predictions.csv",
    )

    require_finite_numeric(
        runs,
        (
            "label_delay_hours",
            "seed",
            "retrain_count",
            "initial_train_cpu_seconds",
            "retrain_cpu_seconds",
        ),
        "runs.csv",
    )

    for column in ("label_delay_hours", "seed"):
        if not np.equal(
            pred[column],
            np.floor(pred[column]),
        ).all():
            raise ValueError(
                f"predictions.csv.{column} must contain integers."
            )

        if not np.equal(
            runs[column],
            np.floor(runs[column]),
        ).all():
            raise ValueError(
                f"runs.csv.{column} must contain integers."
            )

        pred[column] = pred[column].astype(int)
        runs[column] = runs[column].astype(int)

    if not np.equal(
        runs["retrain_count"],
        np.floor(runs["retrain_count"]),
    ).all():
        raise ValueError(
            "runs.csv.retrain_count must contain integers."
        )

    runs["retrain_count"] = runs["retrain_count"].astype(int)

    pred["forecast_time"] = pd.to_datetime(
        pred["forecast_time"],
        errors="coerce",
        utc=True,
    )

    pred["label_available_time"] = pd.to_datetime(
        pred["label_available_time"],
        errors="coerce",
        utc=True,
    )

    if pred["forecast_time"].isna().any():
        raise ValueError(
            "forecast_time contains invalid or missing timestamps."
        )

    if pred["label_available_time"].isna().any():
        raise ValueError(
            "label_available_time contains invalid or missing timestamps."
        )

    if pred[
        ["run_id", "prediction_id", "policy"]
    ].isna().any().any():
        raise ValueError(
            "Prediction run_id, prediction_id, and policy cannot be empty."
        )

    if runs[["run_id", "policy"]].isna().any().any():
        raise ValueError(
            "Run run_id and policy cannot be empty."
        )

    pred["run_id"] = pred["run_id"].astype(str).str.strip()
    pred["prediction_id"] = (
        pred["prediction_id"].astype(str).str.strip()
    )
    pred["policy"] = pred["policy"].astype(str).str.strip()

    runs["run_id"] = runs["run_id"].astype(str).str.strip()
    runs["policy"] = runs["policy"].astype(str).str.strip()

    if (
        pred[["run_id", "prediction_id", "policy"]]
        .eq("")
        .any()
        .any()
    ):
        raise ValueError("Prediction identifiers cannot be empty.")

    if runs[["run_id", "policy"]].eq("").any().any():
        raise ValueError("Run identifiers cannot be empty.")

    if pred.duplicated(
        ["run_id", "prediction_id"]
    ).any():
        raise ValueError(
            "Duplicate (run_id, prediction_id) rows in predictions.csv."
        )

    if runs["run_id"].duplicated().any():
        raise ValueError(
            "runs.csv must contain exactly one row per run_id."
        )

    if runs.duplicated(
        ["policy", "label_delay_hours", "seed"]
    ).any():
        raise ValueError(
            "Duplicate policy/delay/seed combinations in runs.csv."
        )

    cpu_columns = [
        "retrain_count",
        "initial_train_cpu_seconds",
        "retrain_cpu_seconds",
    ]

    if (runs[cpu_columns] < 0).any().any():
        raise ValueError(
            "Retraining counts and CPU seconds cannot be negative."
        )

    if not set(pred["label_delay_hours"]).issubset(DELAYS):
        raise ValueError(
            f"Only label delays {DELAYS} are supported."
        )

    if not set(runs["label_delay_hours"]).issubset(DELAYS):
        raise ValueError(
            f"Only label delays {DELAYS} are supported."
        )

    if (
        not set(pred["seed"]).issubset(SEEDS)
        or not set(runs["seed"]).issubset(SEEDS)
    ):
        raise ValueError(
            f"This evaluator supports seed(s) {SEEDS} only."
        )

    if not set(pred["policy"]).issubset(POLICIES):
        unexpected = sorted(
            set(pred["policy"]) - set(POLICIES)
        )
        raise ValueError(
            f"Unexpected policy values in predictions.csv: {unexpected}"
        )

    if not set(runs["policy"]).issubset(POLICIES):
        unexpected = sorted(
            set(runs["policy"]) - set(POLICIES)
        )
        raise ValueError(
            f"Unexpected policy values in runs.csv: {unexpected}"
        )

    pred_run_ids = set(pred["run_id"])
    run_ids = set(runs["run_id"])

    if pred_run_ids - run_ids:
        raise ValueError(
            "Some prediction rows have no matching runs.csv metadata."
        )

    if run_ids - pred_run_ids:
        raise ValueError(
            "Some runs.csv entries have no prediction rows."
        )

    descriptors = pred[
        ["run_id", "policy", "label_delay_hours", "seed"]
    ].drop_duplicates()

    if descriptors["run_id"].duplicated().any():
        raise ValueError(
            "A run_id maps to multiple policy/delay/seed combinations."
        )

    check = descriptors.merge(
        runs[
            ["run_id", "policy", "label_delay_hours", "seed"]
        ],
        on="run_id",
        suffixes=("_pred", "_run"),
        validate="one_to_one",
    )

    for column in ("policy", "label_delay_hours", "seed"):
        if not (
            check[f"{column}_pred"]
            == check[f"{column}_run"]
        ).all():
            raise ValueError(
                f"Prediction/run metadata mismatch for {column}."
            )

    expected = {
        (policy, delay, seed)
        for policy in POLICIES
        for delay in DELAYS
        for seed in SEEDS
    }

    actual = set(
        zip(
            runs["policy"],
            runs["label_delay_hours"],
            runs["seed"],
        )
    )

    missing = expected - actual

    if missing and not args.allow_incomplete_matrix:
        raise ValueError(
            f"Incomplete experiment matrix. Missing combinations: "
            f"{sorted(missing)}"
        )

    if not actual:
        raise ValueError("No experimental runs found.")

    return pred, runs


def calculate(
    pred,
    runs,
    cutoff,
    allow_incomplete_matrix=False,
):
    forecast_cutoff = cutoff - pd.Timedelta(hours=72)

    eligible = pred.loc[
        (pred["forecast_time"] <= forecast_cutoff)
        & (pred["label_available_time"] <= cutoff)
    ].copy()

    if eligible.empty:
        raise ValueError(
            "No eligible prediction rows remain after applying the cutoff."
        )

    common_by_seed = {}

    for seed in sorted(runs["seed"].unique()):
        seed_runs = runs.loc[runs["seed"] == seed]

        prediction_sets = []

        for run_id in seed_runs["run_id"]:
            run_rows = eligible.loc[
                eligible["run_id"] == run_id
            ]

            prediction_sets.append(
                set(run_rows["prediction_id"])
            )

        if not prediction_sets:
            continue

        common_ids = set.intersection(*prediction_sets)

        if not common_ids:
            raise ValueError(
                f"No common prediction instances remain for seed {seed}."
            )

        common_by_seed[seed] = common_ids

    eligible["common_sample"] = [
        prediction_id in common_by_seed.get(seed, set())
        for prediction_id, seed in zip(
            eligible["prediction_id"],
            eligible["seed"],
        )
    ]

    scored = eligible.loc[
        eligible["common_sample"]
    ].copy()

    if scored.empty:
        raise ValueError(
            "No common prediction rows remain after intersection."
        )

    scored["abs_error"] = (
        scored["y_true"] - scored["y_pred"]
    ).abs()

    scored["squared_error"] = (
        scored["y_true"] - scored["y_pred"]
    ) ** 2

    scored["persistence_abs_error"] = (
        scored["y_true"] - scored["y_pred_persistence"]
    ).abs()

    scored["persistence_squared_error"] = (
        scored["y_true"] - scored["y_pred_persistence"]
    ) ** 2

    group_keys = [
        "run_id",
        "policy",
        "label_delay_hours",
        "seed",
    ]

    metrics = scored.groupby(
        group_keys,
        as_index=False,
    ).agg(
        n_scored=("prediction_id", "nunique"),
        mae=("abs_error", "mean"),
        mse=("squared_error", "mean"),
        persistence_mae=("persistence_abs_error", "mean"),
        persistence_mse=("persistence_squared_error", "mean"),
    )

    metrics["rmse"] = np.sqrt(metrics.pop("mse"))

    metrics["persistence_rmse"] = np.sqrt(
        metrics.pop("persistence_mse")
    )

    metrics = metrics.merge(
        runs[
            [
                "run_id",
                "retrain_count",
                "initial_train_cpu_seconds",
                "retrain_cpu_seconds",
            ]
        ],
        on="run_id",
        validate="one_to_one",
    )

    metrics["total_cpu_seconds"] = (
        metrics["initial_train_cpu_seconds"]
        + metrics["retrain_cpu_seconds"]
    )

    metrics["mae_delta_vs_persistence"] = (
        metrics["mae"] - metrics["persistence_mae"]
    )

    metrics["rmse_delta_vs_persistence"] = (
        metrics["rmse"] - metrics["persistence_rmse"]
    )

    common_counts = pd.DataFrame(
        [
            {
                "seed": seed,
                "common_prediction_count": len(ids),
            }
            for seed, ids in common_by_seed.items()
        ]
    )

    metrics = metrics.merge(
        common_counts,
        on="seed",
        how="left",
    )

    metrics = metrics.sort_values(
        ["label_delay_hours", "policy", "seed"]
    ).reset_index(drop=True)

    latest_eligible_forecast = scored["forecast_time"].max()

    return metrics, scored, latest_eligible_forecast


def parse_station_id(prediction_id):
    text = str(prediction_id).strip()

    if text.startswith("["):
        try:
            parsed = json.loads(text)

            if isinstance(parsed, list) and parsed:
                return str(parsed[0])

        except json.JSONDecodeError:
            pass

    if "|" in text:
        return text.split("|", 1)[0]

    return text


def build_station_metrics(scored):
    work = scored.copy()

    if "station_id" not in work.columns:
        work["station_id"] = (
            work["prediction_id"].map(parse_station_id)
        )

    if "abs_error" not in work.columns:
        work["abs_error"] = (
            work["y_true"] - work["y_pred"]
        ).abs()

    if "squared_error" not in work.columns:
        work["squared_error"] = (
            work["y_true"] - work["y_pred"]
        ) ** 2

    if (
        "persistence_abs_error" not in work.columns
        and "y_pred_persistence" in work.columns
    ):
        work["persistence_abs_error"] = (
            work["y_true"] - work["y_pred_persistence"]
        ).abs()

    if (
        "persistence_squared_error" not in work.columns
        and "y_pred_persistence" in work.columns
    ):
        work["persistence_squared_error"] = (
            work["y_true"] - work["y_pred_persistence"]
        ) ** 2

    agg_spec = {
        "n_station_hours": ("prediction_id", "nunique"),
        "mae": ("abs_error", "mean"),
        "mse": ("squared_error", "mean"),
    }

    has_persistence = (
        "persistence_abs_error" in work.columns
        and "persistence_squared_error" in work.columns
    )

    if has_persistence:
        agg_spec["persistence_mae"] = (
            "persistence_abs_error",
            "mean",
        )

        agg_spec["persistence_mse"] = (
            "persistence_squared_error",
            "mean",
        )

    group_cols = [
        "policy",
        "label_delay_hours",
        "seed",
        "station_id",
    ]

    if "run_id" in work.columns:
        group_cols = ["run_id", *group_cols]

    station = work.groupby(
        group_cols,
        as_index=False,
    ).agg(**agg_spec)

    station["rmse"] = np.sqrt(station.pop("mse"))

    if has_persistence:
        station["persistence_rmse"] = np.sqrt(
            station.pop("persistence_mse")
        )

    return station.sort_values(
        ["label_delay_hours", "policy", "seed", "station_id"]
    ).reset_index(drop=True)


def holm_adjust(p_values):
    count = len(p_values)

    if count == 0:
        return []

    adjusted = [float("nan")] * count

    valid = [
        (index, float(value))
        for index, value in enumerate(p_values)
        if np.isfinite(value)
    ]

    valid.sort(key=lambda item: item[1])

    running_max = 0.0
    valid_count = len(valid)

    for rank, (original_index, p_value) in enumerate(valid):
        candidate = min(
            1.0,
            p_value * (valid_count - rank),
        )

        running_max = max(running_max, candidate)
        adjusted[original_index] = running_max

    return adjusted


def _safe_friedman(vectors):
    if len(vectors) < 3:
        return (
            float("nan"),
            float("nan"),
            "requires_at_least_3_policies",
        )

    if len(vectors[0]) < 2:
        return (
            float("nan"),
            float("nan"),
            "requires_at_least_2_blocks",
        )

    if all(
        np.allclose(
            vector,
            vectors[0],
            atol=1e-12,
            rtol=0.0,
        )
        for vector in vectors[1:]
    ):
        return 0.0, 1.0, "all_policies_identical"

    try:
        stat, p_value = friedmanchisquare(*vectors)

        if not np.isfinite(p_value):
            return 0.0, 1.0, "degenerate_ranks"

        return float(stat), float(p_value), "ok"

    except ValueError:
        return (
            float("nan"),
            float("nan"),
            "friedman_test_error",
        )


def _safe_wilcoxon(first, second):
    if len(first) < 2:
        return (
            float("nan"),
            float("nan"),
            "requires_at_least_2_pairs",
        )

    diff = first - second

    if np.allclose(
        diff,
        0.0,
        atol=1e-12,
        rtol=0.0,
    ):
        return 0.0, 1.0, "all_differences_zero"

    try:
        stat, p_value = wilcoxon(
            first,
            second,
            zero_method="wilcox",
            alternative="two-sided",
        )

        return float(stat), float(p_value), "ok"

    except ValueError:
        return (
            float("nan"),
            float("nan"),
            "wilcoxon_test_error",
        )


def _evaluate_unit_tests(
    frame,
    *,
    unit,
    block_col,
    metric_cols,
):
    friedman_rows = []
    wilcoxon_rows = []

    for (delay, seed), group in frame.groupby(
        ["label_delay_hours", "seed"]
    ):
        policies = [
            policy
            for policy in POLICIES
            if policy in set(group["policy"])
        ]

        if not policies:
            policies = sorted(
                group["policy"].unique().tolist()
            )

        for metric in metric_cols:
            pivot = group.pivot_table(
                index=block_col,
                columns="policy",
                values=metric,
                aggfunc="mean",
            )

            policies_present = [
                policy
                for policy in policies
                if policy in pivot.columns
            ]

            if not policies_present:
                continue

            pivot = pivot.dropna(
                subset=policies_present
            )

            n_blocks = len(pivot)

            vectors = [
                pivot[policy].to_numpy(dtype=float)
                for policy in policies_present
            ]

            f_stat, f_p, f_note = _safe_friedman(
                vectors
            )

            friedman_rows.append(
                {
                    "unit": unit,
                    "label_delay_hours": int(delay),
                    "seed": int(seed),
                    "metric": metric,
                    "n_policies": len(policies_present),
                    "n_blocks": n_blocks,
                    "statistic": f_stat,
                    "p_value": f_p,
                    "significant_0_05": bool(
                        np.isfinite(f_p) and f_p < 0.05
                    ),
                    "note": f_note,
                }
            )

            pair_records = []
            raw_p_values = []

            for policy_a, policy_b in combinations(
                policies_present,
                2,
            ):
                arr_a = pivot[policy_a].to_numpy(dtype=float)
                arr_b = pivot[policy_b].to_numpy(dtype=float)

                w_stat, w_p, w_note = _safe_wilcoxon(
                    arr_a,
                    arr_b,
                )

                raw_p_values.append(w_p)

                pair_records.append(
                    {
                        "unit": unit,
                        "label_delay_hours": int(delay),
                        "seed": int(seed),
                        "metric": metric,
                        "policy_a": policy_a,
                        "policy_b": policy_b,
                        "n_blocks": n_blocks,
                        "mean_a": (
                            float(np.mean(arr_a))
                            if n_blocks else float("nan")
                        ),
                        "mean_b": (
                            float(np.mean(arr_b))
                            if n_blocks else float("nan")
                        ),
                        "mean_diff_a_minus_b": (
                            float(np.mean(arr_a - arr_b))
                            if n_blocks else float("nan")
                        ),
                        "statistic": w_stat,
                        "p_value_raw": w_p,
                        "note": w_note,
                    }
                )

            adjusted = holm_adjust(raw_p_values)

            for record, p_adj in zip(
                pair_records,
                adjusted,
                strict=True,
            ):
                record["p_value_holm"] = p_adj

                record["significant_0_05_holm"] = bool(
                    np.isfinite(p_adj) and p_adj < 0.05
                )

                wilcoxon_rows.append(record)

    return friedman_rows, wilcoxon_rows


def run_statistical_tests(
    scored,
    station_metrics,
    *,
    stat_unit="both",
):
    friedman_all = []
    wilcoxon_all = []

    if (
        stat_unit in ("station", "both")
        and station_metrics is not None
    ):
        f_rows, w_rows = _evaluate_unit_tests(
            station_metrics,
            unit="station",
            block_col="station_id",
            metric_cols=("mae", "rmse"),
        )

        friedman_all.extend(f_rows)
        wilcoxon_all.extend(w_rows)

    if (
        stat_unit in ("station_hour", "both")
        and scored is not None
    ):
        work = scored.copy()

        if "abs_error" not in work.columns:
            work["abs_error"] = (
                work["y_true"] - work["y_pred"]
            ).abs()

        if "squared_error" not in work.columns:
            work["squared_error"] = (
                work["y_true"] - work["y_pred"]
            ) ** 2

        f_rows, w_rows = _evaluate_unit_tests(
            work,
            unit="station_hour",
            block_col="prediction_id",
            metric_cols=("abs_error", "squared_error"),
        )

        friedman_all.extend(f_rows)
        wilcoxon_all.extend(w_rows)

    return (
        pd.DataFrame(friedman_all),
        pd.DataFrame(wilcoxon_all),
    )


def run_stats_from_results_csv(
    results_path,
    output_dir,
    *,
    stat_unit,
):
    frame = pd.read_csv(results_path)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    if {
        "y_true",
        "y_pred",
        "prediction_id",
    }.issubset(frame.columns):

        required = {
            "policy",
            "label_delay_hours",
            "seed",
        }

        require_columns(
            frame,
            required,
            str(results_path),
        )

        station_df = build_station_metrics(frame)

        station_df.to_csv(
            output_dir / "station_metrics.csv",
            index=False,
        )

        friedman_df, wilcoxon_df = run_statistical_tests(
            frame,
            station_df,
            stat_unit=stat_unit,
        )

    elif {
        "station_id",
        "mae",
        "rmse",
        "policy",
        "label_delay_hours",
        "seed",
    }.issubset(frame.columns):

        if stat_unit == "station_hour":
            raise ValueError(
                "station_metrics.csv only supports "
                "--stat-unit station."
            )

        friedman_df, wilcoxon_df = run_statistical_tests(
            None,
            frame,
            stat_unit="station",
        )

    else:
        raise ValueError(
            "Unsupported results CSV schema. "
            "Expected scored_predictions.csv or station_metrics.csv."
        )

    friedman_df.to_csv(
        output_dir / "statistical_tests_friedman.csv",
        index=False,
    )

    wilcoxon_df.to_csv(
        output_dir / "statistical_tests_wilcoxon.csv",
        index=False,
    )

    return friedman_df, wilcoxon_df


def main(argv=None):
    args = parse_args(argv)

    try:
        output_dir = Path(args.output_dir)

        if args.results_csv:
            friedman_df, wilcoxon_df = run_stats_from_results_csv(
                Path(args.results_csv),
                output_dir,
                stat_unit=args.stat_unit,
            )

            print("=== Friedman omnibus test ===")
            print(
                friedman_df.to_string(
                    index=False,
                    float_format=lambda value: f"{value:.4f}",
                )
            )

            print("\n=== Wilcoxon pairwise tests (Holm-adjusted) ===")
            print(
                wilcoxon_df.to_string(
                    index=False,
                    float_format=lambda value: f"{value:.4f}",
                )
            )

            print(
                f"\nStatistical CSV outputs saved to: "
                f"{output_dir.resolve()}"
            )

            return 0

        cutoff = pd.to_datetime(
            args.cutoff,
            errors="coerce",
            utc=True,
        )

        if pd.isna(cutoff):
            raise ValueError("Invalid --cutoff timestamp.")

        pred, runs = load_inputs(args)

        metrics, scored, latest_forecast = calculate(
            pred,
            runs,
            cutoff,
            allow_incomplete_matrix=args.allow_incomplete_matrix,
        )

        station_df = build_station_metrics(scored)

        friedman_df, wilcoxon_df = run_statistical_tests(
            scored,
            station_df,
            stat_unit=args.stat_unit,
        )

        value_columns = [
            "n_scored",
            "mae",
            "rmse",
            "persistence_mae",
            "persistence_rmse",
            "mae_delta_vs_persistence",
            "rmse_delta_vs_persistence",
            "retrain_count",
            "initial_train_cpu_seconds",
            "retrain_cpu_seconds",
            "total_cpu_seconds",
        ]

        summary = metrics.groupby(
            ["policy", "label_delay_hours"],
            as_index=False,
        )[value_columns].mean()

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        metrics.to_csv(
            output_dir / "metrics_by_run.csv",
            index=False,
        )

        summary.to_csv(
            output_dir / "metrics_summary.csv",
            index=False,
        )

        scored.to_csv(
            output_dir / "scored_predictions.csv",
            index=False,
        )

        station_df.to_csv(
            output_dir / "station_metrics.csv",
            index=False,
        )

        friedman_df.to_csv(
            output_dir / "statistical_tests_friedman.csv",
            index=False,
        )

        wilcoxon_df.to_csv(
            output_dir / "statistical_tests_wilcoxon.csv",
            index=False,
        )

        print(
            f"Beijing PM2.5 runs evaluated: {len(metrics)}"
        )

        print(
            f"Experiment matrix: {len(metrics)} evaluated runs"
        )

        print(
            f"Seed(s): {sorted(metrics['seed'].unique().tolist())}"
        )

        print(
            f"Dataset end / label-availability cutoff (UTC): {cutoff}"
        )

        print(
            f"Latest eligible forecast timestamp (UTC): {latest_forecast}"
        )

        print(
            "Forecast rule: exclude the final 72 forecast-hours "
            "for all label-delay settings."
        )

        print(
            "Common-sample rule: intersect prediction_id "
            "across all available policy/delay combinations per seed."
        )

        print(
            f"Scored prediction rows: {len(scored)}"
        )

        print(
            "\n=== Per-run metrics ==="
        )

        per_run_columns = [
            "policy",
            "label_delay_hours",
            "seed",
            "n_scored",
            "mae",
            "rmse",
            "persistence_mae",
            "persistence_rmse",
            "retrain_count",
            "initial_train_cpu_seconds",
            "retrain_cpu_seconds",
            "total_cpu_seconds",
        ]

        print(
            metrics[per_run_columns].to_string(
                index=False,
                float_format=lambda value: f"{value:.4f}",
            )
        )

        print(
            "\n=== Descriptive summary by policy and label delay ==="
        )

        print(
            summary.to_string(
                index=False,
                float_format=lambda value: f"{value:.4f}",
            )
        )

        print("\n=== Friedman omnibus test ===")

        print(
            friedman_df.to_string(
                index=False,
                float_format=lambda value: f"{value:.4f}",
            )
        )

        print(
            "\n=== Wilcoxon pairwise tests (Holm-adjusted) ==="
        )

        print(
            wilcoxon_df.to_string(
                index=False,
                float_format=lambda value: f"{value:.4f}",
            )
        )

        print(
            f"\nCSV outputs saved to: {output_dir.resolve()}"
        )

        return 0

    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
