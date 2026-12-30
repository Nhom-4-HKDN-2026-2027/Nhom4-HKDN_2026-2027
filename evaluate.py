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

CORE_POLICIES = (
    "No update",
    "Weekly",
    "Drift-triggered",
    "Periodic + drift",
)

OPTIONAL_POLICIES = ("Error-threshold",)

POLICIES = (*CORE_POLICIES, *OPTIONAL_POLICIES)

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
        "--elec2-dir",
        help="Evaluate Elec2 delayed-label directory containing development_predictions.csv "
        "and run_metadata.json using the unified evaluate.py pipeline.",
    )

    parser.add_argument(
        "--elec2-block-size",
        type=int,
        default=336,
        help="Contiguous sample block size for Elec2 block-level Friedman/Wilcoxon/bootstrap "
        "(default: 336 = 7 days of 30-minute samples).",
    )

    parser.add_argument(
        "--elec2-threshold-policy",
        default="Threshold 0.2",
        help="Which Elec2 error-threshold variant maps to 'Error-threshold' (default: 'Threshold 0.2').",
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

    parser.add_argument(
        "--window",
        default=None,
        help="Optional evaluation window label (e.g. 2016_q1, 2016_q2, 2016_q3, 2016_q4).",
    )

    parser.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=10000,
        help="Number of paired bootstrap resamples for 95%% confidence intervals (default: 10000).",
    )

    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=42,
        help="Random seed for paired bootstrap confidence intervals (default: 42).",
    )

    parser.add_argument(
        "--tiny-mae-threshold",
        type=float,
        default=0.25,
        help="Absolute MAE difference below which a significant result is flagged as tiny (default: 0.25).",
    )

    args = parser.parse_args(argv)

    if args.results_csv or args.elec2_dir:
        return args

    if not args.predictions or not args.runs:
        parser.error("Provide both --predictions and --runs, --elec2-dir, or --results-csv.")

    return args


def require_columns(frame, required, filename):
    missing = sorted(required - set(frame.columns))

    if missing:
        raise ValueError(f"{filename} is missing required columns: {', '.join(missing)}")


def require_finite_numeric(frame, columns, filename):
    for column in columns:
        frame[column] = pd.to_numeric(
            frame[column],
            errors="coerce",
        )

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
            raise ValueError(f"predictions.csv.{column} must contain integers.")

        if not np.equal(
            runs[column],
            np.floor(runs[column]),
        ).all():
            raise ValueError(f"runs.csv.{column} must contain integers.")

        pred[column] = pred[column].astype(int)
        runs[column] = runs[column].astype(int)

    if not np.equal(
        runs["retrain_count"],
        np.floor(runs["retrain_count"]),
    ).all():
        raise ValueError("runs.csv.retrain_count must contain integers.")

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
        raise ValueError("forecast_time contains invalid or missing timestamps.")

    if pred["label_available_time"].isna().any():
        raise ValueError("label_available_time contains invalid or missing timestamps.")

    if pred[["run_id", "prediction_id", "policy"]].isna().any().any():
        raise ValueError("Prediction run_id, prediction_id, and policy cannot be empty.")

    if runs[["run_id", "policy"]].isna().any().any():
        raise ValueError("Run run_id and policy cannot be empty.")

    pred["run_id"] = pred["run_id"].astype(str).str.strip()
    pred["prediction_id"] = pred["prediction_id"].astype(str).str.strip()
    pred["policy"] = pred["policy"].astype(str).str.strip()

    runs["run_id"] = runs["run_id"].astype(str).str.strip()
    runs["policy"] = runs["policy"].astype(str).str.strip()

    if pred[["run_id", "prediction_id", "policy"]].eq("").any().any():
        raise ValueError("Prediction identifiers cannot be empty.")

    if runs[["run_id", "policy"]].eq("").any().any():
        raise ValueError("Run identifiers cannot be empty.")

    if pred.duplicated(["run_id", "prediction_id"]).any():
        raise ValueError("Duplicate (run_id, prediction_id) rows in predictions.csv.")

    if runs["run_id"].duplicated().any():
        raise ValueError("runs.csv must contain exactly one row per run_id.")

    if runs.duplicated(["policy", "label_delay_hours", "seed"]).any():
        raise ValueError("Duplicate policy/delay/seed combinations in runs.csv.")

    cpu_columns = [
        "retrain_count",
        "initial_train_cpu_seconds",
        "retrain_cpu_seconds",
    ]

    if (runs[cpu_columns] < 0).any().any():
        raise ValueError("Retraining counts and CPU seconds cannot be negative.")

    if not set(pred["label_delay_hours"]).issubset(DELAYS):
        raise ValueError(f"Only label delays {DELAYS} are supported.")

    if not set(runs["label_delay_hours"]).issubset(DELAYS):
        raise ValueError(f"Only label delays {DELAYS} are supported.")

    if not set(pred["seed"]).issubset(SEEDS) or not set(runs["seed"]).issubset(SEEDS):
        raise ValueError(f"This evaluator supports seed(s) {SEEDS} only.")

    if not set(pred["policy"]).issubset(POLICIES):
        unexpected = sorted(set(pred["policy"]) - set(POLICIES))
        raise ValueError(f"Unexpected policy values in predictions.csv: {unexpected}")

    if not set(runs["policy"]).issubset(POLICIES):
        unexpected = sorted(set(runs["policy"]) - set(POLICIES))
        raise ValueError(f"Unexpected policy values in runs.csv: {unexpected}")

    pred_run_ids = set(pred["run_id"])
    run_ids = set(runs["run_id"])

    if pred_run_ids - run_ids:
        raise ValueError("Some prediction rows have no matching runs.csv metadata.")

    if run_ids - pred_run_ids:
        raise ValueError("Some runs.csv entries have no prediction rows.")

    descriptors = pred[["run_id", "policy", "label_delay_hours", "seed"]].drop_duplicates()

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

    present_policies = [policy for policy in POLICIES if policy in set(runs["policy"])]
    expected_policies = set(CORE_POLICIES) | set(present_policies)
    expected = {
        (policy, delay, seed) for policy in expected_policies for delay in DELAYS for seed in SEEDS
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
        raise ValueError(f"Incomplete experiment matrix. Missing combinations: {sorted(missing)}")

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
        (pred["forecast_time"] <= forecast_cutoff) & (pred["label_available_time"] <= cutoff)
    ].copy()

    if eligible.empty:
        raise ValueError("No eligible prediction rows remain after applying the cutoff.")

    common_by_seed = {}

    for seed in sorted(runs["seed"].unique()):
        seed_runs = runs.loc[runs["seed"] == seed]

        prediction_sets = []

        for run_id in seed_runs["run_id"]:
            run_rows = eligible.loc[eligible["run_id"] == run_id]

            prediction_sets.append(set(run_rows["prediction_id"]))

        if not prediction_sets:
            continue

        common_ids = set.intersection(*prediction_sets)

        if not common_ids:
            raise ValueError(f"No common prediction instances remain for seed {seed}.")

        common_by_seed[seed] = common_ids

    eligible["common_sample"] = [
        prediction_id in common_by_seed.get(seed, set())
        for prediction_id, seed in zip(
            eligible["prediction_id"],
            eligible["seed"],
        )
    ]

    scored = eligible.loc[eligible["common_sample"]].copy()

    if scored.empty:
        raise ValueError("No common prediction rows remain after intersection.")

    scored["abs_error"] = (scored["y_true"] - scored["y_pred"]).abs()

    scored["squared_error"] = (scored["y_true"] - scored["y_pred"]) ** 2

    scored["persistence_abs_error"] = (scored["y_true"] - scored["y_pred_persistence"]).abs()

    scored["persistence_squared_error"] = (scored["y_true"] - scored["y_pred_persistence"]) ** 2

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

    metrics["persistence_rmse"] = np.sqrt(metrics.pop("persistence_mse"))

    run_merge_cols = [
        "run_id",
        "retrain_count",
        "initial_train_cpu_seconds",
        "retrain_cpu_seconds",
    ]
    for opt_col in ("accepted_count", "rejected_count"):
        if opt_col in runs.columns:
            run_merge_cols.append(opt_col)

    metrics = metrics.merge(
        runs[run_merge_cols],
        on="run_id",
        validate="one_to_one",
    )

    metrics["total_cpu_seconds"] = (
        metrics["initial_train_cpu_seconds"] + metrics["retrain_cpu_seconds"]
    )

    metrics["mae_delta_vs_persistence"] = metrics["mae"] - metrics["persistence_mae"]

    metrics["rmse_delta_vs_persistence"] = metrics["rmse"] - metrics["persistence_rmse"]

    metrics["mae_gain_vs_persistence"] = metrics["persistence_mae"] - metrics["mae"]

    # MAE gain vs. "No update" baseline and compute efficiency (including rejected retrains
    # already summed into retrain_cpu_seconds -> total_cpu_seconds).
    baseline_mae = (
        metrics.loc[metrics["policy"] == "No update", ["label_delay_hours", "seed", "mae"]]
        .rename(columns={"mae": "_no_update_mae"})
        .drop_duplicates(subset=["label_delay_hours", "seed"])
    )
    metrics = metrics.merge(
        baseline_mae,
        on=["label_delay_hours", "seed"],
        how="left",
    )
    metrics["mae_gain_vs_no_update"] = metrics["_no_update_mae"] - metrics["mae"]
    metrics["mae_gain_per_cpu_second"] = np.where(
        metrics["total_cpu_seconds"] > 0,
        metrics["mae_gain_vs_no_update"] / metrics["total_cpu_seconds"],
        np.nan,
    )
    metrics["mae_gain_per_retrain_cpu_second"] = np.where(
        metrics["retrain_cpu_seconds"] > 0,
        metrics["mae_gain_vs_no_update"] / metrics["retrain_cpu_seconds"],
        np.nan,
    )
    metrics = metrics.drop(columns=["_no_update_mae"])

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

    metrics = metrics.sort_values(["label_delay_hours", "policy", "seed"]).reset_index(drop=True)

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
        work["station_id"] = work["prediction_id"].map(parse_station_id)

    if "abs_error" not in work.columns:
        work["abs_error"] = (work["y_true"] - work["y_pred"]).abs()

    if "squared_error" not in work.columns:
        work["squared_error"] = (work["y_true"] - work["y_pred"]) ** 2

    if "persistence_abs_error" not in work.columns and "y_pred_persistence" in work.columns:
        work["persistence_abs_error"] = (work["y_true"] - work["y_pred_persistence"]).abs()

    if "persistence_squared_error" not in work.columns and "y_pred_persistence" in work.columns:
        work["persistence_squared_error"] = (work["y_true"] - work["y_pred_persistence"]) ** 2

    agg_spec = {
        "n_station_hours": ("prediction_id", "nunique"),
        "mae": ("abs_error", "mean"),
        "mse": ("squared_error", "mean"),
    }

    has_persistence = (
        "persistence_abs_error" in work.columns and "persistence_squared_error" in work.columns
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
        station["persistence_rmse"] = np.sqrt(station.pop("persistence_mse"))

    return station.sort_values(["label_delay_hours", "policy", "seed", "station_id"]).reset_index(
        drop=True
    )


def holm_adjust(p_values):
    count = len(p_values)

    if count == 0:
        return []

    adjusted = [float("nan")] * count

    valid = [(index, float(value)) for index, value in enumerate(p_values) if np.isfinite(value)]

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


def _paired_bootstrap_ci(first, second, *, n_resamples=10000, seed=42, alpha=0.05):
    """Return 95% paired bootstrap percentile CI for mean(first - second)."""
    diff = np.asarray(first, dtype=float) - np.asarray(second, dtype=float)
    n = len(diff)
    if n < 2 or n_resamples <= 0:
        return float("nan"), float("nan")
    if np.allclose(diff, 0.0, atol=1e-12, rtol=0.0):
        return 0.0, 0.0

    rng = np.random.default_rng(seed)
    # Chunk sampling so large station_hour arrays stay memory-bounded while honoring n_resamples
    chunk_size = max(1, min(n_resamples, 200000 // max(n, 1)))
    means = np.empty(n_resamples, dtype=float)
    offset = 0
    while offset < n_resamples:
        batch = min(chunk_size, n_resamples - offset)
        indices = rng.integers(0, n, size=(batch, n))
        means[offset : offset + batch] = diff[indices].mean(axis=1)
        offset += batch

    low, high = np.percentile(means, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return float(low), float(high)


def _classify_effect(mean_diff, p_holm, *, metric, tiny_mae_threshold=0.25):
    """Make statistically significant but practically tiny MAE differences explicit."""
    if not np.isfinite(p_holm) or p_holm >= 0.05:
        return "not_significant"
    if metric in ("mae", "abs_error") and np.isfinite(mean_diff):
        if abs(mean_diff) < tiny_mae_threshold:
            return f"significant_but_tiny (<{tiny_mae_threshold:.2f} MAE)"
        return "significant_meaningful"
    return "significant"


def _evaluate_unit_tests(
    frame,
    *,
    unit,
    block_col,
    metric_cols,
    n_resamples=10000,
    bootstrap_seed=42,
    tiny_mae_threshold=0.25,
):
    friedman_rows = []
    wilcoxon_rows = []

    for (delay, seed), group in frame.groupby(["label_delay_hours", "seed"]):
        policies = [policy for policy in POLICIES if policy in set(group["policy"])]

        if not policies:
            policies = sorted(group["policy"].unique().tolist())

        for metric in metric_cols:
            pivot = group.pivot_table(
                index=block_col,
                columns="policy",
                values=metric,
                aggfunc="mean",
            )

            policies_present = [policy for policy in policies if policy in pivot.columns]

            if not policies_present:
                continue

            pivot = pivot.dropna(subset=policies_present)

            n_blocks = len(pivot)

            vectors = [pivot[policy].to_numpy(dtype=float) for policy in policies_present]

            f_stat, f_p, f_note = _safe_friedman(vectors)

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
                    "significant_0_05": bool(np.isfinite(f_p) and f_p < 0.05),
                    "note": f_note,
                }
            )

            pair_records = []
            raw_p_values = []

            for pair_idx, (policy_a, policy_b) in enumerate(
                combinations(
                    policies_present,
                    2,
                )
            ):
                arr_a = pivot[policy_a].to_numpy(dtype=float)
                arr_b = pivot[policy_b].to_numpy(dtype=float)

                w_stat, w_p, w_note = _safe_wilcoxon(
                    arr_a,
                    arr_b,
                )

                mean_a = float(np.mean(arr_a)) if n_blocks else float("nan")
                mean_b = float(np.mean(arr_b)) if n_blocks else float("nan")
                mean_diff = float(np.mean(arr_a - arr_b)) if n_blocks else float("nan")
                pct_diff = (
                    float((mean_diff / mean_b) * 100.0)
                    if n_blocks and np.isfinite(mean_b) and abs(mean_b) > 1e-12
                    else float("nan")
                )
                ci_low, ci_high = _paired_bootstrap_ci(
                    arr_a,
                    arr_b,
                    n_resamples=n_resamples,
                    seed=bootstrap_seed + int(delay) * 100 + pair_idx,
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
                        "mean_a": mean_a,
                        "mean_b": mean_b,
                        "mean_diff_a_minus_b": mean_diff,
                        "pct_diff_a_minus_b": pct_diff,
                        "ci_95_low": ci_low,
                        "ci_95_high": ci_high,
                        "friedman_p_value": f_p,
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

                record["significant_0_05_holm"] = bool(np.isfinite(p_adj) and p_adj < 0.05)

                record["effect_assessment"] = _classify_effect(
                    record["mean_diff_a_minus_b"],
                    p_adj,
                    metric=metric,
                    tiny_mae_threshold=tiny_mae_threshold,
                )

                wilcoxon_rows.append(record)

    return friedman_rows, wilcoxon_rows


def build_policy_vs_no_update_table(wilcoxon_df):
    """Extract station-level MAE comparisons of each policy against 'No update'."""
    if wilcoxon_df.empty:
        return pd.DataFrame()

    subset = wilcoxon_df.loc[
        (wilcoxon_df["unit"] == "station")
        & (wilcoxon_df["metric"] == "mae")
        & ((wilcoxon_df["policy_a"] == "No update") | (wilcoxon_df["policy_b"] == "No update"))
    ].copy()

    if subset.empty:
        return pd.DataFrame()

    rows = []
    for _, row in subset.iterrows():
        if row["policy_b"] == "No update":
            policy = row["policy_a"]
            mae_policy = row["mean_a"]
            mae_no_update = row["mean_b"]
            diff = row["mean_diff_a_minus_b"]
            ci_low = row["ci_95_low"]
            ci_high = row["ci_95_high"]
        else:
            policy = row["policy_b"]
            mae_policy = row["mean_b"]
            mae_no_update = row["mean_a"]
            diff = -row["mean_diff_a_minus_b"]
            ci_low = -row["ci_95_high"]
            ci_high = -row["ci_95_low"]

        rows.append(
            {
                "label_delay_hours": int(row["label_delay_hours"]),
                "seed": int(row["seed"]),
                "policy": policy,
                "n_stations": int(row["n_blocks"]),
                "mae_policy": mae_policy,
                "mae_no_update": mae_no_update,
                "mae_diff_policy_minus_no_update": diff,
                "mae_gain_vs_no_update": -diff,
                "ci_95_low": ci_low,
                "ci_95_high": ci_high,
                "friedman_p_value": row["friedman_p_value"],
                "wilcoxon_p_raw": row["p_value_raw"],
                "wilcoxon_p_holm": row["p_value_holm"],
                "significant_0_05_holm": row["significant_0_05_holm"],
                "effect_assessment": row["effect_assessment"],
            }
        )

    order = {policy: idx for idx, policy in enumerate(POLICIES)}
    result = pd.DataFrame(rows)
    result["_ord"] = result["policy"].map(lambda p: order.get(p, 999))
    return (
        result.sort_values(["label_delay_hours", "seed", "_ord"])
        .drop(columns=["_ord"])
        .reset_index(drop=True)
    )


def run_statistical_tests(
    scored,
    station_metrics,
    *,
    stat_unit="both",
    n_resamples=10000,
    bootstrap_seed=42,
    tiny_mae_threshold=0.25,
):
    friedman_all = []
    wilcoxon_all = []

    if stat_unit in ("station", "both") and station_metrics is not None:
        f_rows, w_rows = _evaluate_unit_tests(
            station_metrics,
            unit="station",
            block_col="station_id",
            metric_cols=("mae", "rmse"),
            n_resamples=n_resamples,
            bootstrap_seed=bootstrap_seed,
            tiny_mae_threshold=tiny_mae_threshold,
        )

        friedman_all.extend(f_rows)
        wilcoxon_all.extend(w_rows)

    if stat_unit in ("station_hour", "both") and scored is not None:
        work = scored.copy()

        if "abs_error" not in work.columns:
            work["abs_error"] = (work["y_true"] - work["y_pred"]).abs()

        if "squared_error" not in work.columns:
            work["squared_error"] = (work["y_true"] - work["y_pred"]) ** 2

        f_rows, w_rows = _evaluate_unit_tests(
            work,
            unit="station_hour",
            block_col="prediction_id",
            metric_cols=("abs_error", "squared_error"),
            n_resamples=n_resamples,
            bootstrap_seed=bootstrap_seed,
            tiny_mae_threshold=tiny_mae_threshold,
        )

        friedman_all.extend(f_rows)
        wilcoxon_all.extend(w_rows)

    return (
        pd.DataFrame(friedman_all),
        pd.DataFrame(wilcoxon_all),
    )


def _tag_window(frame, window):
    if window and frame is not None and not frame.empty and "window" not in frame.columns:
        tagged = frame.copy()
        tagged.insert(0, "window", window)
        return tagged
    return frame


def run_stats_from_results_csv(
    results_path,
    output_dir,
    *,
    stat_unit,
    window=None,
    n_resamples=10000,
    bootstrap_seed=42,
    tiny_mae_threshold=0.25,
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

        _tag_window(station_df, window).to_csv(
            output_dir / "station_metrics.csv",
            index=False,
        )

        friedman_df, wilcoxon_df = run_statistical_tests(
            frame,
            station_df,
            stat_unit=stat_unit,
            n_resamples=n_resamples,
            bootstrap_seed=bootstrap_seed,
            tiny_mae_threshold=tiny_mae_threshold,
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
            raise ValueError("station_metrics.csv only supports --stat-unit station.")

        friedman_df, wilcoxon_df = run_statistical_tests(
            None,
            frame,
            stat_unit="station",
            n_resamples=n_resamples,
            bootstrap_seed=bootstrap_seed,
            tiny_mae_threshold=tiny_mae_threshold,
        )

    else:
        raise ValueError(
            "Unsupported results CSV schema. "
            "Expected scored_predictions.csv or station_metrics.csv."
        )

    vs_no_update_df = build_policy_vs_no_update_table(wilcoxon_df)

    friedman_df = _tag_window(friedman_df, window)
    wilcoxon_df = _tag_window(wilcoxon_df, window)
    vs_no_update_df = _tag_window(vs_no_update_df, window)

    friedman_df.to_csv(
        output_dir / "statistical_tests_friedman.csv",
        index=False,
    )

    wilcoxon_df.to_csv(
        output_dir / "statistical_tests_wilcoxon.csv",
        index=False,
    )

    vs_no_update_df.to_csv(
        output_dir / "policy_vs_no_update_ci.csv",
        index=False,
    )

    return friedman_df, wilcoxon_df, vs_no_update_df


def load_elec2_inputs(elec2_dir, *, block_size=336, threshold_policy="Threshold 0.2"):
    """Load Elec2 delayed_7712 predictions + run_metadata.json into evaluate.py schema."""
    elec2_path = Path(elec2_dir)
    pred_path = elec2_path / "development_predictions.csv"
    meta_path = elec2_path / "run_metadata.json"

    if not pred_path.exists() or not meta_path.exists():
        raise ValueError(
            f"Elec2 directory must contain development_predictions.csv and run_metadata.json: {elec2_path}"
        )

    policy_map = {
        "No update": "No update",
        "Weekly": "Weekly",
        "ADWIN 0.01": "Drift-triggered",
        "Hybrid": "Periodic + drift",
        threshold_policy: "Error-threshold",
    }

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    run_rows = []
    selected_run_ids = {}
    for entry in metadata:
        raw_policy = str(entry.get("policy", "")).strip()
        if raw_policy not in policy_map:
            continue
        mapped_policy = policy_map[raw_policy]
        run_id = str(entry["run_id"]).strip()
        selected_run_ids[run_id] = (
            mapped_policy,
            int(entry["delay_hours"]),
            int(entry.get("seed", 42)),
        )
        run_rows.append(
            {
                "run_id": run_id,
                "policy": mapped_policy,
                "label_delay_hours": int(entry["delay_hours"]),
                "seed": int(entry.get("seed", 42)),
                "retrain_count": int(entry["attempts"]),
                "accepted_count": int(entry["accepted"]),
                "rejected_count": int(entry["rejected"]),
                "initial_train_cpu_seconds": float(entry["initial_cpu"]),
                "retrain_cpu_seconds": float(entry["retraining_cpu"]),
            }
        )

    if not run_rows:
        raise ValueError("No matching Elec2 policy runs found in run_metadata.json.")

    runs = pd.DataFrame(run_rows)
    raw_pred = pd.read_csv(pred_path)
    require_columns(
        raw_pred,
        {"run_id", "sample_id", "actual", "prediction", "previous_label"},
        str(pred_path),
    )
    raw_pred["run_id"] = raw_pred["run_id"].astype(str).str.strip()
    raw_pred = raw_pred.loc[raw_pred["run_id"].isin(selected_run_ids)].copy()

    raw_pred["policy"] = raw_pred["run_id"].map(lambda rid: selected_run_ids[rid][0])
    raw_pred["label_delay_hours"] = raw_pred["run_id"].map(lambda rid: selected_run_ids[rid][1])
    raw_pred["seed"] = raw_pred["run_id"].map(lambda rid: selected_run_ids[rid][2])

    # Assign contiguous chronological blocks (e.g., 336 half-hour samples = 7 days)
    unique_samples = sorted(raw_pred["sample_id"].unique().tolist())
    sample_to_pos = {sid: idx for idx, sid in enumerate(unique_samples)}
    positions = raw_pred["sample_id"].map(sample_to_pos)
    block_ids = (positions // max(int(block_size), 1)).astype(int)

    base_time = pd.Timestamp("2000-01-01T00:00:00Z")
    forecast_times = base_time + pd.to_timedelta(positions * 30, unit="min")
    label_times = forecast_times + pd.to_timedelta(raw_pred["label_delay_hours"], unit="h")
    # Cutoff placed 72h after the last aligned Elec2 sample so all 7,712 pre-aligned samples pass
    cutoff = forecast_times.max() + pd.Timedelta(hours=72)

    pred = pd.DataFrame(
        {
            "run_id": raw_pred["run_id"],
            "policy": raw_pred["policy"],
            "label_delay_hours": raw_pred["label_delay_hours"].astype(int),
            "seed": raw_pred["seed"].astype(int),
            "prediction_id": [
                f"elec2_blk_{blk:02d}|{int(sid)}"
                for blk, sid in zip(block_ids, raw_pred["sample_id"], strict=True)
            ],
            "forecast_time": forecast_times,
            "label_available_time": label_times,
            "y_true": raw_pred["actual"].astype(float),
            "y_pred": raw_pred["prediction"].astype(float),
            "y_pred_persistence": raw_pred["previous_label"].astype(float),
        }
    )

    return pred, runs, cutoff


def main(argv=None):
    args = parse_args(argv)

    try:
        output_dir = Path(args.output_dir)

        if args.results_csv:
            friedman_df, wilcoxon_df, vs_no_update_df = run_stats_from_results_csv(
                Path(args.results_csv),
                output_dir,
                stat_unit=args.stat_unit,
                window=args.window,
                n_resamples=args.bootstrap_resamples,
                bootstrap_seed=args.bootstrap_seed,
                tiny_mae_threshold=args.tiny_mae_threshold,
            )

            print("=== Friedman omnibus test ===")
            print(
                friedman_df.to_string(
                    index=False,
                    float_format=lambda value: f"{value:.4f}",
                )
            )

            if not vs_no_update_df.empty:
                print("\n=== MAE difference vs. 'No update' with 95% station bootstrap CI ===")
                print(
                    vs_no_update_df.to_string(
                        index=False,
                        float_format=lambda value: f"{value:.4f}",
                    )
                )

            print("\n=== Wilcoxon pairwise tests (Holm-adjusted + 95% bootstrap CI) ===")
            print(
                wilcoxon_df.to_string(
                    index=False,
                    float_format=lambda value: f"{value:.4f}",
                )
            )

            print(f"\nStatistical CSV outputs saved to: {output_dir.resolve()}")

            return 0

        if args.elec2_dir:
            pred, runs, cutoff = load_elec2_inputs(
                args.elec2_dir,
                block_size=args.elec2_block_size,
                threshold_policy=args.elec2_threshold_policy,
            )
            if not args.window:
                args.window = "elec2_delayed_7712"
        else:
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
            n_resamples=args.bootstrap_resamples,
            bootstrap_seed=args.bootstrap_seed,
            tiny_mae_threshold=args.tiny_mae_threshold,
        )
        vs_no_update_df = build_policy_vs_no_update_table(wilcoxon_df)

        value_columns = [
            "n_scored",
            "mae",
            "rmse",
            "persistence_mae",
            "persistence_rmse",
            "mae_delta_vs_persistence",
            "rmse_delta_vs_persistence",
            "mae_gain_vs_persistence",
            "mae_gain_vs_no_update",
            "retrain_count",
            "initial_train_cpu_seconds",
            "retrain_cpu_seconds",
            "total_cpu_seconds",
            "mae_gain_per_cpu_second",
            "mae_gain_per_retrain_cpu_second",
        ]

        summary = metrics.groupby(
            ["policy", "label_delay_hours"],
            as_index=False,
        )[value_columns].mean()

        metrics_out = _tag_window(metrics, args.window)
        summary_out = _tag_window(summary, args.window)
        scored_out = _tag_window(scored, args.window)
        station_out = _tag_window(station_df, args.window)
        friedman_out = _tag_window(friedman_df, args.window)
        wilcoxon_out = _tag_window(wilcoxon_df, args.window)
        vs_no_update_out = _tag_window(vs_no_update_df, args.window)

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        metrics_out.to_csv(
            output_dir / "metrics_by_run.csv",
            index=False,
        )

        summary_out.to_csv(
            output_dir / "metrics_summary.csv",
            index=False,
        )

        scored_out.to_csv(
            output_dir / "scored_predictions.csv",
            index=False,
        )

        station_out.to_csv(
            output_dir / "station_metrics.csv",
            index=False,
        )

        friedman_out.to_csv(
            output_dir / "statistical_tests_friedman.csv",
            index=False,
        )

        wilcoxon_out.to_csv(
            output_dir / "statistical_tests_wilcoxon.csv",
            index=False,
        )

        vs_no_update_out.to_csv(
            output_dir / "policy_vs_no_update_ci.csv",
            index=False,
        )

        print(f"Beijing PM2.5 runs evaluated: {len(metrics)}")

        if args.window:
            print(f"Evaluation window: {args.window}")

        print(f"Experiment matrix: {len(metrics)} evaluated runs")

        print(f"Seed(s): {sorted(metrics['seed'].unique().tolist())}")

        print(f"Dataset end / label-availability cutoff (UTC): {cutoff}")

        print(f"Latest eligible forecast timestamp (UTC): {latest_forecast}")

        print("Forecast rule: exclude the final 72 forecast-hours for all label-delay settings.")

        print(
            "Common-sample rule: intersect prediction_id "
            "across all available policy/delay combinations per seed."
        )

        print(f"Scored prediction rows: {len(scored)}")

        print("\n=== Per-run metrics (including MAE gain per CPU second) ===")

        per_run_columns = [
            "policy",
            "label_delay_hours",
            "seed",
            "n_scored",
            "mae",
            "rmse",
            "persistence_mae",
            "mae_gain_vs_persistence",
            "mae_gain_vs_no_update",
            "retrain_count",
            "total_cpu_seconds",
            "mae_gain_per_cpu_second",
            "mae_gain_per_retrain_cpu_second",
        ]

        print(
            metrics[per_run_columns].to_string(
                index=False,
                float_format=lambda value: f"{value:.4f}",
            )
        )

        print("\n=== Descriptive summary by policy and label delay ===")

        print(
            summary.to_string(
                index=False,
                float_format=lambda value: f"{value:.4f}",
            )
        )

        print("\n=== Friedman omnibus test ===")

        print(
            friedman_out.to_string(
                index=False,
                float_format=lambda value: f"{value:.4f}",
            )
        )

        if not vs_no_update_out.empty:
            print("\n=== MAE difference vs. 'No update' with 95% station bootstrap CI ===")
            print(
                vs_no_update_out.to_string(
                    index=False,
                    float_format=lambda value: f"{value:.4f}",
                )
            )

        print("\n=== Wilcoxon pairwise tests (Holm-adjusted + 95% bootstrap CI) ===")

        print(
            wilcoxon_out.to_string(
                index=False,
                float_format=lambda value: f"{value:.4f}",
            )
        )

        print(f"\nCSV outputs saved to: {output_dir.resolve()}")

        return 0

    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
