"""Unit tests for evaluate.py (bootstrap CI determinism, gain sign conventions, optional policy)."""

import argparse

import numpy as np
import pandas as pd
import pytest

import evaluate


def _make_synthetic_inputs(policies, *, include_rejected_cpu=True):
    """Build deterministic synthetic predictions and runs DataFrames across 12 stations."""
    stations = [f"beijing_S{i:02d}" for i in range(12)]
    timestamps = pd.date_range("2016-01-01T00:00:00Z", periods=6, freq="h", tz="UTC")
    cutoff = pd.Timestamp("2016-01-10T00:00:00Z")

    # Known constant absolute errors per policy:
    # Persistence = 10.0, No update = 9.0, Weekly = 8.9 (better by +0.10),
    # Drift-triggered = 9.2 (worse than No update by -0.20),
    # Periodic + drift = 8.9, Error-threshold = 8.8
    error_by_policy = {
        "No update": 9.0,
        "Weekly": 8.9,
        "Drift-triggered": 9.2,
        "Periodic + drift": 8.9,
        "Error-threshold": 8.8,
    }
    cpu_by_policy = {
        "No update": (0, 5.0, 0.0),
        "Weekly": (4, 5.0, 20.0 if include_rejected_cpu else 10.0),
        "Drift-triggered": (2, 5.0, 10.0),
        "Periodic + drift": (6, 5.0, 30.0),
        "Error-threshold": (3, 5.0, 15.0),
    }

    pred_rows = []
    run_rows = []

    for delay in evaluate.DELAYS:
        for policy in policies:
            run_id = f"syn-d{delay}-{policy.lower().replace(' ', '_')}"
            retrain_count, init_cpu, retrain_cpu = cpu_by_policy[policy]
            run_rows.append(
                {
                    "run_id": run_id,
                    "policy": policy,
                    "label_delay_hours": delay,
                    "seed": 42,
                    "retrain_count": retrain_count,
                    "initial_train_cpu_seconds": init_cpu,
                    "retrain_cpu_seconds": retrain_cpu,
                }
            )
            policy_err = error_by_policy[policy]
            for s_idx, station in enumerate(stations):
                # Slight deterministic per-station variation so bootstrap CI is non-degenerate
                station_offset = (s_idx - 5.5) * 0.01
                for ts in timestamps:
                    y_true = 50.0
                    y_pred = y_true - (policy_err + station_offset)
                    y_pers = y_true - 10.0
                    pred_rows.append(
                        {
                            "run_id": run_id,
                            "policy": policy,
                            "label_delay_hours": delay,
                            "seed": 42,
                            "prediction_id": f"{station}|{ts.isoformat()}",
                            "forecast_time": ts,
                            "label_available_time": ts + pd.Timedelta(hours=1 + delay),
                            "y_true": y_true,
                            "y_pred": y_pred,
                            "y_pred_persistence": y_pers,
                        }
                    )

    return pd.DataFrame(pred_rows), pd.DataFrame(run_rows), cutoff


def test_bootstrap_ci_deterministic_with_seed_42():
    """Paired bootstrap CI with seed 42 is reproducible and flags tiny significant MAE diffs."""
    rng = np.random.default_rng(123)
    stations = [f"beijing_S{i:02d}" for i in range(12)]
    rows = []
    for station, base_mae in zip(stations, np.linspace(8.0, 12.0, 12), strict=True):
        noise = rng.normal(0.0, 0.01)
        for policy, shift in (
            ("No update", 0.0),
            ("Weekly", -0.10),
            ("Drift-triggered", -0.05),
            ("Periodic + drift", -0.10),
        ):
            rows.append(
                {
                    "policy": policy,
                    "label_delay_hours": 0,
                    "seed": 42,
                    "station_id": station,
                    "mae": base_mae + shift + (noise if policy != "No update" else 0.0),
                    "rmse": 15.0,
                }
            )
    station_df = pd.DataFrame(rows)

    _, wilcoxon_first = evaluate.run_statistical_tests(
        None,
        station_df,
        stat_unit="station",
        n_resamples=10000,
        bootstrap_seed=42,
        tiny_mae_threshold=0.25,
    )
    _, wilcoxon_second = evaluate.run_statistical_tests(
        None,
        station_df,
        stat_unit="station",
        n_resamples=10000,
        bootstrap_seed=42,
        tiny_mae_threshold=0.25,
    )

    pd.testing.assert_frame_equal(wilcoxon_first, wilcoxon_second)

    vs_no_update = evaluate.build_policy_vs_no_update_table(wilcoxon_first)
    weekly = vs_no_update.loc[vs_no_update["policy"] == "Weekly"].iloc[0]
    assert weekly["ci_95_low"] < weekly["mae_diff_policy_minus_no_update"] < weekly["ci_95_high"]
    assert weekly["ci_95_high"] < 0.0
    assert weekly["effect_assessment"] == "significant_but_tiny (<0.25 MAE)"


def test_gain_columns_sign_conventions_and_cpu_efficiency():
    """Positive gain means lower MAE than Persistence / No update; CPU efficiency reflects total CPU."""
    pred, runs, cutoff = _make_synthetic_inputs(evaluate.POLICIES)
    metrics, _, _ = evaluate.calculate(pred, runs, cutoff)

    d0 = metrics.loc[metrics["label_delay_hours"] == 0].set_index("policy")

    # Persistence MAE = 10.0; No update MAE = 9.0 -> gain vs persistence = +1.0
    assert d0.loc["No update", "mae_gain_vs_persistence"] == pytest.approx(1.0, abs=1e-6)
    assert d0.loc["No update", "mae_gain_vs_no_update"] == pytest.approx(0.0, abs=1e-6)
    assert d0.loc["No update", "mae_gain_per_cpu_second"] == pytest.approx(0.0, abs=1e-6)

    # Weekly MAE = 8.9 -> +1.1 vs persistence, +0.1 vs No update, total CPU = 25s -> +0.004 MAE/CPU-s
    assert d0.loc["Weekly", "mae_gain_vs_persistence"] == pytest.approx(1.1, abs=1e-6)
    assert d0.loc["Weekly", "mae_gain_vs_no_update"] == pytest.approx(0.1, abs=1e-6)
    assert d0.loc["Weekly", "mae_gain_per_cpu_second"] == pytest.approx(0.1 / 25.0, abs=1e-6)
    assert d0.loc["Weekly", "mae_gain_per_retrain_cpu_second"] == pytest.approx(
        0.1 / 20.0, abs=1e-6
    )

    # Drift-triggered MAE = 9.2 -> worse than No update (-0.2), negative gain per CPU second
    assert d0.loc["Drift-triggered", "mae_gain_vs_persistence"] == pytest.approx(0.8, abs=1e-6)
    assert d0.loc["Drift-triggered", "mae_gain_vs_no_update"] == pytest.approx(-0.2, abs=1e-6)
    assert d0.loc["Drift-triggered", "mae_gain_per_cpu_second"] == pytest.approx(
        -0.2 / 15.0, abs=1e-6
    )


def test_missing_error_threshold_policy_does_not_fail(tmp_path):
    """Running evaluate.py with only the 4 core policies (without Error-threshold) succeeds."""
    pred, runs, _ = _make_synthetic_inputs(evaluate.CORE_POLICIES)
    pred_path = tmp_path / "predictions.csv"
    runs_path = tmp_path / "runs.csv"
    pred.to_csv(pred_path, index=False)
    runs.to_csv(runs_path, index=False)

    args = argparse.Namespace(
        predictions=str(pred_path),
        runs=str(runs_path),
        allow_incomplete_matrix=False,
    )
    loaded_pred, loaded_runs = evaluate.load_inputs(args)
    assert set(loaded_runs["policy"]) == set(evaluate.CORE_POLICIES)
    assert "Error-threshold" not in set(loaded_runs["policy"])
    assert len(loaded_runs) == 12
    assert not loaded_pred.empty


def test_elec2_loader_and_unified_pipeline(tmp_path):
    """Elec2 loader maps all 5 policies and flows through calculate() + station/block bootstrap CI."""
    meta = []
    pred_rows = []
    policy_specs = [
        ("No update", "no-update", 0, 0, 0, 0.3, 0.0, 0.20),
        ("Weekly", "weekly", 10, 4, 6, 0.3, 1.5, 0.15),
        ("ADWIN 0.01", "adwin", 6, 3, 3, 0.3, 0.9, 0.14),
        ("Hybrid", "hybrid", 14, 5, 9, 0.3, 2.0, 0.15),
        ("Threshold 0.2", "thr02", 5, 2, 3, 0.3, 0.7, 0.16),
    ]
    n_samples = 60
    for delay in evaluate.DELAYS:
        for raw_policy, slug, att, acc, rej, init_cpu, ret_cpu, err_rate in policy_specs:
            run_id = f"syn-elec2-d{delay}-{slug}"
            meta.append(
                {
                    "run_id": run_id,
                    "policy": raw_policy,
                    "delay_hours": delay,
                    "seed": 42,
                    "attempts": att,
                    "accepted": acc,
                    "rejected": rej,
                    "initial_cpu": init_cpu,
                    "retraining_cpu": ret_cpu,
                }
            )
            n_wrong = int(round(n_samples * err_rate))
            for idx in range(n_samples):
                actual = float(idx % 2)
                pred_val = 1.0 - actual if idx < n_wrong else actual
                prev_val = 1.0 - actual if idx < 20 else actual
                pred_rows.append(
                    {
                        "run_id": run_id,
                        "sample_id": 1000 + idx,
                        "actual": actual,
                        "prediction": pred_val,
                        "previous_label": prev_val,
                    }
                )

    (tmp_path / "run_metadata.json").write_text(
        pd.Series(meta).to_json(orient="records"),
        encoding="utf-8",
    )
    pd.DataFrame(pred_rows).to_csv(tmp_path / "development_predictions.csv", index=False)

    pred, runs, cutoff = evaluate.load_elec2_inputs(tmp_path, block_size=10)
    metrics, scored, _ = evaluate.calculate(pred, runs, cutoff)
    station_df = evaluate.build_station_metrics(scored)
    _, wilcoxon_df = evaluate.run_statistical_tests(
        None,
        station_df,
        stat_unit="station",
        n_resamples=500,
        bootstrap_seed=42,
        tiny_mae_threshold=0.01,
    )

    assert len(metrics) == 15
    assert set(metrics["policy"]) == set(evaluate.POLICIES)
    assert "accepted_count" in metrics.columns
    d72 = metrics.loc[metrics["label_delay_hours"] == 72].set_index("policy")
    assert d72.loc["Drift-triggered", "mae_gain_vs_no_update"] > 0.0
    assert d72.loc["Drift-triggered", "mae_gain_per_cpu_second"] > 0.0
    assert not wilcoxon_df.empty


