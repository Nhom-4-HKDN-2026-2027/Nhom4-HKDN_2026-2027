"""Add the persistence baseline to RC2 history without editing the released CSVs."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from retraining.policy_history_validation import COLUMNS, validate_history

POLICIES = {"No update", "Weekly", "Drift-triggered", "Periodic + drift"}


def with_persistence(history, predictions):
    result = [history]
    if set(history.policy) != POLICIES or set(predictions.policy) != POLICIES:
        raise ValueError("Expected four RC2 policies")
    if set(history.delay_hours) != set(predictions.label_delay_hours):
        raise ValueError("Different delay sets")
    for delay, rows in history.groupby("delay_hours"):
        subset = predictions.loc[predictions.label_delay_hours == delay]
        reference = None
        for policy in sorted(POLICIES):
            data = subset.loc[subset.policy == policy].set_index("prediction_id").sort_index()
            if data.empty or not data.index.is_unique or data.index.hasnans:
                raise ValueError("Missing or duplicate prediction IDs")
            labels = data[["label_available_time", "y_true", "y_pred_persistence"]]
            if reference is not None and not labels.equals(reference):
                raise ValueError("Policies must share IDs, labels, release times and persistence")
            reference = labels
            if not np.isfinite(data[["y_true", "y_pred", "y_pred_persistence"]]).all().all():
                raise ValueError("Non-finite prediction or label")
            ordered = data.sort_values("label_available_time")
            timeline = rows.loc[rows.policy == policy].sort_values("sim_time")
            if timeline.empty or not timeline.sim_time.equals(timeline.sim_time.drop_duplicates()):
                raise ValueError("Missing or duplicate policy history")
            ticks = pd.to_datetime(timeline.sim_time, utc=True)
            releases = pd.to_datetime(ordered.label_available_time, utc=True)
            if releases.isna().any() or not releases.is_monotonic_increasing:
                raise ValueError("Invalid release times")
            n = releases.searchsorted(ticks, side="right")
            if not np.array_equal(n, timeline.matched) or n[-1] != len(data):
                raise ValueError("History and released labels disagree")
            denominator = np.where(n == 0, np.nan, n)
            error = (ordered.y_pred - ordered.y_true).abs().to_numpy()
            if not np.allclose(
                np.r_[0, error.cumsum()][n] / denominator, timeline.mae, equal_nan=True, rtol=1e-8
            ):
                raise ValueError("History and prediction MAE disagree")
            if policy == "No update":
                baseline = (ordered.y_pred_persistence - ordered.y_true).to_numpy()
                result.append(
                    timeline.assign(
                        policy="Persistence",
                        mae=np.r_[0, np.abs(baseline).cumsum()][n] / denominator,
                        rmse=np.sqrt(np.r_[0, np.square(baseline).cumsum()][n] / denominator),
                        retrain_cpu_seconds=0,
                        training_attempts=0,
                        accepted_updates=0,
                    )
                )
    return pd.concat(result, ignore_index=True)[list(COLUMNS)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", type=int, choices=[90, 365], required=True)
    window = parser.parse_args().window
    root = Path("models/reports/update_policies/v1.1.0-rc.2")
    source = root / f"monitoring/policy_history_{window}d.csv"
    validate_history(source)
    predictions = pd.read_csv(root / f"beijing/{window}d/development_predictions.csv")
    output = Path(f"logs/rc2/policy_history_{window}d.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    with_persistence(pd.read_csv(source), predictions).to_csv(output, index=False)
    print(f"{output} - {validate_history(output)} rows")


if __name__ == "__main__":
    main()
