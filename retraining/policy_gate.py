"""Quality checks for the policy comparison experiment."""

import math


def passes_quality_gate(
    *,
    candidate_mae,
    candidate_rmse,
    persistence_mae,
    persistence_rmse,
    champion_mae,
    champion_rmse,
):
    values = (
        candidate_mae,
        candidate_rmse,
        persistence_mae,
        persistence_rmse,
        champion_mae,
        champion_rmse,
    )
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
        for value in values
    ):
        raise ValueError("Metrics must be finite nonnegative numbers")

    return (
        candidate_mae < persistence_mae
        and candidate_rmse < persistence_rmse
        and candidate_mae < champion_mae
        and candidate_mae <= champion_mae * 0.98
        and candidate_rmse <= champion_rmse * 1.01
    )
