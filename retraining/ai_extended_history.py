"""Validate RC2 extended history before database import."""

import csv
import math
import tempfile
from pathlib import Path

from retraining.policy_history_validation import COLUMNS, validate_history

EXTRA_COLUMNS = (
    "experiment_id",
    "execution_id",
    "run_id",
    "training_window_days",
    "rejected_updates",
    "failed_updates",
    "candidate_evaluation_cpu_seconds",
    "update_attempt_cpu_seconds",
    "drift_events",
)
EXTENDED_COLUMNS = (*COLUMNS, *EXTRA_COLUMNS)


def validate_extended_history(path, *, experiment_id, training_window_days):
    if training_window_days not in (90, 365):
        raise ValueError("Unsupported training window")

    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != EXTENDED_COLUMNS:
            raise ValueError("Unexpected extended-history columns")
        rows = list(reader)

    if not rows:
        raise ValueError("Empty extended history")

    runs = {}
    configurations = {}
    previous = {}

    for line, row in enumerate(rows, 2):
        try:
            if None in row or any(value is None for value in row.values()):
                raise ValueError("Wrong number of CSV fields")
            if row["experiment_id"] != experiment_id:
                raise ValueError("Experiment ID mismatch")
            if int(row["training_window_days"]) != training_window_days:
                raise ValueError("Training window mismatch")

            for name in ("run_id", "execution_id"):
                if not row[name].strip() or row[name] != row[name].strip():
                    raise ValueError(f"Invalid {name}")

            configuration = (row["policy"], int(row["delay_hours"]))
            identity = (row["run_id"], row["execution_id"])
            if configuration in configurations:
                if configurations[configuration] != identity:
                    raise ValueError("Multiple executions in one configuration")
            configurations[configuration] = identity

            metadata = (row["execution_id"], *configuration)
            if row["run_id"] in runs and runs[row["run_id"]] != metadata:
                raise ValueError("Run metadata changed")
            runs[row["run_id"]] = metadata

            counts = {}
            for name in (
                "training_attempts",
                "accepted_updates",
                "rejected_updates",
                "failed_updates",
                "drift_events",
            ):
                counts[name] = int(row[name])
                if counts[name] < 0:
                    raise ValueError(f"Negative {name}")

            outcomes = sum(
                counts[name] for name in ("accepted_updates", "rejected_updates", "failed_updates")
            )
            if outcomes != counts["training_attempts"]:
                raise ValueError("Outcome counts do not sum to attempts")

            cpu = {}
            for name in (
                "retrain_cpu_seconds",
                "candidate_evaluation_cpu_seconds",
                "update_attempt_cpu_seconds",
            ):
                if row[name] == "":
                    raise ValueError(f"Unavailable {name}; never substitute zero")
                cpu[name] = float(row[name])
                if not math.isfinite(cpu[name]) or cpu[name] < 0:
                    raise ValueError(f"Invalid {name}")

            components = cpu["retrain_cpu_seconds"] + cpu["candidate_evaluation_cpu_seconds"]
            if components > cpu["update_attempt_cpu_seconds"] + 1e-8:
                raise ValueError("Nested components exceed whole-attempt CPU")

            cumulative = (
                counts["rejected_updates"],
                counts["failed_updates"],
                counts["drift_events"],
                cpu["candidate_evaluation_cpu_seconds"],
                cpu["update_attempt_cpu_seconds"],
            )
            if configuration in previous:
                if any(new < old for new, old in zip(cumulative, previous[configuration])):
                    raise ValueError("Extended cumulative values decreased")
            previous[configuration] = cumulative
        except (ValueError, TypeError, OverflowError) as error:
            raise ValueError(f"Extended history line {line}: {error}") from error

    # Reuse the existing checks for timestamps, keys, errors and base counters.
    with tempfile.TemporaryDirectory(prefix="ai-history-validation-") as temporary:
        basic = Path(temporary) / "history.csv"
        with basic.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=COLUMNS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        validate_history(basic)

    return len(rows), len(runs)
