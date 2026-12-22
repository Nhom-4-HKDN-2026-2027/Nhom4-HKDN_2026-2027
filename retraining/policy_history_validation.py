"""Validate cumulative policy history before database import."""

import csv
import math
from datetime import datetime

COLUMNS = (
    "sim_time",
    "policy",
    "delay_hours",
    "matched",
    "mae",
    "rmse",
    "retrain_cpu_seconds",
    "training_attempts",
    "accepted_updates",
)


def validate_history(path):
    seen = set()
    previous = {}
    rows = 0

    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError("History columns must match the importer order")

        for line, row in enumerate(reader, start=2):
            try:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError("Wrong number of CSV fields")

                timestamp = datetime.fromisoformat(row["sim_time"].replace("Z", "+00:00"))
                if timestamp.utcoffset() is None:
                    raise ValueError("sim_time must include timezone")

                policy = row["policy"]
                if not policy.strip() or policy != policy.strip():
                    raise ValueError("Invalid policy")

                counts = {}
                for name in (
                    "delay_hours",
                    "matched",
                    "training_attempts",
                    "accepted_updates",
                ):
                    value = int(row[name])
                    if value < 0:
                        raise ValueError(f"Negative {name}")
                    counts[name] = value

                if counts["accepted_updates"] > counts["training_attempts"]:
                    raise ValueError("Accepted updates exceed attempts")

                cpu = float(row["retrain_cpu_seconds"])
                if not math.isfinite(cpu) or cpu < 0:
                    raise ValueError("Invalid CPU")

                for name in ("mae", "rmse"):
                    value = row[name]
                    if counts["matched"] == 0:
                        if value != "":
                            raise ValueError("Unmatched history must have empty errors")
                    else:
                        number = float(value)
                        if not math.isfinite(number) or number < 0:
                            raise ValueError(f"Invalid {name}")

                group = (policy, counts["delay_hours"])
                key = (timestamp, *group)
                if key in seen:
                    raise ValueError("Duplicate history key")
                seen.add(key)

                cumulative = (
                    counts["matched"],
                    counts["training_attempts"],
                    counts["accepted_updates"],
                    cpu,
                )
                if group in previous:
                    old_time, old_values = previous[group]
                    if timestamp <= old_time:
                        raise ValueError("History must be chronological per policy/delay")
                    if any(new < old for new, old in zip(cumulative, old_values)):
                        raise ValueError("Cumulative values must not decrease")

                previous[group] = timestamp, cumulative
                rows += 1
            except (ValueError, TypeError, OverflowError) as error:
                raise ValueError(f"History line {line}: {error}") from error

    if rows == 0:
        raise ValueError("History is empty")
    return rows
