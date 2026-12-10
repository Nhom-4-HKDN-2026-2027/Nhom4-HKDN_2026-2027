"""Monitoring summary for AI ReplayResult; no training or Registry changes."""

import math


def nonnegative_number(value, name):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"Invalid {name}")
    return float(value)


def summarize_ai_replay(result):
    events = tuple(result.retrain_events)
    attempt_ids = [event.attempt_id for event in events]
    if len(attempt_ids) != len(set(attempt_ids)):
        raise ValueError("Duplicate retraining attempt")

    cpu_values = []
    accepted = rejected = failed = 0

    for event in events:
        if not isinstance(event.training_succeeded, bool):
            raise ValueError("Invalid training_succeeded")
        if not isinstance(event.accepted, bool):
            raise ValueError("Invalid accepted")
        if event.accepted and not event.training_succeeded:
            raise ValueError("Accepted update cannot have failed training")

        cpu_values.append(nonnegative_number(event.cpu_seconds, "attempt CPU"))
        if hasattr(event, "outcome"):
            outcome = event.outcome
            if outcome not in {"accepted", "rejected", "failed"}:
                raise ValueError("Invalid outcome")
            if event.accepted != (outcome == "accepted"):
                raise ValueError("Outcome and accepted flag disagree")
            if not event.training_succeeded and outcome != "failed":
                raise ValueError("Failed training must have failed outcome")
        else:
            outcome = (
                "failed"
                if not event.training_succeeded
                else "accepted"
                if event.accepted
                else "rejected"
            )
        failed += outcome == "failed"
        accepted += outcome == "accepted"
        rejected += outcome == "rejected"

    attempt_cpu = math.fsum(cpu_values)
    declared_cpu = nonnegative_number(result.retraining_cpu_seconds, "retraining CPU")
    if not math.isclose(attempt_cpu, declared_cpu, rel_tol=1e-9, abs_tol=1e-8):
        raise ValueError("Retraining CPU accounting mismatch")

    return {
        "dataset": result.dataset,
        "policy": result.policy,
        "matched_predictions": len(result.predictions),
        "drift_events": len(result.drift_events),
        "training_attempts": len(events),
        "accepted_experimental_updates": accepted,
        "rejected_updates": rejected,
        "failed_updates": failed,
        "initial_cpu_seconds": nonnegative_number(
            result.initial_training_cpu_seconds, "initial CPU"
        ),
        "update_attempt_cpu_seconds": attempt_cpu,
        "cpu_scope": "training_and_candidate_evaluation",
    }
