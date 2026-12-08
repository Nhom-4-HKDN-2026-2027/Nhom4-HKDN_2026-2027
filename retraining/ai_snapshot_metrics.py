"""Export offline AI replay summaries as snapshots, not live events."""

from retraining.ai_monitoring import summarize_ai_replay


class AIReplaySnapshotMetrics:
    def __init__(self, meter):
        self._gauges = {
            "drift_events": meter.create_gauge(
                "ai_replay_drift_events",
                description="Detected drift events in the selected offline replay",
            ),
            "training_attempts": meter.create_gauge(
                "ai_replay_update_attempts",
                description="Training attempts in the selected offline replay",
            ),
            "initial_cpu_seconds": meter.create_gauge(
                "ai_replay_initial_cpu",
                unit="s",
                description="Initial training CPU in the selected offline replay",
            ),
            "update_attempt_cpu_seconds": meter.create_gauge(
                "ai_replay_update_attempt_cpu",
                unit="s",
                description="Offline training and candidate evaluation CPU",
            ),
        }
        self._outcomes = meter.create_gauge(
            "ai_replay_update_outcomes",
            description="Offline update outcomes; accepted does not mean promotion",
        )

    def record(self, result, *, model_name, environment="replay"):
        summary = summarize_ai_replay(result)
        attributes = {
            "model_name": model_name,
            "environment": environment,
            "dataset": summary["dataset"],
            "policy": summary["policy"],
            "source": "ai_replay_snapshot",
        }
        for name, value in attributes.items():
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Invalid {name}")

        for key, gauge in self._gauges.items():
            gauge.set(summary[key], dict(attributes))

        for outcome, key in (
            ("accepted", "accepted_experimental_updates"),
            ("rejected", "rejected_updates"),
            ("failed", "failed_updates"),
        ):
            self._outcomes.set(
                summary[key],
                {**attributes, "outcome": outcome},
            )
        return summary
