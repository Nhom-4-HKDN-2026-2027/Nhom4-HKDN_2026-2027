"""Export offline AI replay summaries as snapshots, not live events."""

from retraining.ai_monitoring import nonnegative_number, summarize_ai_replay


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
        for key, name in (
            ("fit_cpu_seconds", "ai_replay_update_fit_cpu"),
            ("candidate_evaluation_cpu_seconds", "ai_replay_candidate_evaluation_cpu"),
        ):
            self._gauges[key] = meter.create_gauge(
                name, unit="s", description="Historical CPU component nested in update-attempt CPU"
            )
        self._outcomes = meter.create_gauge(
            "ai_replay_update_outcomes",
            description="Offline update outcomes; accepted does not mean promotion",
        )

    @staticmethod
    def _context(experiment_id, training_window_days, delay_hours):
        values = (experiment_id, training_window_days, delay_hours)
        if all(value is None for value in values):
            return {}
        if any(value is None for value in values):
            raise ValueError("Supply experiment_id, training_window_days and delay_hours together")
        if (
            not isinstance(experiment_id, str)
            or not experiment_id.strip()
            or len(experiment_id) > 128
        ):
            raise ValueError("Invalid experiment_id")
        if type(training_window_days) is not int or training_window_days not in (90, 365):
            raise ValueError("Invalid training_window_days")
        if type(delay_hours) is not int or delay_hours not in (0, 24, 72):
            raise ValueError("Invalid delay_hours")
        return {
            "experiment_id": experiment_id,
            "training_window_days": training_window_days,
            "delay_hours": delay_hours,
        }

    def _publish(self, summary, *, model_name, environment, context):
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
        attributes.update(context)
        for key, gauge in self._gauges.items():
            if key in summary:
                gauge.set(summary[key], dict(attributes))
        for outcome, key in (
            ("accepted", "accepted_experimental_updates"),
            ("rejected", "rejected_updates"),
            ("failed", "failed_updates"),
        ):
            self._outcomes.set(summary[key], {**attributes, "outcome": outcome})
        return summary

    def record(
        self,
        result,
        *,
        model_name,
        environment="replay",
        experiment_id=None,
        training_window_days=None,
        delay_hours=None,
    ):
        context = self._context(experiment_id, training_window_days, delay_hours)
        return self._publish(
            summarize_ai_replay(result),
            model_name=model_name,
            environment=environment,
            context=context,
        )

    def record_history(self, row, *, model_name, environment="replay"):
        """Publish one validated RC2 cumulative row; initial CPU is unavailable here."""
        context = self._context(
            row["experiment_id"], int(row["training_window_days"]), int(row["delay_hours"])
        )
        summary = {"dataset": "beijing", "policy": row["policy"]}
        for target, column in (
            ("drift_events", "drift_events"),
            ("training_attempts", "training_attempts"),
            ("accepted_experimental_updates", "accepted_updates"),
            ("rejected_updates", "rejected_updates"),
            ("failed_updates", "failed_updates"),
        ):
            value = int(row[column])
            if value < 0:
                raise ValueError(f"Invalid {column}")
            summary[target] = value
        if (
            sum(
                summary[key]
                for key in ("accepted_experimental_updates", "rejected_updates", "failed_updates")
            )
            != summary["training_attempts"]
        ):
            raise ValueError("Outcome accounting mismatch")
        for target, column in (
            ("fit_cpu_seconds", "retrain_cpu_seconds"),
            ("candidate_evaluation_cpu_seconds", "candidate_evaluation_cpu_seconds"),
            ("update_attempt_cpu_seconds", "update_attempt_cpu_seconds"),
        ):
            summary[target] = nonnegative_number(float(row[column]), column)
        if (
            summary["fit_cpu_seconds"] + summary["candidate_evaluation_cpu_seconds"]
            > summary["update_attempt_cpu_seconds"] + 1e-8
        ):
            raise ValueError("Nested CPU exceeds whole-attempt CPU")
        return self._publish(
            summary, model_name=model_name, environment=environment, context=context
        )
