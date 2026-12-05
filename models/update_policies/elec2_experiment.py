"""Controlled Elec2 policy comparison."""

import hashlib
import json
import random
from collections import Counter
from dataclasses import replace

import numpy as np
from river import drift

from models.update_policies.adapters import to_training_example
from models.update_policies.elec2 import (
    CALIBRATION_END,
    TRAIN_END,
    Elec2Trainer,
    load_elec2,
    select_learning_rate,
    with_label_delay,
)
from models.update_policies.evaluation import compare_results
from models.update_policies.policies import (
    DriftTriggeredPolicy,
    ErrorThresholdPolicy,
    HybridPolicy,
    NoUpdatePolicy,
    PeriodicPolicy,
)
from models.update_policies.replay import ReplayConfig, run_replay

SEED = 42

CONFIG = ReplayConfig(
    training_window_days=90,
    validation_window_days=7,
    min_training_samples=720,
    min_validation_samples=48,
)


def summarize(result):
    records = result.predictions

    accuracy = sum(r.prediction == r.actual for r in records) / len(records)

    recalls = {}

    for label in (0.0, 1.0):
        subset = [r for r in records if r.actual == label]

        recalls[str(int(label))] = (
            sum(r.prediction == r.actual for r in subset) / len(subset) if subset else None
        )

    balanced_accuracy = (
        sum(recalls.values()) / 2 if all(v is not None for v in recalls.values()) else None
    )

    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "recall": recalls,
        "raw_drift_events": len(result.drift_events),
        "retrain_attempts": result.retrain_count,
        "accepted_updates": result.accepted_updates,
        "rejected_updates": result.rejected_updates,
        "failed_updates": result.failed_updates,
        "total_cpu_seconds": result.total_cpu_seconds,
        "retraining_cpu_seconds": result.retraining_cpu_seconds,
        "retrain_reasons": dict(Counter(e.reason for e in result.retrain_events)),
        "drift_reasons": dict(Counter(e.reason for e in result.drift_events)),
    }


def threshold_policy(reference, window, ratio):
    return ErrorThresholdPolicy(
        reference_error=reference,
        window_size=window,
        degradation_ratio=ratio,
        min_training_samples=720,
    )


def adwin_policy(delta):
    return DriftTriggeredPolicy(
        detector_factory=lambda: drift.ADWIN(delta=delta),
        detector_name="ADWIN",
        cooldown_hours=24,
        min_training_samples=720,
    )


def ddm_policy():
    return DriftTriggeredPolicy(
        detector_factory=lambda: drift.binary.DDM(
            warm_start=100,
            warning_threshold=2.0,
            drift_threshold=3.0,
        ),
        detector_name="DDM",
        cooldown_hours=24,
        min_training_samples=720,
    )


def ranking(item):
    return (
        item["accuracy"],
        -item["retrain_attempts"],
    )


def run():
    random.seed(SEED)
    np.random.seed(SEED)

    samples = load_elec2()

    rate, rate_scores = select_learning_rate(samples)
    adapter = Elec2Trainer(rate)

    calibration_history = samples[:TRAIN_END]
    calibration_stream = samples[TRAIN_END:CALIBRATION_END]

    # Offline calibration reference, never use final-test labels.
    prefix = calibration_stream[:2000]

    model = adapter.fit(
        tuple(to_training_example(s, prefix[0].forecast_at) for s in calibration_history)
    )

    predictions = adapter.predict(
        model,
        tuple(s.features for s in prefix),
    )

    reference = sum(p != s.actual for p, s in zip(predictions, prefix, strict=True)) / len(prefix)

    assert reference > 0

    print("Reference error:", reference, flush=True)

    threshold_trials = []

    for window in (100, 250, 500):
        for ratio in (0.10, 0.20, 0.30):
            result = run_replay(
                adapter,
                threshold_policy(reference, window, ratio),
                calibration_history,
                calibration_stream,
                CONFIG,
            )

            row = {
                "window": window,
                "degradation_ratio": ratio,
                **summarize(result),
            }

            threshold_trials.append(row)

            print(
                "Threshold calibration:",
                window,
                ratio,
                row["accuracy"],
                row["retrain_attempts"],
                flush=True,
            )

    selected_threshold = max(threshold_trials, key=ranking)

    adwin_trials = []

    for delta in (0.01, 0.002, 0.0005):
        result = run_replay(
            adapter,
            adwin_policy(delta),
            calibration_history,
            calibration_stream,
            CONFIG,
        )

        row = {"delta": delta, **summarize(result)}
        adwin_trials.append(row)

        print(
            "ADWIN calibration:",
            delta,
            row["accuracy"],
            row["raw_drift_events"],
            flush=True,
        )

    selected_adwin = max(adwin_trials, key=ranking)

    locked = {
        "seed": SEED,
        "learning_rate": rate,
        "reference_error": reference,
        "error_window": selected_threshold["window"],
        "degradation_ratio": selected_threshold["degradation_ratio"],
        "adwin_delta": selected_adwin["delta"],
        "ddm_warm_start": 100,
        "ddm_warning_threshold": 2.0,
        "ddm_drift_threshold": 3.0,
        "training_window_days": 90,
        "validation_window_days": 7,
        "periodic_interval_days": 7,
        "drift_cooldown_hours": 24,
    }

    locked_bytes = json.dumps(locked, sort_keys=True).encode()

    config_hash = hashlib.sha256(locked_bytes).hexdigest()

    print("LOCKED CONFIG:", locked, flush=True)
    print("CONFIG SHA256:", config_hash, flush=True)

    history = samples[:CALIBRATION_END]
    stream = samples[CALIBRATION_END:]

    policies = {
        "no_update": NoUpdatePolicy(),
        "periodic": PeriodicPolicy(
            start_at=stream[0].forecast_at,
            interval_days=7,
            min_training_samples=720,
        ),
        "error_threshold": threshold_policy(
            reference,
            locked["error_window"],
            locked["degradation_ratio"],
        ),
        "adwin": adwin_policy(locked["adwin_delta"]),
        "ddm": ddm_policy(),
    }

    results = {}
    summaries = {}

    for name, policy in policies.items():
        print("Final evaluation:", name, flush=True)

        result = run_replay(adapter, policy, history, stream, CONFIG)

        results[name] = result
        summaries[name] = summarize(result)

        assert result.failed_updates == 0, (name, summaries[name])

    compare_results(tuple(results.values()))

    assert len({r.initial_fingerprint for r in results.values()}) == 1

    frozen = results["no_update"]

    assert frozen.retrain_count == 0
    assert frozen.initial_fingerprint == frozen.final_fingerprint

    assert locked_bytes == json.dumps(locked, sort_keys=True).encode()

    # Detector comparison on a common frozen reference stream.
    detectors = {
        "ADWIN": drift.ADWIN(delta=locked["adwin_delta"]),
        "DDM": drift.binary.DDM(
            warm_start=100,
            warning_threshold=2.0,
            drift_threshold=3.0,
        ),
    }

    reference_events = {name: [] for name in detectors}

    for record in frozen.predictions:
        error = int(record.prediction != record.actual)

        for name, detector in detectors.items():
            detector.update(error)

            if detector.drift_detected:
                reference_events[name].append(record.sample_id)

    report = {
        "configuration": locked,
        "configuration_sha256": config_hash,
        "learning_rate_scores": rate_scores,
        "threshold_calibration": threshold_trials,
        "adwin_calibration": adwin_trials,
        "evaluation_rows": len(stream),
        "previous_label_accuracy": sum(s.baseline == s.actual for s in stream) / len(stream),
        "policies": summaries,
        "common_reference_drift_counts": {
            name: len(events) for name, events in reference_events.items()
        },
        "common_reference_drift_sample_ids": reference_events,
        "limitations": [
            "Clock is simulated, not verified historical time.",
            "Reference error is estimated during offline calibration.",
            "Reference model is trained on 10000 observations;",
            "final initial model is refitted on 20000 observations.",
            "Calibration scores are not independent test scores.",
            "Detector alerts are not ground-truth drift labels.",
        ],
    }

    return report


def classification_metrics(actual, predicted):
    """Binary metrics; positive class UP; undefined precision/recall is zero."""
    pairs = tuple(zip(actual, predicted, strict=True))
    if not pairs or any(a not in (0, 1) or p not in (0, 1) for a, p in pairs):
        raise ValueError("Invalid classification population")
    tp = sum(a == p == 1 for a, p in pairs)
    tn = sum(a == p == 0 for a, p in pairs)
    fp = sum(a == 0 and p == 1 for a, p in pairs)
    fn = sum(a == 1 and p == 0 for a, p in pairs)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "accuracy": (tp + tn) / len(pairs),
        "precision": precision,
        "recall": recall,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def run_delayed_development(samples):
    """Run the calibration-period matrix, never the held-out final period."""
    random.seed(SEED)
    np.random.seed(SEED)
    # Fixed settings from previous Task 2 calibration; no new tuning.
    rate = 0.01
    delta = 0.01
    first = samples[TRAIN_END].forecast_at
    end = samples[CALIBRATION_END].forecast_at
    source = samples[:CALIBRATION_END]
    reference = None
    rows = []
    diagnostics = []
    drift_points = []
    for delay in (0, 24, 72):
        delayed = with_label_delay(source, delay)
        history = tuple(s for s in delayed[:TRAIN_END] if s.label_available_at <= first)
        pending = tuple(s for s in delayed[:TRAIN_END] if s.label_available_at > first)
        stream = delayed[TRAIN_END:]
        config = replace(CONFIG, elec2_label_delay_hours=delay)
        policies = (
            ("No update", NoUpdatePolicy()),
            ("Weekly", PeriodicPolicy(start_at=first, interval_days=7, min_training_samples=720)),
            ("Drift-triggered", adwin_policy(delta)),
            (
                "Periodic + drift",
                HybridPolicy(
                    start_at=first,
                    interval_days=7,
                    detector_factory=lambda: drift.ADWIN(delta=delta),
                    detector_name="ADWIN",
                    cooldown_hours=24,
                    min_training_samples=720,
                ),
            ),
        )
        common_ids = tuple(
            s.sample_id
            for s in stream
            if s.forecast_at < end - 144 * (stream[1].forecast_at - stream[0].forecast_at)
        )
        common_set = set(common_ids)
        lookup = {s.sample_id: s for s in delayed}
        for name, policy in policies:
            print(f"ELEC2 DEVELOPMENT | {name} | delay={delay}", flush=True)
            result = run_replay(
                Elec2Trainer(rate),
                policy,
                history,
                stream,
                config,
                pending_history=pending,
                replay_end_exclusive=end,
            )
            assert result.failed_updates == 0
            assert result.sample_ids == tuple(
                s.sample_id for s in stream if s.label_available_at < end
            )
            records = tuple(p for p in result.predictions if p.sample_id in common_set)
            assert tuple(p.sample_id for p in records) == common_ids
            population = tuple((p.sample_id, p.forecast_at, p.actual) for p in records)
            if reference is None:
                reference = population
            else:
                assert population == reference
            actual = tuple(p.actual for p in records)
            row = {
                "policy": name,
                "label_delay_hours": delay,
                "seed": SEED,
                "common_samples": len(records),
                "released_samples": len(result.predictions),
                "initial_training_samples": len(history),
                "pending_history_samples": len(pending),
                "initial_training_start": history[0].forecast_at.isoformat(),
                "initial_training_end": history[-1].forecast_at.isoformat(),
                "initial_latest_label": max(s.label_available_at for s in history).isoformat(),
                "metrics": classification_metrics(actual, tuple(p.prediction for p in records)),
                "baseline_metrics": classification_metrics(
                    actual, tuple(p.baseline_prediction for p in records)
                ),
                "retrain_count": result.retrain_count,
                "accepted_updates": result.accepted_updates,
                "rejected_updates": result.rejected_updates,
                "failed_updates": result.failed_updates,
                "drift_count": len(result.drift_events),
                "initial_training_cpu_seconds": result.initial_training_cpu_seconds,
                "retraining_cpu_seconds": result.retraining_cpu_seconds,
                "total_cpu_seconds": result.total_cpu_seconds,
            }
            assert result.retrain_count == result.accepted_updates + result.rejected_updates
            if name == "No update":
                assert result.retrain_count == 0
            for event in result.retrain_events:
                assert not set(event.training_ids) & set(event.validation_ids)
                train = [lookup[i] for i in event.training_ids]
                validation = [lookup[i] for i in event.validation_ids]
                assert max(s.label_available_at for s in train + validation) <= event.timestamp
                diagnostics.append(
                    {
                        "policy": name,
                        "delay_hours": delay,
                        "timestamp": event.timestamp.isoformat(),
                        "attempt_id": event.attempt_id,
                        "train_samples": len(train),
                        "validation_samples": len(validation),
                        "train_start": train[0].forecast_at.isoformat(),
                        "train_end": train[-1].forecast_at.isoformat(),
                        "validation_start": validation[0].forecast_at.isoformat(),
                        "validation_end": validation[-1].forecast_at.isoformat(),
                        "accepted": event.accepted,
                        "reason": event.reason,
                        "cpu_seconds": event.cpu_seconds,
                    }
                )
            for event in result.drift_events:
                assert event.timestamp < end
                assert all(
                    lookup[i].label_available_at == event.timestamp for i in event.sample_ids
                )
                drift_points.append(
                    {
                        "policy": name,
                        "delay_hours": delay,
                        "timestamp": event.timestamp.isoformat(),
                        "sample_ids": event.sample_ids,
                        "detector": event.detector,
                        "trigger_retraining": event.trigger_retraining,
                        "reason": event.reason,
                    }
                )
            rows.append(row)
            print(json.dumps(row), flush=True)
    assert len(rows) == 12
    assert len(reference) == 9856
    return {
        "development_only": True,
        "official_result": False,
        "clock": "simulated_30_minute",
        "learning_rate": rate,
        "adwin_delta": delta,
        "start": first.isoformat(),
        "end_exclusive": end.isoformat(),
        "common_population_sha256": hashlib.sha256(
            json.dumps([x[0] for x in reference]).encode()
        ).hexdigest(),
        "results": rows,
        "training_diagnostics": diagnostics,
        "drift_points": drift_points,
    }
