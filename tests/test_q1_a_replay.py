"""Q1-A boundary checks using the tracked genuine Beijing sample, without fitting."""

import importlib.util
from datetime import timedelta
from pathlib import Path

import pandas as pd

from models.update_policies.beijing import prepare_features, to_beijing_stream

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "q1_a", ROOT / "models/reports/update_policies/sprint3-final/reproduce.py"
)
pilot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pilot)


def test_strict_cohort_uses_target_not_issuance(monkeypatch):
    raw = pd.read_csv(ROOT / "data/sample/beijing_multisite_features.csv")
    samples = to_beijing_stream(prepare_features(raw))
    cutoff = min(s.forecast_at for s in samples) + timedelta(days=2)
    monkeypatch.setattr(pilot, "CUTOFF", cutoff)
    selected = pilot.cohort(samples)
    assert selected
    assert max(s.forecast_at for s in selected) == cutoff - timedelta(hours=2)
    assert any(s.forecast_at == cutoff - timedelta(hours=1) for s in samples)
    assert all(s.forecast_at + timedelta(hours=1) < cutoff for s in selected)
    assert pilot.ids_sha(selected) != pilot.ids_sha(tuple(reversed(selected)))
