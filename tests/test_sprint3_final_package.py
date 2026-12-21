"""Check the real consolidated package and frozen research helper identities."""

import ast
import hashlib
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "models/reports/update_policies/sprint3-final"
SPEC = importlib.util.spec_from_file_location("final_package", PACKAGE / "reproduce.py")
final = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(final)


def test_real_sixty_run_matrix_and_attempt_accounting():
    frame = pd.read_csv(PACKAGE / "metrics_summary.csv")
    metadata = json.loads((PACKAGE / "run_metadata.json").read_text())
    assert len(frame) == frame.run_id.nunique() == len(metadata["runs"]) == 60
    assert frame.groupby("quarter").size().to_dict() == dict.fromkeys(["q1", "q2", "q3", "q4"], 15)
    assert frame.groupby(["quarter", "policy", "label_delay_hours"]).size().eq(1).all()
    assert frame.policy.nunique() == 5
    assert set(frame.label_delay_hours) == {0, 24, 72}
    assert frame.seed.eq(42).all()
    assert frame[
        ["retrain_count", "accepted_count", "rejected_count", "failed_count"]
    ].sum().tolist() == [373, 21, 352, 0]
    for profile in metadata["quarterly_protocol_profiles"]:
        assert profile["training_window_days"] == 365
        assert profile["validation_window_days"] == 7
        assert profile["minimum_training_samples"] == 720
        assert profile["forecast_horizon_hours"] == 1


def test_exact_four_file_package_checksums():
    assert {p.name for p in PACKAGE.iterdir() if p.is_file()} == {
        "metrics_summary.csv",
        "run_metadata.json",
        "SHA256SUMS",
        "reproduce.py",
    }
    assert final.verify(PACKAGE) == 4


def test_relocated_computation_matches_frozen_archive_ast():
    metadata = json.loads((PACKAGE / "run_metadata.json").read_text())
    nodes = {
        node.name: ast.dump(node, include_attributes=False)
        for node in ast.parse((PACKAGE / "reproduce.py").read_text()).body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    }
    assert len(metadata["relocated_helper_AST_sha256"]) == 19
    for name, expected in metadata["relocated_helper_AST_sha256"].items():
        assert hashlib.sha256(nodes[name].encode()).hexdigest() == expected


def test_complete_historical_restore_graph_and_repository_guard():
    metadata = json.loads((PACKAGE / "run_metadata.json").read_text())
    records = metadata["historical_recovery"]["files"]
    assert len(records) == len({r["path"] for r in records}) == 118
    assert sum(r.get("recovery_source") == "git" for r in records) == 12
    assert sum("historical_package" in r for r in records) == 20
    with pytest.raises(ValueError, match="outside this repository"):
        final.restore_historical(ROOT)


def test_intermediate_packages_are_archived_not_live_dependencies():
    for name in [
        "sprint3-readiness",
        "sprint3-q1-a",
        "sprint3-q1",
        "sprint3-annual",
        "sprint3-q1-error-threshold",
    ]:
        assert not (PACKAGE.parent / name).exists()
