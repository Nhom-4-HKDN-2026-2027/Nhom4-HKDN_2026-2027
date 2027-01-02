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
    assert len(frame) == len(metadata["runs"]) == 60
    assert frame.window.nunique() == 4
    assert frame.groupby(["window", "policy", "label_delay_hours"]).size().eq(1).all()
    assert frame.policy.nunique() == 5
    assert set(frame.label_delay_hours) == {0, 24, 72}
    assert {r["seed"] for r in metadata["runs"]} == {42}
    assert frame.retrain_count.sum() == 391
    assert metadata["attempts_accepted_rejected_failed"] == [391, 22, 369, 0]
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
    assert len(metadata["relocated_helper_AST_sha256"]) == 16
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


def test_all_cloud_references_have_bucket_version_and_pinned_checksum():
    metadata = json.loads((PACKAGE / "run_metadata.json").read_text())
    catalog = {r["object_key"]: r for r in metadata["cloud_objects"]}
    assert len(catalog) == metadata["cloud_reference_audit"]["objects"]
    for key, record in catalog.items():
        assert record["bucket"] == "nhom4-data"
        assert key.startswith(record["version_prefix"])
        assert len(record["sha256"]) == 64
        assert int(record["sha256"], 16) >= 0
        assert record["bytes"] >= 0

    def check(value):
        if isinstance(value, dict):
            for child in value.values():
                check(child)
        elif isinstance(value, list):
            for child in value:
                check(child)
        elif isinstance(value, str) and value.startswith("reports/"):
            if value.endswith("/"):
                assert any(key.startswith(value) for key in catalog)
            else:
                assert value in catalog

    check(metadata)
    for record in metadata["historical_recovery"]["files"]:
        if record.get("recovery_source") == "git":
            assert "object_key" not in record
            assert record["git_path"] == record["path"]


def test_canonical_metadata_points_to_k2_and_preserves_run_origins():
    metadata = json.loads((PACKAGE / "run_metadata.json").read_text())
    prefix = "reports/update_policies/sprint3-final-k2-all12-20261226T134310Z/"
    assert metadata["canonical_evaluation_version"] == "sprint3-final-k2-all12-20261226"
    assert metadata["R2"]["prefix"] == prefix
    assert metadata["R2"]["root_manifest_sha256"] == (
        "1ab7ae6fb971d20d0c0f9dbb1dc4d97f8b4042e696588e6cb26ecd28cfcfe4bb"
    )
    assert metadata["R2"]["object_count"] == 342
    assert len(metadata["R2"]["published_package_snapshot"]["files"]) == 342
    assert metadata["canonical_package_inventory"]["prefix"] == prefix
    assert metadata["canonical_package_inventory"]["objects"] == 342
    assert metadata["prediction_records"] == 1_483_365
    assert "Historical frozen" in metadata["quarterly_protocol_profiles_scope"]
    assert metadata["evaluator"]["source_commit"] == "5260593aa54b8635f107fa671e36d3bedfa51d30"
    assert len(metadata["quarters"]) == 4
    for quarter in metadata["quarters"]:
        assert quarter["R2_prefix"].startswith(prefix)
        assert quarter["handoff_files"]["predictions.csv"]["object_key"].startswith(prefix)
        assert quarter["handoff_files"]["runs.csv"]["object_key"].startswith(prefix)
        assert quarter["new_k2_run_count"] == 6
        assert quarter["reused_compatible_run_count"] == 9

    origins = [run["provenance_class"] for run in metadata["runs"]]
    assert origins.count("new_k2_training") == 24
    assert origins.count("reused_compatible_historical") == 36
    reused = [
        run for run in metadata["runs"] if run["provenance_class"] == "reused_compatible_historical"
    ]
    assert all(run.get("source_base_checkpoint") and run.get("source_hashes") for run in reused)
    assert metadata["cloud_reference_audit"]["historical_missing_object_keys"] == [
        "reports/update_policies/sprint3-final/final-consolidation-20261221T160104Z/SHA256SUMS",
        "reports/update_policies/sprint3-final/final-consolidation-20261221T160104Z/metrics_summary.csv",
        "reports/update_policies/sprint3-final/final-consolidation-20261221T160104Z/reproduce.py",
        "reports/update_policies/sprint3-final/final-consolidation-20261221T160104Z/run_metadata.json",
    ]
    assert metadata["historical_package_versions"][
        "sprint3-final-final-consolidation-20261221T160104Z"
    ]["root_cause"].startswith("unknown")


def test_cloud_factory_delegates_to_approved_shared_storage(monkeypatch, tmp_path):
    import scripts.shared_data as shared

    monkeypatch.setattr(final, "ROOT", tmp_path)
    for name in ["SHARED_S3_ENDPOINT", "SHARED_S3_ACCESS_KEY", "SHARED_S3_SECRET_KEY"]:
        monkeypatch.setenv(name, "unit-test")
    monkeypatch.setenv("SHARED_S3_BUCKET", "nhom4-data")
    sentinel = object()
    monkeypatch.setattr(shared, "create_s3_client", lambda: sentinel)
    assert final.cloud_client() is sentinel


def test_shared_pull_rejects_corrupt_manifest_before_other_downloads(monkeypatch, tmp_path):
    from types import SimpleNamespace

    import scripts.shared_data as shared

    calls = []
    payload = (PACKAGE / "SHA256SUMS").read_bytes()
    monkeypatch.setattr(final, "cloud_client", object)

    def corrupt_manifest(argv, client, bucket):
        assert bucket == "nhom4-data"
        assert argv[0] == "pull"
        calls.append(argv)
        Path(argv[2]).write_bytes(payload + b"corruption-for-negative-test")

    monkeypatch.setattr(shared, "run_cli", corrupt_manifest)
    args = SimpleNamespace(
        prefix="reports/update_policies/evaluation-20261221T150814Z/",
        destination=tmp_path / "restored",
        manifest_sha256=hashlib.sha256(payload).hexdigest(),
    )
    with pytest.raises(ValueError, match="manifest checksum mismatch"):
        final.pull(args)
    assert len(calls) == 1


@pytest.mark.parametrize("unexpected", ["extra.csv", "__pycache__/unexpected.csv"])
def test_runtime_bytecode_is_not_an_artifact_but_other_extras_fail(tmp_path, unexpected):
    import py_compile
    import shutil

    for source in PACKAGE.iterdir():
        if source.is_file():
            shutil.copy2(source, tmp_path / source.name)
    cache = tmp_path / "__pycache__/reproduce.cpython-311.pyc"
    cache.parent.mkdir()
    py_compile.compile(str(tmp_path / "reproduce.py"), cfile=str(cache), doraise=True)
    assert final.verify(tmp_path) == 4
    extra = tmp_path / unexpected
    extra.parent.mkdir(parents=True, exist_ok=True)
    extra.write_bytes((PACKAGE / "metrics_summary.csv").read_bytes())
    with pytest.raises(ValueError, match="inventory differs"):
        final.verify(tmp_path)


def test_manifest_listed_bytecode_is_still_checksum_verified(tmp_path):
    import py_compile
    import shutil

    for source in PACKAGE.iterdir():
        if source.is_file():
            shutil.copy2(source, tmp_path / source.name)
    cache = tmp_path / "__pycache__/reproduce.cpython-311.pyc"
    cache.parent.mkdir()
    py_compile.compile(str(tmp_path / "reproduce.py"), cfile=str(cache), doraise=True)
    manifest = tmp_path / "SHA256SUMS"
    manifest.write_text(
        manifest.read_text()
        + hashlib.sha256(cache.read_bytes()).hexdigest()
        + "  __pycache__/reproduce.cpython-311.pyc\n"
    )
    assert final.verify(tmp_path) == 5
    cache.write_bytes(cache.read_bytes() + b"corruption-for-negative-test")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        final.verify(tmp_path)
