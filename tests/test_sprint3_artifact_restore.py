"""Storage boundary checks using an existing genuine RC2 metrics artifact."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "sprint3_restore",
    ROOT / "models/reports/update_policies/sprint3-final/reproduce.py",
)
restore = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(restore)
SOURCE = ROOT / (
    "models/reports/update_policies/v1.1.0-rc.2/beijing/365d/evaluator/metrics_summary.csv"
)


def test_real_artifact_restore_and_idempotence(tmp_path):
    payload = SOURCE.read_bytes()
    record = {
        "path": "metrics_summary.csv",
        "bytes": len(payload),
        "sha256": restore.digest(payload),
    }
    restore.restore_bytes(tmp_path, record, payload)
    restore.restore_bytes(tmp_path, record, payload)
    assert (tmp_path / record["path"]).read_bytes() == payload
    with pytest.raises(ValueError, match="Checksum"):
        restore.restore_bytes(tmp_path, record, payload + b"corrupt")
    (tmp_path / record["path"]).write_bytes(b"interrupted download")
    with pytest.raises(ValueError, match="Checksum"):
        restore.restore_bytes(tmp_path, record, payload)


@pytest.mark.parametrize("relative", ["../escape", "/absolute", "nested/../../escape", "a\\b"])
def test_path_escape_rejected(tmp_path, relative):
    with pytest.raises(ValueError, match="Unsafe"):
        restore.target_path(tmp_path, relative)


def test_symlink_escape_rejected(tmp_path):
    (tmp_path / "link").symlink_to(tmp_path.parent, target_is_directory=True)
    with pytest.raises(ValueError, match="escapes"):
        restore.target_path(tmp_path, "link/escape")


@pytest.mark.parametrize("code", ["403", "500"])
def test_unknown_remote_state_never_uploads(code):
    from unittest.mock import Mock

    from botocore.exceptions import ClientError

    payload = SOURCE.read_bytes()
    record = {
        "path": str(SOURCE.relative_to(ROOT)),
        "bytes": len(payload),
        "sha256": restore.digest(payload),
        "object_key": "reports/update_policies/v1.1.0-rc.2/beijing/365d/evaluator/metrics_summary.csv",
    }
    client = Mock()
    client.head_object.side_effect = ClientError({"Error": {"Code": code}}, "HeadObject")
    with pytest.raises(ClientError):
        restore.migrate_one(client, ROOT, record)
    client.put_object.assert_not_called()


def test_conditional_put_and_download_verification():
    import io
    from unittest.mock import Mock

    from botocore.exceptions import ClientError

    payload = SOURCE.read_bytes()
    record = {
        "path": str(SOURCE.relative_to(ROOT)),
        "bytes": len(payload),
        "sha256": restore.digest(payload),
        "object_key": "reports/update_policies/v1.1.0-rc.2/beijing/365d/evaluator/metrics_summary.csv",
    }
    client = Mock()
    client.head_object.side_effect = ClientError({"Error": {"Code": "404"}}, "HeadObject")
    client.get_object.return_value = {"Body": io.BytesIO(payload)}
    restore.migrate_one(client, ROOT, record)
    assert client.put_object.call_args.kwargs["IfNoneMatch"] == "*"
    client.head_object.side_effect = None
    client.put_object.reset_mock()
    client.get_object.return_value = {"Body": io.BytesIO(payload)}
    restore.migrate_one(client, ROOT, record)
    client.put_object.assert_not_called()
