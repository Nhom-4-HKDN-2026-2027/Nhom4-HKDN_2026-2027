import hashlib
from io import BytesIO
from unittest.mock import Mock

import pytest
from botocore.exceptions import ClientError


def test_migration_retry_collision_and_readback(monkeypatch):
    from ingest import notebook_inputs as inputs

    blob = b"sample,label\r\n1,UP\r\n"
    other = b"sample,label\r\n2,DOWN\r\n"
    inputs_by_path = {"first.csv": blob, "second.csv": other}
    monkeypatch.setattr(
        inputs,
        "INPUTS",
        {key: (key, hashlib.sha256(data).hexdigest()) for key, data in inputs_by_path.items()},
    )
    monkeypatch.setattr(inputs, "_git_blob", inputs_by_path.__getitem__)
    objects = {}
    client = Mock()

    def head(*, Bucket, Key):
        if Key not in objects:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")

    def put(*, Bucket, Key, Body, IfNoneMatch):
        assert IfNoneMatch == "*" and Key not in objects
        if Key == "second.csv" and len(objects) == 1 and client.put_object.call_count == 2:
            raise ConnectionError("interrupted upload")
        objects[Key] = Body

    client.head_object.side_effect = head
    client.put_object.side_effect = put
    client.get_object.side_effect = lambda Bucket, Key: {"Body": BytesIO(objects[Key])}
    with pytest.raises(ConnectionError):
        inputs.migrate(client)
    assert objects == {"first.csv": blob}
    assert inputs.migrate(client) == ["second.csv"]
    assert objects == inputs_by_path
    assert inputs.migrate(client) == []
    objects["first.csv"] = b"divergent"
    with pytest.raises(ValueError, match="checksum"):
        inputs.migrate(client)
    assert objects["first.csv"] == b"divergent"


def test_corrupt_download_cannot_create_or_replace_cache(tmp_path, monkeypatch):
    from ingest import notebook_inputs as inputs

    data = b"original"
    key = "notebook_inputs/example.csv"
    monkeypatch.setattr(inputs, "INPUTS", {key: ("example.csv", hashlib.sha256(data).hexdigest())})
    client = Mock()
    monkeypatch.setattr(inputs, "create_client", lambda: client)
    target = tmp_path / "cache" / "original.csv"
    client.get_object.return_value = {"Body": BytesIO(b"bad")}
    with pytest.raises(ValueError, match="checksum"):
        inputs.cached_input(key, target)
    assert not target.exists()
    client.get_object.return_value = {"Body": BytesIO(data)}
    assert inputs.cached_input(key, target).read_bytes() == data
    assert inputs.cached_input(key, target) == target
    target.write_bytes(b"bad local")
    with pytest.raises(ValueError, match="checksum"):
        inputs.cached_input(key, target)
    assert target.read_bytes() == b"bad local"


def test_cache_preserves_file_created_during_download(tmp_path, monkeypatch):
    from ingest import notebook_inputs as inputs

    key = "notebook_inputs/example.csv"
    monkeypatch.setattr(
        inputs, "INPUTS", {key: ("example.csv", hashlib.sha256(b"valid").hexdigest())}
    )
    target = tmp_path / "cache.csv"

    def download(key):
        target.write_bytes(b"unexpected local file")
        return b"valid"

    monkeypatch.setattr(inputs, "read_input", download)
    with pytest.raises(ValueError, match="checksum"):
        inputs.cached_input(key, target)
    assert target.read_bytes() == b"unexpected local file"
