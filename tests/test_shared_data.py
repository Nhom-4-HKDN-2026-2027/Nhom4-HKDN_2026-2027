"""Unit tests for scripts/shared_data.py overwrite protection and CLI behavior."""

from unittest.mock import MagicMock

import pytest
from botocore.exceptions import ClientError

from scripts.shared_data import run_cli


def _client_error(code: str, status: int) -> ClientError:
    return ClientError(
        error_response={
            "Error": {"Code": code, "Message": code},
            "ResponseMetadata": {"HTTPStatusCode": status},
        },
        operation_name="HeadObject",
    )


def test_push_stops_when_remote_object_already_exists(tmp_path):
    local_file = tmp_path / "sample.parquet"
    local_file.write_text("data", encoding="utf-8")

    s3 = MagicMock()
    s3.head_object.return_value = {"ContentLength": 4}

    with pytest.raises(SystemExit, match="already exists"):
        run_cli(
            ["push", str(local_file), "raw/chiangmai/2026-11/sample.parquet"],
            s3_client=s3,
            bucket="nhom4-data",
        )

    s3.head_object.assert_called_once_with(
        Bucket="nhom4-data",
        Key="raw/chiangmai/2026-11/sample.parquet",
    )
    s3.upload_file.assert_not_called()


def test_push_uploads_when_remote_object_not_found(tmp_path):
    local_file = tmp_path / "sample.parquet"
    local_file.write_text("data", encoding="utf-8")

    s3 = MagicMock()
    s3.head_object.side_effect = _client_error("404", 404)

    run_cli(
        ["push", str(local_file), "raw/chiangmai/2026-11/sample.parquet"],
        s3_client=s3,
        bucket="nhom4-data",
    )

    s3.upload_file.assert_called_once_with(
        str(local_file),
        "nhom4-data",
        "raw/chiangmai/2026-11/sample.parquet",
    )


def test_push_propagates_non_404_errors(tmp_path):
    local_file = tmp_path / "sample.parquet"
    local_file.write_text("data", encoding="utf-8")

    s3 = MagicMock()
    s3.head_object.side_effect = _client_error("AccessDenied", 403)

    with pytest.raises(ClientError):
        run_cli(
            ["push", str(local_file), "raw/chiangmai/2026-11/sample.parquet"],
            s3_client=s3,
            bucket="nhom4-data",
        )

    s3.upload_file.assert_not_called()


def test_pull_and_list_commands(tmp_path, capsys):
    target_file = tmp_path / "nested" / "out.txt"
    s3 = MagicMock()
    paginator = MagicMock()
    paginator.paginate.return_value = [
        {"Contents": [{"Size": 123, "Key": "raw/chiangmai/2026-11/data.parquet"}]}
    ]
    s3.get_paginator.return_value = paginator

    run_cli(["list", "raw/chiangmai/"], s3_client=s3, bucket="nhom4-data")
    assert capsys.readouterr().out.strip() == "123 raw/chiangmai/2026-11/data.parquet"

    run_cli(
        ["pull", "raw/chiangmai/2026-11/data.parquet", str(target_file)],
        s3_client=s3,
        bucket="nhom4-data",
    )
    assert target_file.parent.exists()
    s3.download_file.assert_called_once_with(
        "nhom4-data",
        "raw/chiangmai/2026-11/data.parquet",
        str(target_file),
    )
