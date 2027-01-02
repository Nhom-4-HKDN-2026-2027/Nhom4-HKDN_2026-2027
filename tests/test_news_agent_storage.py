from unittest.mock import MagicMock

import pandas as pd
import pytest

from news_agent.storage import save_calendar_parquet, upload_calendar_parquet


@pytest.fixture
def sample_calendar():
    return pd.DataFrame(
        [
            {
                "date": "2027-01-01",
                "city": "Hanoi",
                "type": "weather_alert",
                "name": "Hà Nội cảnh báo mưa lớn",
                "source": "rss:test",
                "source_url": "https://example.com/weather",
                "fetched_at_utc": "2027-01-01T06:00:00Z",
            },
            {
                "date": "2027-01-01",
                "city": "HCMC",
                "type": "event",
                "name": "TP.HCM tổ chức lễ hội",
                "source": "rss:test",
                "source_url": "https://example.com/event",
                "fetched_at_utc": "2027-01-01T06:00:00Z",
            },
        ]
    )


def test_save_calendar_parquet_creates_partition(sample_calendar, tmp_path):
    output = save_calendar_parquet(sample_calendar, tmp_path)

    assert output is not None
    assert output.parent.name == "dt=2027-01-01"
    assert output.exists()
    assert output.suffix == ".parquet"

    restored = pd.read_parquet(output)
    assert len(restored) == 2
    assert list(restored.columns) == list(sample_calendar.columns)


def test_save_calendar_parquet_returns_none_for_empty_frame(tmp_path):
    empty = pd.DataFrame(
        columns=[
            "date",
            "city",
            "type",
            "name",
            "source",
            "source_url",
            "fetched_at_utc",
        ]
    )

    assert save_calendar_parquet(empty, tmp_path) is None


def test_save_calendar_parquet_rejects_invalid_timestamp(tmp_path):
    frame = pd.DataFrame(
        [
            {
                "date": "2027-01-01",
                "city": "Hanoi",
                "type": "weather_alert",
                "name": "Test weather alert",
                "source": "rss:test",
                "source_url": "https://example.com/weather",
                "fetched_at_utc": "invalid-timestamp",
            }
        ]
    )

    with pytest.raises(ValueError, match="Invalid fetched_at_utc timestamp"):
        save_calendar_parquet(frame, tmp_path)


def test_upload_calendar_parquet_uses_expected_r2_key(sample_calendar, tmp_path, monkeypatch):
    local_file = save_calendar_parquet(sample_calendar, tmp_path)

    mock_client = MagicMock()

    monkeypatch.setenv("SHARED_S3_BUCKET", "test-bucket")

    monkeypatch.setattr(
        "news_agent.storage.create_s3_client",
        lambda: mock_client,
    )
    monkeypatch.setattr(
        "news_agent.storage.object_exists",
        lambda client, bucket, key: False,
    )

    object_key = upload_calendar_parquet(local_file)

    expected_key = f"raw/calendar/news_agent/dt=2027-01-01/{local_file.name}"

    assert object_key == expected_key
    mock_client.upload_file.assert_called_once_with(
        str(local_file),
        "test-bucket",
        expected_key,
    )


def test_upload_calendar_parquet_refuses_existing_object(sample_calendar, tmp_path, monkeypatch):
    local_file = save_calendar_parquet(sample_calendar, tmp_path)

    mock_client = MagicMock()

    monkeypatch.setenv("SHARED_S3_BUCKET", "test-bucket")

    monkeypatch.setattr(
        "news_agent.storage.create_s3_client",
        lambda: mock_client,
    )
    monkeypatch.setattr(
        "news_agent.storage.object_exists",
        lambda client, bucket, key: True,
    )

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        upload_calendar_parquet(local_file)

    mock_client.upload_file.assert_not_called()


def test_upload_calendar_parquet_rejects_missing_file(tmp_path):
    missing_file = tmp_path / "missing.parquet"

    with pytest.raises(FileNotFoundError):
        upload_calendar_parquet(missing_file)
