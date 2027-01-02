import pandas as pd
import pytest

from ingest.feature_contract import FEATURE_COLUMNS
from scripts import sync_sprint4_vietnam as adapter


def test_cache_isolated_and_repeatable(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    frame = pd.DataFrame(
        [["HN", "2026-01-02T00:00Z", 20.0, 25.0, 70.0, 2.0, 90.0, 0.0]], columns=FEATURE_COLUMNS
    )
    monkeypatch.setattr(adapter, "load_r2_observations_and_runs", lambda: (frame, [{}], 1))
    adapter.sync(cache)
    adapter.sync(cache)
    assert len(pd.read_parquet(cache / "date=2026-01-02/data.parquet")) == 1
    with pytest.raises(ValueError, match="empty monitoring"):
        adapter.sync(tmp_path)
    monkeypatch.setattr(adapter, "DEFAULT_OUTPUT_DIR", cache)
    with pytest.raises(ValueError, match="empty monitoring"):
        adapter.sync(cache)


def test_no_complete_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(adapter, "load_r2_observations_and_runs", lambda: (pd.DataFrame(), [], 0))
    with pytest.raises(ValueError, match="No complete"):
        adapter.sync(tmp_path)
    assert not list(tmp_path.iterdir())


def test_hourly_retry_and_delayed_label(tmp_path, monkeypatch):
    from scripts import capture_sprint4_serving as cap
    from scripts.export_sprint4_live import StationFeed
    from scripts.sprint4_vietnam_source import VietnamPartitions

    base = pd.Timestamp("2026-01-01T23:00Z")
    now = base + pd.Timedelta(minutes=70)
    data = pd.DataFrame([["HN", base, 16.0, 25.0, 70.0, 2.0, 90.0, 0.0]], columns=FEATURE_COLUMNS)
    loads = []

    def load():
        loads.append(len(data))
        return data, [{}], len(data)

    def predict(url, payload):
        if not available:
            raise TimeoutError
        return dict(
            status="success",
            predictions=[18],
            target_time=(pd.Timestamp(payload["timestamp"]) + cap.HOUR).isoformat(),
        )

    available = False
    monkeypatch.setattr(cap, "utc_now", lambda: now)
    monkeypatch.setattr(cap, "predict", predict)
    monkeypatch.setattr(adapter, "load_r2_observations_and_runs", load)
    monkeypatch.setattr(adapter, "inventory", lambda: len(data))
    job = adapter.HourlyMonitor(tmp_path, "url", 0)
    assert not job.tick()
    available = True
    assert job.tick() and job.tick()
    assert loads == [1]
    assert len(job.capture.seen) == 1
    feed = StationFeed(clock=lambda: now.timestamp())
    source = VietnamPartitions(tmp_path, feed, job.capture.path)
    source.poll()
    assert not feed.stats
    now += 2 * cap.HOUR
    assert job.tick()
    assert len(job.capture.seen) == 1
    data.loc[1] = ["HN", base + cap.HOUR, 20.0, 25.0, 70.0, 2.0, 90.0, 0.0]
    assert job.tick()
    source.poll()
    assert feed.stats == {"HN": (1, 2, 4)}
    job = adapter.HourlyMonitor(tmp_path, "url", 0)
    assert job.tick()
    assert len(job.capture.path.read_text().splitlines()) == 1

    def offline():
        raise ConnectionError("sensitive endpoint")

    monkeypatch.setattr(adapter, "inventory", offline)
    assert not job.tick()
    restored = StationFeed(clock=feed.clock)
    VietnamPartitions(tmp_path, restored, job.capture.path).poll()
    assert restored.stats == feed.stats


def test_poll_throttle(tmp_path, monkeypatch):
    polls = []
    monkeypatch.setattr(adapter, "inventory", lambda: polls.append(1) or frozenset())
    monkeypatch.setattr(adapter, "load_r2_observations_and_runs", lambda: (pd.DataFrame(), [], 0))
    job = adapter.HourlyMonitor(tmp_path, "url", 300)
    assert not job.tick()
    job.tick()
    assert polls == [1]
