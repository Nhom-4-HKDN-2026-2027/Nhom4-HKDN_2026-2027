import json
from pathlib import Path

import pytest

from scripts.export_sprint4_live import StationFeed
from scripts.import_sprint4_quarters import DELAYS, HEADER, POLICIES, QUARTERS, parse_table


def report():
    header = (*HEADER, "CI", "p", "Assessment", "Retrains", "Total CPU (s)", "MAE gain / CPU (s)")
    body = [
        f"| {q} | {d}h | {p} | 1,234 | 9 | 10 | 1 | 0 | — | — | ok | 1 | 1.2 | 0 |"
        for q in QUARTERS
        for d in DELAYS
        for p in POLICIES
    ]
    return "\n".join(["|" + "|".join(header) + "|", "|:---|", *body])


def test_report():
    rows = parse_table(report())
    assert len(rows) == 60
    assert rows["2016_q2", 24, "Weekly"] == (1234, 9, 10, 1, 0, 1, 1.2)


@pytest.mark.parametrize(
    "old,new",
    [
        ("2016_q1", "2016_q2"),
        ("0h", "4h"),
        ("Weekly", "unknown"),
        ("1,234", "3"),
        ("1.2", "nan"),
        ("1.2", "-1"),
        ("Total CPU (s)", "Fit CPU"),
        (" 9 ", " 8 "),
    ],
)
def test_invalid_table(old, new):
    with pytest.raises(ValueError):
        parse_table(report().replace(old, new, 1))


def test_missing_run():
    with pytest.raises(ValueError):
        parse_table(report().rsplit("\n", 1)[0])


P = dict(
    kind="prediction",
    station_id="HN",
    event_time="2026-12-25T06:00:00+07:00",
    target_time="2026-12-25T07:00:00+07:00",
    prediction=18,
    current_pm25=13,
)
L = dict(kind="label", station_id="HN", target_time="2026-12-25T00:00:00Z", actual=20)


@pytest.fixture
def feed():
    from datetime import datetime

    return StationFeed(
        clock=lambda: datetime.fromisoformat("2026-12-26T00:00:00+00:00").timestamp()
    )


@pytest.mark.parametrize("first,second", [(P, L), (L, P)])
def test_alignment(feed, first, second):
    feed.accept(first)
    feed.accept(dict(second, station_id="HCM"))
    assert not feed.stats
    feed.accept(second)
    feed.accept(first)
    assert feed.stats == {"HN": (1, 2, 7)}
    assert len(list(feed.snapshot())) == 7


def test_late_label_does_not_replace_newer_hour(feed):
    feed.accept(P)
    feed.accept(dict(P, event_time=L["target_time"], target_time="2026-12-25T01:00:00Z"))
    feed.accept(dict(L, target_time="2026-12-25T01:00:00Z", actual=24))
    feed.accept(L)
    assert feed.latest["HN"][-1] == 24
    assert feed.stats["HN"] == (2, 8, 18)
    with pytest.raises(ValueError):
        feed.accept(dict(L, actual=25))


@pytest.mark.parametrize(
    "row",
    [
        dict(P, event_time=L["target_time"]),
        dict(P, prediction=float("nan")),
        dict(L, actual=-1),
        dict(L, target_time="2026-12-25T00:00:00"),
        dict(L, target_time="2026-12-27T00:00:00Z"),
        dict(L, target_time="2026-12-25T00:01:00Z"),
    ],
)
def test_bad_pair(feed, row):
    with pytest.raises(ValueError):
        feed.accept(row)


def test_watermark(feed):
    for ts in (L["target_time"], P["event_time"]):
        feed.accept(dict(kind="ingest", observed_at=ts, source="openaq"))
    assert feed.ingest["openaq"] == feed.clock() - 86400


def test_provisioned_panels():
    paths = list(Path("infra/observability/sprint4/dashboards").glob("*.json"))
    assert len(paths) == 3
    for path in paths:
        dash = json.loads(path.read_text(encoding="utf8"))
        assert path.stem == dash["uid"]
        for p in dash["panels"]:
            target = p["targets"][0]
            if "expr" in target:
                assert 'environment="$environment"' in target["expr"]
            else:
                assert "monitoring.s4_quarters" in target["rawSql"]
