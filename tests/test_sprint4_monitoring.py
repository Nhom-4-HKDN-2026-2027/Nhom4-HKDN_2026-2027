import json
from pathlib import Path

import pytest

from scripts.export_sprint4_live import StationFeed
from scripts.import_sprint4_quarters import (
    DELAYS,
    HEADER,
    POLICIES,
    QUARTERS,
    check_summary,
    parse_table,
)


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
    metrics = list(feed.snapshot())
    assert sum(labels["station_id"] == "HN" for _, _, labels in metrics) == 9
    other = {k: v for k, v, labels in metrics if labels["station_id"] == "HCM"}
    assert other == ({"pending_hours": 1, "label_coverage_ratio": 0} if second == P else {})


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


def test_summary_accepts_report_rounding_and_rejects_stale_cpu():
    rows = {("2016_q1", 0, "Weekly"): (24785, 9.1342, 9.5499, 0.4157, -0.0292, 12, 81.96)}
    header = (
        "window,label_delay_hours,policy,n_scored,mae,persistence_mae,"
        "mae_gain_vs_persistence,mae_gain_vs_no_update,retrain_count,total_cpu_seconds"
    )
    line = "2016_q1,0,Weekly,24785,9.13421,9.54989,0.41568,-0.02921,12,81.964"
    check_summary(rows, [header, line])
    with pytest.raises(ValueError, match="total_cpu_seconds"):
        check_summary(rows, [header, line.replace("81.964", "82.01")])


@pytest.mark.parametrize(
    "case,reason",
    [
        ("missing", "Missing summary rows"),
        ("duplicate", "Duplicate or unexpected"),
        ("unknown", "Duplicate or unexpected"),
        ("header", "summary columns"),
        ("duplicate_header", "summary columns"),
        ("short", "Malformed"),
        ("nan", "Invalid summary metric"),
        ("negative", "Invalid summary metric"),
        ("different", "retrain_count"),
    ],
)
def test_bad_summary(case, reason):
    rows = {("2016_q1", 0, "Weekly"): (10, 1, 2, 1, 0, 1, 0)}
    header = (
        "window,label_delay_hours,policy,n_scored,mae,persistence_mae,"
        "mae_gain_vs_persistence,mae_gain_vs_no_update,retrain_count,total_cpu_seconds"
    )
    line = "2016_q1,0,Weekly,10,1,2,1,0,1,0"
    cases = {
        "missing": [header],
        "duplicate": [header, line, line],
        "unknown": [header, line.replace("Weekly", "Other")],
        "header": [header.replace("n_scored", "samples"), line],
        "duplicate_header": [header + ",mae", line + ",1"],
        "short": [header, line[:-2]],
        "nan": [header, line[:-1] + "NaN"],
        "negative": [header, line[:-1] + "-0.001"],
        "different": [header, line[:-3] + "2,0"],
    }
    with pytest.raises(ValueError, match=reason):
        check_summary(rows, cases[case])


def test_load_requires_matching_sources(monkeypatch, tmp_path):
    from scripts import import_sprint4_quarters as importer

    md = tmp_path / "report.md"
    md.write_text(report(), encoding="utf8")
    summary = tmp_path / "summary.csv"
    header = (
        "window,label_delay_hours,policy,n_scored,mae,persistence_mae,"
        "mae_gain_vs_persistence,mae_gain_vs_no_update,retrain_count,total_cpu_seconds"
    )
    lines = [f"{q},{d},{p},1234,9,10,1,0,1,1.20" for q, d, p in parse_table(report())]
    args = ["importer", str(md), "--load-local"]
    calls = []
    monkeypatch.setattr(importer, "load", lambda *a: calls.append(a))
    monkeypatch.setattr("sys.argv", args)
    with pytest.raises(SystemExit):
        importer.main()
    args.extend(["--summary", str(summary)])
    summary.write_text("\n".join([header, *lines]).replace("1.20", "2.20", 1), encoding="utf8")
    with pytest.raises(ValueError, match="total_cpu_seconds"):
        importer.main()
    assert not calls
    summary.write_text("\n".join([header, *lines]), encoding="utf-8-sig")
    importer.main()
    assert len(calls) == 1 and len(calls[0][0]) == 60


def test_coverage_tracks_unique_predictions(feed):
    def quality():
        return {
            name: v
            for name, v, labels in feed.snapshot()
            if labels.get("station_id") == "HN"
            and name in {"label_coverage_ratio", "pending_hours"}
        }

    feed.accept(dict(L, station_id="OTHER"))
    assert not list(feed.snapshot())
    feed.accept(P)
    feed.accept(P)
    assert quality() == {"pending_hours": 1, "label_coverage_ratio": 0}
    later = "2026-12-25T01:00:00Z"
    feed.accept(dict(P, event_time=L["target_time"], target_time=later))
    feed.accept(L)
    feed.accept(dict(L, actual=21), revision=True)
    assert quality() == {"pending_hours": 1, "label_coverage_ratio": 0.5}
    feed.accept(dict(L, target_time=later))
    assert quality() == {"pending_hours": 0, "label_coverage_ratio": 1}
