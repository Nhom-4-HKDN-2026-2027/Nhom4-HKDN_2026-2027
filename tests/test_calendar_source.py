"""Offline unit tests for the config-driven calendar data source."""

from __future__ import annotations

import datetime
from pathlib import Path

import pandas as pd
import pytest

from ingest.calendar_contract import (
    CALENDAR_COLUMNS,
    join_calendar_events,
    utc_to_local_date,
)
from ingest.sources import load_calendar

CONFIG = Path("ingest/sources.toml")


def _write_toml(path: Path, seed_csv: Path, extra_dir: Path | None = None) -> Path:
    lines = [
        "[sources.cal]",
        'adapter = "calendar"',
        f'seed_csv = "{seed_csv}"',
    ]
    if extra_dir is not None:
        lines.append(f'extra_dir = "{extra_dir}"')
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _make_row(
    date: object = "2026-12-28",
    city: str = "Hanoi",
    event_type: str = "event",
    name: str = "Marathon",
    source: str = "rss:vnexpress",
    source_url: object = "https://example.com/article",
    fetched_at_utc: object = "2026-12-28T03:00:00Z",
) -> dict[str, object]:
    return {
        "date": date,
        "city": city,
        "type": event_type,
        "name": name,
        "source": source,
        "source_url": source_url,
        "fetched_at_utc": fetched_at_utc,
    }


def _write_seed(tmp_path: Path, rows: list[dict[str, object]] | None = None) -> Path:
    seed = tmp_path / "seed.csv"
    data = (
        rows
        if rows is not None
        else [
            _make_row(
                date="2026-01-01",
                city="Hanoi",
                event_type="holiday",
                name="New Year",
                source="seed:vn_holidays",
                source_url="",
                fetched_at_utc="",
            ),
            _make_row(
                date="2026-04-30",
                city="HCMC",
                event_type="holiday",
                name="Reunification Day",
                source="seed:vn_holidays",
                source_url="",
                fetched_at_utc="",
            ),
        ]
    )
    frame = pd.DataFrame(data, columns=CALENDAR_COLUMNS)
    frame.to_csv(seed, index=False)
    return seed


def test_load_calendar_seed_from_sources_toml():
    frame = load_calendar("calendar", CONFIG)
    assert list(frame.columns) == CALENDAR_COLUMNS
    assert all(str(dtype) == "string" for dtype in frame.dtypes)
    assert len(frame) == 205
    assert frame["city"].value_counts().to_dict() == {
        "Beijing": 108,
        "ChiangMai": 45,
        "Hanoi": 26,
        "HCMC": 26,
    }
    assert not frame.duplicated(subset=["date", "city"]).any()
    assert set(frame["type"].unique()) == {"holiday"}
    for col in CALENDAR_COLUMNS[:5]:
        assert not frame[col].isna().any()
    assert frame["source_url"].isna().all()
    assert frame["fetched_at_utc"].isna().all()

    years_by_city = frame.groupby("city")["date"].apply(lambda s: sorted(set(s.str[:4]))).to_dict()
    assert years_by_city == {
        "Beijing": ["2014", "2015", "2016", "2017"],
        "ChiangMai": ["2026", "2027"],
        "HCMC": ["2026", "2027"],
        "Hanoi": ["2026", "2027"],
    }


def test_load_calendar_filters_date_and_cities():
    bj_2016 = load_calendar(
        "calendar",
        CONFIG,
        start_date="2016-01-01",
        end_date="2016-12-31",
        cities=["Beijing"],
    )
    assert len(bj_2016) == 29
    assert set(bj_2016["city"]) == {"Beijing"}
    assert set(bj_2016["date"].str[:4]) == {"2016"}

    vn_2026 = load_calendar(
        "calendar",
        CONFIG,
        start_date="2026-01-01",
        end_date="2026-12-31",
        cities=["Hanoi", "HCMC"],
    )
    assert len(vn_2026) == 24
    assert set(vn_2026["city"]) == {"Hanoi", "HCMC"}

    empty_day = load_calendar(
        "calendar",
        CONFIG,
        start_date="2026-07-15",
        end_date="2026-07-15",
        cities=["Hanoi"],
    )
    assert empty_day.empty
    assert list(empty_day.columns) == CALENDAR_COLUMNS
    assert all(str(dtype) == "string" for dtype in empty_day.dtypes)

    with pytest.raises(ValueError, match="start_date"):
        load_calendar("calendar", CONFIG, start_date="2026-12-31", end_date="2026-01-01")
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        load_calendar("calendar", CONFIG, start_date="2026/01/01")
    with pytest.raises(ValueError, match="not a string"):
        load_calendar("calendar", CONFIG, cities="Hanoi")


def test_calendar_rejects_duplicate_date_city(tmp_path, caplog):
    dup_rows = [
        _make_row(date="2026-01-01", city="Hanoi", event_type="holiday", name="A"),
        _make_row(date="2026-01-01", city="Hanoi", event_type="event", name="B"),
    ]
    dup_seed = _write_seed(tmp_path, dup_rows)
    config = _write_toml(tmp_path / "seed_dup.toml", dup_seed)
    caplog.clear()
    with pytest.raises(ValueError, match="(?i)duplicate"):
        load_calendar("cal", config)
    assert "data_quality_alert" in caplog.text and "source=cal" in caplog.text

    good_seed = _write_seed(tmp_path)
    extra_dir = tmp_path / "extra" / "dt=2026-12-28"
    extra_dir.mkdir(parents=True)
    pd.DataFrame(dup_rows).to_parquet(extra_dir / "events.parquet", index=False)
    config_agent = _write_toml(tmp_path / "agent_dup.toml", good_seed, tmp_path / "extra")
    caplog.clear()
    with pytest.raises(ValueError, match="(?i)duplicate"):
        load_calendar("cal", config_agent)
    assert "data_quality_alert" in caplog.text and "source=cal" in caplog.text


@pytest.mark.parametrize("bad_type", ["festival", "weather alert", "HOLIDAY"])
def test_calendar_rejects_invalid_type(tmp_path, bad_type, caplog):
    seed = _write_seed(
        tmp_path,
        [_make_row(date="2026-01-01", city="Hanoi", event_type=bad_type, source="seed:vn")],
    )
    config = _write_toml(tmp_path / "sources.toml", seed)
    caplog.clear()
    with pytest.raises(ValueError, match="Invalid calendar type"):
        load_calendar("cal", config)
    assert "data_quality_alert" in caplog.text and "source=cal" in caplog.text


@pytest.mark.parametrize(
    "case",
    [
        "missing_name_col",
        "missing_source_col",
        "null_city",
        "blank_name",
        "null_source",
        "slash_date",
        "unpadded_date",
        "impossible_date",
        "datetime_with_time",
        "datetime_midnight",
        "naive_fetched_at",
    ],
)
def test_calendar_rejects_missing_columns_null_required_and_bad_dates(tmp_path, case, caplog):
    row = _make_row()
    frame = pd.DataFrame([row])
    if case == "missing_name_col":
        frame = frame.drop(columns=["name"])
    elif case == "missing_source_col":
        frame = frame.drop(columns=["source"])
    elif case == "null_city":
        frame.loc[0, "city"] = None
    elif case == "blank_name":
        frame.loc[0, "name"] = "   "
    elif case == "null_source":
        frame.loc[0, "source"] = None
    elif case == "slash_date":
        frame.loc[0, "date"] = "2026/01/01"
    elif case == "unpadded_date":
        frame.loc[0, "date"] = "2026-1-5"
    elif case == "impossible_date":
        frame.loc[0, "date"] = "2026-02-30"
    elif case == "datetime_with_time":
        frame.loc[0, "date"] = "2026-12-28 10:00:00"
    elif case == "datetime_midnight":
        frame.loc[0, "date"] = "2026-12-28 00:00:00"
    elif case == "naive_fetched_at":
        frame.loc[0, "fetched_at_utc"] = "2026-12-28T03:00:00"

    seed = tmp_path / "bad.csv"
    frame.to_csv(seed, index=False)
    config = _write_toml(tmp_path / "sources.toml", seed)
    caplog.clear()
    with pytest.raises(ValueError):
        load_calendar("cal", config)
    assert "data_quality_alert" in caplog.text and "source=cal" in caplog.text


def test_calendar_rejects_empty_seed_or_agent_file(tmp_path, caplog):
    empty_seed = tmp_path / "empty.csv"
    pd.DataFrame(columns=CALENDAR_COLUMNS).to_csv(empty_seed, index=False)
    config = _write_toml(tmp_path / "empty_seed.toml", empty_seed)
    caplog.clear()
    with pytest.raises(ValueError, match="(?i)empty"):
        load_calendar("cal", config)
    assert "data_quality_alert" in caplog.text and "source=cal" in caplog.text

    good_seed = _write_seed(tmp_path)
    extra_dir = tmp_path / "extra" / "dt=2026-12-28"
    extra_dir.mkdir(parents=True)
    pd.DataFrame(columns=CALENDAR_COLUMNS).to_parquet(extra_dir / "events.parquet", index=False)
    config_agent = _write_toml(tmp_path / "empty_agent.toml", good_seed, tmp_path / "extra")
    caplog.clear()
    with pytest.raises(ValueError, match="(?i)empty"):
        load_calendar("cal", config_agent)
    assert "data_quality_alert" in caplog.text and "source=cal" in caplog.text


def test_calendar_merges_agent_parquet_and_csv_from_extra_dir(tmp_path):
    seed = _write_seed(tmp_path)
    extra_root = tmp_path / "extra"
    day1 = extra_root / "dt=2026-12-28"
    day2 = extra_root / "dt=2026-12-29"
    day1.mkdir(parents=True)
    day2.mkdir(parents=True)

    parquet_df = pd.DataFrame(
        [
            _make_row(
                date=datetime.date(2026, 12, 28),
                city="Hanoi",
                event_type="weather_alert",
                name="Heavy rain warning",
                source="rss:vnexpress",
                source_url="https://vnexpress.net/rain",
                fetched_at_utc="2026-12-28T10:30:00+07:00",
            )
        ]
    )
    parquet_df.to_parquet(day1 / "events.parquet", index=False)

    csv_df = pd.DataFrame(
        [
            _make_row(
                date="2026-12-29",
                city="ChiangMai",
                event_type="event",
                name="Lantern Parade",
                source="rss:bangkokpost",
                source_url="https://bangkokpost.com/parade",
                fetched_at_utc="2026-12-29T01:15:00Z",
            )
        ]
    )
    csv_df.to_csv(day2 / "events.csv", index=False)

    config = _write_toml(tmp_path / "sources.toml", seed, extra_root)
    result = load_calendar("cal", config)
    assert list(result.columns) == CALENDAR_COLUMNS
    assert len(result) == 4
    assert not result.duplicated(subset=["date", "city"]).any()

    rain = result.loc[(result["date"] == "2026-12-28") & (result["city"] == "Hanoi")].iloc[0]
    assert rain["type"] == "weather_alert"
    assert rain["source_url"] == "https://vnexpress.net/rain"
    assert rain["fetched_at_utc"] == "2026-12-28T03:30:00Z"

    parade = result.loc[(result["date"] == "2026-12-29") & (result["city"] == "ChiangMai")].iloc[0]
    assert parade["type"] == "event"
    assert parade["source_url"] == "https://bangkokpost.com/parade"
    assert parade["fetched_at_utc"] == "2026-12-29T01:15:00Z"


def test_calendar_dedup_priority_across_agent_files_and_seed(tmp_path):
    seed = _write_seed(tmp_path)
    extra_root = tmp_path / "extra"
    f1 = extra_root / "01_first.parquet"
    f2 = extra_root / "02_second.parquet"
    f3 = extra_root / "03_third.csv"
    extra_root.mkdir(parents=True)

    # 01_first: holds newer event, weather_alert, and seed-conflict weather_alert
    pd.DataFrame(
        [
            _make_row(
                date="2026-12-28",
                city="Hanoi",
                event_type="weather_alert",
                name="Storm Alert",
                fetched_at_utc="2026-12-28T01:00:00Z",
            ),
            _make_row(
                date="2026-12-29",
                city="Hanoi",
                event_type="event",
                name="City Event",
                fetched_at_utc="2026-12-29T01:00:00Z",
            ),
            _make_row(
                date="2026-12-30",
                city="HCMC",
                event_type="event",
                name="Newer Headline",
                fetched_at_utc="2026-12-30T08:00:00Z",
            ),
            _make_row(
                date="2026-12-31",
                city="HCMC",
                event_type="event",
                name="Earlier File Headline",
                fetched_at_utc="2026-12-31T05:00:00Z",
            ),
            # Seed conflict (Hanoi 2026-01-01 is holiday in seed)
            _make_row(
                date="2026-01-01",
                city="Hanoi",
                event_type="weather_alert",
                name="Agent Weather Override Attempt",
                fetched_at_utc="2026-01-01T12:00:00Z",
            ),
            # Seed conflict (HCMC 2026-04-30 is holiday in seed)
            _make_row(
                date="2026-04-30",
                city="HCMC",
                event_type="event",
                name="Agent Event Override Attempt",
                fetched_at_utc="2026-04-30T12:00:00Z",
            ),
        ]
    ).to_parquet(f1, index=False)

    # 02_second: lower priority types & older timestamp
    pd.DataFrame(
        [
            _make_row(
                date="2026-12-28",
                city="Hanoi",
                event_type="event",
                name="Lower Priority Event",
                fetched_at_utc="2026-12-28T10:00:00Z",
            ),
            _make_row(
                date="2026-12-29",
                city="Hanoi",
                event_type="holiday",
                name="Agent Holiday",
                fetched_at_utc="2026-12-29T10:00:00Z",
            ),
            _make_row(
                date="2026-12-30",
                city="HCMC",
                event_type="event",
                name="Older Headline",
                fetched_at_utc="2026-12-30T02:00:00Z",
            ),
        ]
    ).to_parquet(f2, index=False)

    # 03_third: same type + same fetched_at_utc as 01_first -> later sorted path wins
    pd.DataFrame(
        [
            _make_row(
                date="2026-12-31",
                city="HCMC",
                event_type="event",
                name="Later File Headline",
                fetched_at_utc="2026-12-31T05:00:00Z",
            ),
        ]
    ).to_csv(f3, index=False)

    config = _write_toml(tmp_path / "sources.toml", seed, extra_root)
    result = load_calendar("cal", config)
    by_key = result.set_index(["date", "city"])

    # Tier 2: weather_alert > event > holiday
    assert by_key.loc[("2026-12-28", "Hanoi"), "name"] == "Storm Alert"
    assert by_key.loc[("2026-12-29", "Hanoi"), "name"] == "City Event"
    # Tier 2: same type -> latest fetched_at_utc wins even in earlier file
    assert by_key.loc[("2026-12-30", "HCMC"), "name"] == "Newer Headline"
    # Tier 2: same type + same fetched_at_utc -> later sorted file wins
    assert by_key.loc[("2026-12-31", "HCMC"), "name"] == "Later File Headline"
    # Tier 3: seed holiday always wins over agent rows
    assert by_key.loc[("2026-01-01", "Hanoi"), "source"] == "seed:vn_holidays"
    assert by_key.loc[("2026-01-01", "Hanoi"), "name"] == "New Year"
    assert by_key.loc[("2026-04-30", "HCMC"), "source"] == "seed:vn_holidays"
    assert by_key.loc[("2026-04-30", "HCMC"), "name"] == "Reunification Day"


def test_calendar_config_only_custom_adapter(tmp_path, monkeypatch):
    import ingest.adapters

    monkeypatch.setattr(ingest.adapters, "__path__", [str(tmp_path), *ingest.adapters.__path__])
    (tmp_path / "custom_cal.py").write_text(
        "import pandas as pd\n"
        "def read_calendar(settings, *, start_date=None, end_date=None, cities=None):\n"
        "    return pd.DataFrame([{\n"
        "        'date': settings['sample_date'],\n"
        "        'city': 'Hanoi',\n"
        "        'type': 'event',\n"
        "        'name': 'Config Plugged Event',\n"
        "        'source': 'custom:test',\n"
        "    }])\n",
        encoding="utf-8",
    )
    config = tmp_path / "sources.toml"
    config.write_text(
        '[sources.custom_calendar]\nadapter = "custom_cal"\nsample_date = "2026-12-28"\n',
        encoding="utf-8",
    )

    result = load_calendar("custom_calendar", config)
    assert list(result.columns) == CALENDAR_COLUMNS
    assert len(result) == 1
    assert result.loc[0, "name"] == "Config Plugged Event"
    assert result.loc[0, "source"] == "custom:test"

    with pytest.raises(ValueError, match="unknown source"):
        load_calendar("missing_calendar", config)

    with pytest.raises(ValueError, match="does not implement read_calendar"):
        load_calendar("vietnam_sample", CONFIG)


def test_beijing_utc_16_to_2359_maps_to_next_local_date():
    calendar = load_calendar("calendar", CONFIG)
    observations = pd.DataFrame(
        {
            "city": ["Beijing"] * 6,
            "event_time": [
                "2015-12-31T15:59:00Z",  # 23:59 CST on 2015-12-31 (not holiday)
                "2015-12-31T16:00:00Z",  # 00:00 CST on 2016-01-01 (holiday)
                "2015-12-31T20:30:00Z",  # 04:30 CST on 2016-01-01 (holiday)
                "2015-12-31T23:59:00Z",  # 07:59 CST on 2016-01-01 (holiday)
                "2016-01-03T15:59:00Z",  # 23:59 CST on 2016-01-03 (holiday)
                "2016-01-03T16:00:00Z",  # 00:00 CST on 2016-01-04 (not holiday)
            ],
        }
    )

    joined = join_calendar_events(observations, calendar)
    assert len(joined) == 6
    assert joined["local_date"].tolist() == [
        "2015-12-31",
        "2016-01-01",
        "2016-01-01",
        "2016-01-01",
        "2016-01-03",
        "2016-01-04",
    ]
    assert pd.isna(joined.loc[0, "type"])
    assert joined.loc[1:4, "type"].tolist() == ["holiday"] * 4
    assert joined.loc[1:4, "name"].tolist() == ["Tết Dương lịch"] * 4
    assert pd.isna(joined.loc[5, "type"])

    with pytest.raises(ValueError, match="timezone-aware"):
        utc_to_local_date(pd.Series(["2015-12-31T16:00:00"]), "Asia/Shanghai")

    with pytest.raises(ValueError, match="Missing timezone configuration"):
        join_calendar_events(
            pd.DataFrame({"city": ["UnknownCity"], "event_time": ["2015-12-31T16:00:00Z"]}),
            calendar,
        )
