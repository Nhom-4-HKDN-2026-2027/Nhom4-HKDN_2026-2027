"""Use the genuine owner ZIP to verify independent-quarter event boundaries."""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "annual", ROOT / "models/reports/update_policies/sprint3-final/reproduce.py"
)
annual = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(annual)


def test_locked_export_has_no_events_to_retrigger_in_q2_q3_q4(tmp_path):
    archive = Path.home() / "Downloads/HKDN_Khiem_Drift_Export.zip"
    if not archive.is_file():
        pytest.skip("Restore pinned owner ZIP for real event validation")
    events = annual.full.load_events(archive, tmp_path)
    assert (
        len(
            annual.events_for_window(
                events, pd.Timestamp("2016-01-01T00Z"), pd.Timestamp("2016-04-01T00Z")
            )
        )
        == 5
    )
    for start, end in [
        ("2016-04-01T00Z", "2016-07-01T00Z"),
        ("2016-07-01T00Z", "2016-10-01T00Z"),
        ("2016-10-01T00Z", "2017-01-01T00Z"),
    ]:
        assert annual.events_for_window(events, pd.Timestamp(start), pd.Timestamp(end)) == []
    first = pd.Timestamp(events[0]["detected_at"]["time"])
    assert annual.events_for_window(events, first, first + pd.Timedelta(hours=1)) == events[:1]
    assert annual.events_for_window(events, first - pd.Timedelta(hours=1), first) == []


def test_main_windows_match_locked_candidate_counts_and_cutoffs():
    import ingest.replay_simulator as replay

    if not hasattr(replay, "load_replay_window_configs"):
        pytest.skip("Requires audited new-main integration; frozenQ1branch intentionally unchanged")
    windows = replay.load_replay_window_configs()
    assert list(windows) == ["q1", "q2", "q3", "q4"]
    assert annual.COUNTS == {"q2": 24319, "q3": 24629, "q4": 25158}
    for spec in windows.values():
        assert spec.horizon_hours == 1 and spec.delays_hours == (0, 24, 72)
        assert pd.Timestamp(spec.common_eval_target_cutoff_utc) == pd.Timestamp(
            spec.end_utc
        ) - pd.Timedelta(hours=72)


@pytest.mark.parametrize("arguments", [["restore-historical"], ["pull"]])
def test_cli_rejects_missing_inputs_without_training(monkeypatch, arguments):
    import sys

    monkeypatch.setattr(sys, "argv", ["reproduce.py", *arguments])
    with pytest.raises(SystemExit) as error:
        annual.main()
    assert error.value.code == 2
