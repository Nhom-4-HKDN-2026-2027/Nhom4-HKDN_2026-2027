#!/usr/bin/env python3
"""Chuyển drift_event của từng trạm thành lịch retraining cho GLOBAL model.

Dùng:  python global_retraining_schedule.py drift_events_beijing_all12_2016_k2.json [thư_mục_ra]
Trong notebook:
    from global_retraining_schedule import build_schedule
    res = build_schedule(all_ev)          # all_ev = danh sách drift_event có trường 'station'
    res["opportunities"], res["station_triggers"], res["sensitivity"], res["policy"]
"""

import json
import math
import sys
from pathlib import Path

import pandas as pd

# ----------------------------------------------------------------- CHÍNH SÁCH (tham số)
SOURCE_TZ = "Asia/Shanghai"  # dữ liệu PRSA là GIỜ ĐỊA PHƯƠNG Bắc Kinh (UTC+8, không DST) — đã kiểm tra bằng chu kỳ ngày
INGEST_LAG_HOURS = (
    0.0  # độ trễ nạp dữ liệu từ trạm về hệ thống (0 = dữ liệu có ngay khi giờ cuối kết thúc)
)
MIN_STATIONS_ABS = 3  # số trạm tối thiểu cùng báo drift để thành cơ hội cho global model
MIN_STATIONS_FRAC = 0.25  # hoặc ≥ 25% số trạm (lấy giá trị lớn hơn)
GLOBAL_COOLDOWN_TICKS = 4  # số tick (tuần) tối thiểu giữa hai lần retrain global
SEV_ORDER = {"low": 0, "medium": 1, "high": 2}


def _to_utc(ts, tz=SOURCE_TZ):
    return pd.Timestamp(ts).tz_localize(tz).tz_convert("UTC")


def _sample_hours(e):
    # chu kỳ lấy mẫu suy ra từ cửa sổ: (end_time - start_time) / (số mẫu - 1)
    n = e["window"]["end_idx"] - e["window"]["start_idx"]
    span_h = (
        pd.Timestamp(e["window"]["end_time"]) - pd.Timestamp(e["window"]["start_time"])
    ).total_seconds() / 3600
    return round(span_h / (n - 1))


def aggregate(support, q, cooldown):
    # support: {tick: số trạm báo}. Trả về {tick: (active, episode_id, is_global_trigger, suppressed_by)}
    out, last, prev, ep = {}, -(10**9), False, 0
    for w in range(min(support), max(support) + 1):
        active = support.get(w, 0) >= q
        is_start = active and not prev
        ep += int(is_start)
        trig = bool(is_start and (w - last) >= cooldown)
        if trig:
            last = w
        sup = None if (trig or not active) else ("same_episode" if not is_start else "cooldown")
        out[w] = (active, ep if active else 0, trig, sup)
        prev = active
    return out


def build_schedule(events, n_stations=None):
    ev = pd.DataFrame(
        [
            {
                "tick": e["window"]["index"],
                "station": e["station"],
                "trigger": e["retrain"]["trigger"],
                "frac": e["signal"]["value"],
                "severity": e["severity"],
                "features": e["drifted_features"],
                "start_local": e["window"]["start_time"],
                "end_local": e["detected_at"]["time"],
                "sample_h": _sample_hours(e),
                "event_id": e["event_id"],
            }
            for e in events
        ]
    )
    assert ev["sample_h"].nunique() == 1, "các trạm có chu kỳ lấy mẫu khác nhau"
    sh = int(ev["sample_h"].iloc[0])
    n_st = n_stations or ev["station"].nunique()
    q = max(MIN_STATIONS_ABS, math.ceil(MIN_STATIONS_FRAC * n_st))
    # mọi trạm dùng chung lưới cửa sổ → cùng tick phải cùng thời điểm kết thúc
    tick_t = ev.groupby("tick")["end_local"].nunique()
    assert (tick_t == 1).all(), "cùng một tick nhưng thời điểm khác nhau giữa các trạm"

    def times(end_local, start_local):
        det = _to_utc(end_local)
        avail = det + pd.Timedelta(
            hours=sh + INGEST_LAG_HOURS
        )  # giờ cuối chỉ hoàn tất sau `sh` giờ
        return det, avail, _to_utc(start_local)

    t = ev.groupby("tick").agg(
        end_local=("end_local", "first"),
        start_local=("start_local", "first"),
        n_alarm=("station", "nunique"),
        n_trigger=("trigger", "sum"),
        stations=("station", lambda s: ", ".join(sorted(s))),
        trigger_stations=("station", lambda s: None),
        mean_frac=("frac", "mean"),
        max_sev=("severity", lambda s: max(s, key=SEV_ORDER.get)),
    )
    t["trigger_stations"] = [
        ", ".join(sorted(ev[(ev.tick == k) & ev.trigger].station)) for k in t.index
    ]
    t["top_features"] = [
        ", ".join(
            pd.Series([f for fs in ev[ev.tick == k].features for f in fs])
            .value_counts()
            .head(3)
            .index
        )
        for k in t.index
    ]
    support = {int(k): int(v) for k, v in t["n_alarm"].items()}
    g = aggregate(support, q, GLOBAL_COOLDOWN_TICKS)

    # ----- cơ hội global
    opp = []
    for k, (active, epi, trig, sup) in g.items():
        if not trig:
            continue
        r = t.loc[k]
        det, avail, st_utc = times(r.end_local, r.start_local)
        opp.append(
            {
                "opportunity_id": f"global:w{k:04d}",
                "tick": k,
                "global_episode": epi,
                "window_start_local": pd.Timestamp(r.start_local)
                .tz_localize(SOURCE_TZ)
                .isoformat(),
                "detected_at_local": det.tz_convert(SOURCE_TZ).isoformat(),
                "detected_at_utc": det.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "available_at_utc": avail.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "retrain_not_before_utc": avail.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "train_data_end_utc": avail.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "n_stations_alarm": int(r.n_alarm),
                "frac_stations_alarm": round(r.n_alarm / n_st, 3),
                "n_station_triggers": int(r.n_trigger),
                "alarm_stations": r.stations,
                "trigger_stations": r.trigger_stations,
                "mean_ks_fraction": round(float(r.mean_frac), 3),
                "max_severity": r.max_sev,
                "top_features": r.top_features,
            }
        )
    opp = pd.DataFrame(opp)

    # ----- từng trigger của trạm → số phận ở mức global
    rows = []
    for _, e in ev[ev.trigger].iterrows():
        active, epi, trig, sup = g[e.tick]
        if trig:
            status = "global_opportunity"
        elif active:
            status = f"absorbed_in_global_episode ({sup})"
        else:
            status = f"local_only (chỉ {support[e.tick]}/{n_st} trạm báo < {q})"
        det, avail, _ = times(e.end_local, e.start_local)
        rows.append(
            {
                "station": e.station,
                "tick": int(e.tick),
                "event_id": e.event_id,
                "detected_at_local": det.tz_convert(SOURCE_TZ).isoformat(),
                "detected_at_utc": det.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "available_at_utc": avail.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "ks_fraction": e.frac,
                "severity": e.severity,
                "stations_alarming_same_tick": support[e.tick],
                "global_status": status,
                "global_opportunity_id": f"global:w{int(e.tick):04d}"
                if trig
                else (
                    f"global:w{min(k for k, v in g.items() if v[1] == epi and v[2]):04d}"
                    if active and any(v[1] == epi and v[2] for v in g.values())
                    else ""
                ),
            }
        )
    st_trig = pd.DataFrame(rows).sort_values(["tick", "station"]).reset_index(drop=True)

    # ----- độ nhạy: số cơ hội global theo (số trạm tối thiểu, cooldown)
    sens = []
    for qq in (1, 2, 3, 4, 6, 7):
        sens.append(
            {
                "Số trạm tối thiểu cùng báo": qq,
                "Tỷ lệ trạm": f"{qq / n_st:.0%}",
                **{
                    f"cooldown {c} tick": sum(v[2] for v in aggregate(support, qq, c).values())
                    for c in (0, 4, 8)
                },
            }
        )
    sens = pd.DataFrame(sens)

    policy = {
        "timezone": {
            "source_timezone": SOURCE_TZ,
            "source_offset": "+08:00 (không DST)",
            "output_timezone": "UTC",
            "format": "YYYY-MM-DDTHH:MM:SSZ",
            "evidence": "TEMP đỉnh 15h, O3 đỉnh 16h (mùa hè 2016, 12 trạm) ⇒ giờ địa phương, không phải UTC",
        },
        "event_availability": {
            "timestamp_meaning": "detected_at.time = nhãn giờ của mẫu CUỐI trong cửa sổ; mẫu đó phủ [t, t + sample_hours)",
            "sample_hours": sh,
            "ingest_lag_hours": INGEST_LAG_HOURS,
            "available_at": "detected_at_utc + sample_hours + ingest_lag_hours",
            "retrain_not_before": "available_at",
            "train_data_end": "available_at (chỉ dùng dữ liệu đã hoàn tất, không nhìn tương lai)",
            "evaluation_grid": "cửa sổ 30 ngày, bước 7 ngày, chung cho mọi trạm ⇒ mỗi tick = một thời điểm quyết định global",
        },
        "global_aggregation": {
            "unit": "tick = chỉ số cửa sổ (chung mọi trạm)",
            "n_stations": n_st,
            "support": "số trạm có cửa sổ báo drift ở tick đó (cả trigger lẫn bị cooldown/same_episode)",
            "quorum": {
                "min_stations_abs": MIN_STATIONS_ABS,
                "min_stations_frac": MIN_STATIONS_FRAC,
                "effective_min_stations": q,
            },
            "global_episode": "các tick liên tiếp đạt quorum",
            "trigger_on": "tick đầu của episode global",
            "global_cooldown_ticks": GLOBAL_COOLDOWN_TICKS,
            "station_trigger_mapping": [
                "global_opportunity",
                "absorbed_in_global_episode",
                "local_only",
            ],
        },
        "result_summary": {
            "station_events": int(len(ev)),
            "station_triggers": int(ev.trigger.sum()),
            "global_opportunities": int(len(opp)),
            "local_only_triggers": int(st_trig.global_status.str.startswith("local_only").sum()),
            "absorbed_triggers": int(st_trig.global_status.str.startswith("absorbed").sum()),
        },
    }
    return {
        "opportunities": opp,
        "station_triggers": st_trig,
        "sensitivity": sens,
        "policy": policy,
        "ticks": t.reset_index(),
    }


def save(res, out_dir="."):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res["opportunities"].to_csv(
        out / "global_retraining_opportunities.csv", index=False, encoding="utf-8-sig"
    )
    (out / "global_retraining_opportunities.json").write_text(
        json.dumps(res["opportunities"].to_dict("records"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    res["station_triggers"].to_csv(
        out / "station_triggers_utc.csv", index=False, encoding="utf-8-sig"
    )
    res["sensitivity"].to_csv(
        out / "global_policy_sensitivity.csv", index=False, encoding="utf-8-sig"
    )
    (out / "retraining_policy.json").write_text(
        json.dumps(res["policy"], indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    events = json.load(open(sys.argv[1], encoding="utf-8"))
    res = build_schedule(events)
    save(res, sys.argv[2] if len(sys.argv) > 2 else ".")
    print(json.dumps(res["policy"]["result_summary"], indent=2, ensure_ascii=False))
