"""Check provisioned queries against the local Grafana API after --demo --once."""

import base64
import json
import os
import time
from pathlib import Path
from urllib.request import Request, urlopen

from dotenv import load_dotenv

from scripts.import_sprint4_quarters import DELAYS, QUARTERS, parse_table


def api(path, body=None):
    token = base64.b64encode(("admin:" + os.environ["S4_GRAFANA_PASSWORD"]).encode()).decode()
    req = Request(
        "http://127.0.0.1:13004/api/" + path,
        data=json.dumps(body).encode() if body else None,
        headers={"Authorization": "Basic " + token, "Content-Type": "application/json"},
    )
    with urlopen(req, timeout=15) as resp:
        return json.load(resp)


def query(target):
    deadline = time.monotonic() + 45
    while True:
        now = int(time.time() * 1000)
        result = api("ds/query", {"from": str(now - 600000), "to": str(now), "queries": [target]})[
            "results"
        ]["A"]
        if result.get("error"):
            raise RuntimeError(str(result)[:500])
        frames = result.get("frames", [])
        if frames and all(
            f.get("schema", {}).get("fields")
            and f.get("data", {}).get("values")
            and all(f["data"]["values"])
            for f in frames
        ):
            return frames
        if "expr" not in target or time.monotonic() >= deadline:
            raise RuntimeError(f"No Grafana data for {target.get('expr', 'SQL query')}")
        time.sleep(3)


def panels(uid):
    return api("dashboards/uid/" + uid)["dashboard"]["panels"]


def check_quarters(report):
    rows = parse_table(report.read_text(encoding="utf-8-sig"))
    for uid, fields in [("s4-policy-2016", (1, 3)), ("s4-cpu-2016", (6, 5))]:
        for i, panel in enumerate(panels(uid)):
            target = panel["targets"][0]
            for d in DELAYS:
                sql = target["rawSql"].replace("${delay_hours:sqlstring}", f"'{d}'")
                for name in ("quarter", "policy"):
                    sql = sql.replace("${" + name + ":sqlstring}", "'All'")
                frame = query(dict(target, rawSql=sql))[0]
                values = frame["data"]["values"]
                names = [f["name"] for f in frame["schema"]["fields"]]
                if i == 2:
                    assert len(values[0]) == 20
                    for q, delay, policy, *metrics in zip(*values, strict=True):
                        assert tuple(map(float, metrics[:-1])) == rows[q, int(delay), policy]
                else:
                    assert tuple(values[0]) == QUARTERS
                    for name, column in zip(names[1:], values[1:], strict=True):
                        for q, value in zip(QUARTERS, column, strict=True):
                            expected = (
                                rows[q, d, "Weekly"][2]
                                if name == "Persistence"
                                else rows[q, d, name][fields[i]]
                            )
                            assert float(value) == expected
        print(uid, "all delays match source")


def check_demo():
    expected = [None, None, [20, 22, 23], [1, 3], [1], [3.5], [1], [3], [1], [0]]
    for p, demo in zip(panels("s4-vietnam"), expected, strict=True):
        target = p["targets"][0]
        expr = target["expr"].replace("$environment", "demo").replace("${station:regex}", ".*")
        frames = query(
            dict(target, expr=expr, instant=True, range=False, intervalMs=5000, maxDataPoints=120)
        )
        values = [f["data"]["values"][-1][-1] for f in frames]
        assert values and all(v is not None for v in values)
        if demo is not None:
            assert sorted(values) == demo, (p["title"], values)
        else:
            assert min(values) >= 0
        print(p["title"], values)


if __name__ == "__main__":
    import sys

    load_dotenv(Path(".env"))
    check_quarters(Path(sys.argv[1]))
    check_demo()
