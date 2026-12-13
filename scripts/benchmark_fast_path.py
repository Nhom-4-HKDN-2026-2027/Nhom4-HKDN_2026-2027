"""Thực nghiệm Benchmark tải sạch & Fault Injection để chốt ngưỡng Fast Path.

Đóng Outstanding Issue #4 (CONTRACTS.md) và cung cấp bảng số liệu để chốt với Phú & Mentor:
- Pha A (Tải sạch): Single, Mini-batch (12 trạm), Concurrent (8 luồng), Post-reload.
  Đo P50/P95/P99/Max client-side, đối chiếu Prometheus histogram_quantile(0.95), kiểm chứng FPR = 0%.
- Pha B (Fault Injection): Bọc serving.main.app trên cổng test riêng (không sửa bẩn code production),
  kiểm chứng Smoke Test (< 5s) vs. Live Prometheus Polling (3 chu kỳ liên tiếp) cho 3 lỗi:
  1. Latency Spike (1 chu kỳ thoáng qua vs. 3 chu kỳ liên tiếp)
  2. HTTP 5xx trên Mini-batch 12 trạm (0.5% dưới ngưỡng vs. 4.0% vượt ngưỡng)
  3. Invalid Output > 1000 µg/m³ (4.0% vượt ngưỡng 0.1%)
"""

import argparse
import concurrent.futures
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from watchdog.adapters import (  # noqa: E402
    load_smoke_payloads,
    query_prometheus_fast_metrics,
    run_serving_smoke_test,
)
from watchdog.evaluators import evaluate_fast_path_snapshot  # noqa: E402
from watchdog.models import FastPathConfig  # noqa: E402


# ---------------------------------------------------------------------------
# Subprocess server wrapper cho Pha B (Fault Injection không chạm serving/main.py)
# ---------------------------------------------------------------------------
def _run_fault_server(port: int) -> None:
    """Chạy serving.main.app kèm wrapper bơm lỗi chỉ dành cho thực nghiệm benchmark."""
    import uvicorn

    import serving.main as serving_main
    import serving.metrics as serving_metrics

    fault_state: dict[str, Any] = {
        "delay_ms": 0.0,
        "error_5xx_every": 0,
        "error_5xx_offset": 1,
        "invalid_every": 0,
        "invalid_value": 2500.0,
        "counter": 0,
    }

    class _FaultModelWrapper:
        def __init__(self, inner: Any):
            self._inner = inner

        def predict(self, df: Any) -> Any:
            fault_state["counter"] += 1
            idx = fault_state["counter"]
            if fault_state["delay_ms"] > 0:
                time.sleep(fault_state["delay_ms"] / 1000.0)
            err_n = int(fault_state["error_5xx_every"])
            err_off = int(fault_state["error_5xx_offset"]) % err_n if err_n > 0 else 0
            if err_n > 0 and idx % err_n == err_off:
                raise RuntimeError("Injected 5xx fault for Fast Path calibration")
            preds = self._inner.predict(df)
            inv_n = int(fault_state["invalid_every"])
            if inv_n > 0 and idx % inv_n == 1:
                return [float(fault_state["invalid_value"]) for _ in range(len(preds))]
            return preds

    orig_resolve = serving_main.resolve_and_load_model

    def _wrapped_resolve() -> None:
        orig_resolve()
        serving_main.model = _FaultModelWrapper(serving_main.model)

    serving_main.resolve_and_load_model = _wrapped_resolve

    @serving_main.app.post("/_fault")
    def set_fault(cfg: dict[str, Any]) -> dict[str, Any]:
        fault_state["delay_ms"] = float(cfg.get("delay_ms", 0.0))
        fault_state["error_5xx_every"] = int(cfg.get("error_5xx_every", 0))
        fault_state["error_5xx_offset"] = int(cfg.get("error_5xx_offset", 1))
        fault_state["invalid_every"] = int(cfg.get("invalid_every", 0))
        fault_state["invalid_value"] = float(cfg.get("invalid_value", 2500.0))
        fault_state["counter"] = 0
        if cfg.get("environment"):
            serving_metrics.ENVIRONMENT = str(cfg["environment"])
            serving_metrics.prime_metrics(serving_main.MODEL_NAME, serving_main.model_version)
        return {
            "status": "updated",
            "environment": serving_metrics.ENVIRONMENT,
            "fault": fault_state,
        }

    uvicorn.run(serving_main.app, host="127.0.0.1", port=port, log_level="warning")


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------
def _http_post_json(url: str, payload: dict[str, Any], timeout: float = 15.0) -> tuple[int, float]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp.read()
            return resp.status, (time.perf_counter() - t0) * 1000.0
    except urllib.error.HTTPError as err:
        return err.code, (time.perf_counter() - t0) * 1000.0
    except Exception:
        return 0, (time.perf_counter() - t0) * 1000.0


def _read_stderr_tail(err_fh: Any, max_lines: int = 20) -> str:
    try:
        err_fh.flush()
        err_fh.seek(0)
        lines = [line.rstrip() for line in err_fh.read().splitlines() if line.strip()]
        return "\n".join(lines[-max_lines:])
    except Exception:
        return ""


def _wait_healthy(
    base_url: str,
    timeout_sec: float = 30.0,
    proc: subprocess.Popen[str] | None = None,
    err_fh: Any = None,
) -> None:
    deadline = time.perf_counter() + timeout_sec
    while time.perf_counter() < deadline:
        if proc is not None and proc.poll() is not None:
            tail = _read_stderr_tail(err_fh)
            detail = f"\n--- stderr server phụ ---\n{tail}" if tail else ""
            raise RuntimeError(
                f"Serving tại {base_url} thoát sớm với mã lỗi {proc.returncode}.{detail}"
            )
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    tail = _read_stderr_tail(err_fh)
    detail = f"\n--- stderr server phụ ---\n{tail}" if tail else ""
    raise RuntimeError(f"Serving tại {base_url} không sẵn sàng sau {timeout_sec}s.{detail}")


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _spawn_bench_server(port: int, environment: str) -> tuple[subprocess.Popen[str], int]:
    actual_port = port if port > 0 else _pick_free_port()
    env = os.environ.copy()
    env["MLFLOW_TRACKING_URI"] = env.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000").replace(
        "http://localhost:", "http://127.0.0.1:"
    )
    env["MLFLOW_S3_ENDPOINT_URL"] = env.get(
        "MLFLOW_S3_ENDPOINT_URL", "http://127.0.0.1:9000"
    ).replace("http://localhost:", "http://127.0.0.1:")
    env.setdefault("AWS_ACCESS_KEY_ID", "minioadmin")
    env.setdefault("AWS_SECRET_ACCESS_KEY", "minioadmin123")
    env["ENABLE_OTEL"] = "true"
    env["OTEL_EXPORTER_OTLP_ENDPOINT"] = env.get(
        "OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:4317"
    ).replace("http://localhost:", "http://127.0.0.1:")
    env["ENVIRONMENT"] = environment
    env.setdefault("MODEL_NAME", "pm25_forecasting")
    env.setdefault("MODEL_ALIAS", "champion")

    err_fh = tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(
        [sys.executable, __file__, "--_serve-fault-port", str(actual_port)],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=err_fh,
        text=True,
    )
    try:
        _wait_healthy(
            f"http://127.0.0.1:{actual_port}", timeout_sec=120.0, proc=proc, err_fh=err_fh
        )
        # Chờ 7s để OTel Collector (2s) + Prometheus (5s) ghi nhận mốc 0 khởi tạo từ prime_metrics
        time.sleep(7.0)
    except BaseException:
        _stop_proc(proc)
        raise
    finally:
        err_fh.close()
    return proc, actual_port


def _stop_proc(proc: subprocess.Popen[str] | None) -> None:
    if proc is None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except Exception:
        proc.kill()


def _summarize_latencies(latencies_ms: list[float], codes: list[int]) -> dict[str, Any]:
    arr = np.asarray(latencies_ms, dtype=float)
    err_cnt = sum(1 for c in codes if c == 0 or c >= 500)
    return {
        "requests": len(codes),
        "errors_5xx": err_cnt,
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "max_ms": round(float(np.max(arr)), 2),
    }


def _recommend_p95_threshold(
    p95_concurrent: float,
    p99_post_reload: float,
    prom_p95_ms: float = 0.0,
) -> float:
    # Sàn tối thiểu 500ms cho môi trường chạy chung Docker/retrain dài hạn (khớp CONTRACTS.md),
    # chỉ nâng cao hơn nếu tải thực tế vượt ngưỡng an toàn.
    raw = max(500.0, 2.0 * p95_concurrent, 3.0 * max(p99_post_reload, prom_p95_ms))
    for milestone in (500.0, 750.0, 1000.0):
        if milestone >= raw:
            return milestone
    return float(math.ceil(raw / 100.0) * 100.0)


# ---------------------------------------------------------------------------
# Pha A: Benchmark tải sạch
# ---------------------------------------------------------------------------
def run_phase_a_clean_benchmark(
    base_url: str,
    prometheus_url: str,
    environment: str,
    single_payload: dict[str, Any],
    batch_payload: dict[str, Any],
    *,
    n_single: int = 120,
    n_batch: int = 120,
    n_concurrent: int = 240,
    workers: int = 8,
    n_post_reload: int = 40,
) -> dict[str, Any]:
    predict_url = f"{base_url}/predict"
    reload_url = f"{base_url}/reload"
    scenarios: dict[str, dict[str, Any]] = {}

    # 1. Single (1 dòng/req)
    codes, lats = [], []
    for _ in range(n_single):
        c, ms = _http_post_json(predict_url, single_payload)
        codes.append(c)
        lats.append(ms)
    scenarios["single_1row"] = _summarize_latencies(lats, codes)

    # 2. Mini-batch (12 trạm/req)
    codes, lats = [], []
    for _ in range(n_batch):
        c, ms = _http_post_json(predict_url, batch_payload)
        codes.append(c)
        lats.append(ms)
    scenarios["minibatch_12stations"] = _summarize_latencies(lats, codes)

    # 3. Concurrent (8 luồng song song)
    codes, lats = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [
            pool.submit(_http_post_json, predict_url, batch_payload) for _ in range(n_concurrent)
        ]
        for fut in concurrent.futures.as_completed(futs):
            c, ms = fut.result()
            codes.append(c)
            lats.append(ms)
    scenarios["concurrent_8w_batch12"] = _summarize_latencies(lats, codes)

    # 4. Post-reload (gọi POST /reload rồi bắn ngay)
    reload_code, reload_ms = _http_post_json(reload_url, {})
    codes, lats = [], []
    for _ in range(n_post_reload):
        c, ms = _http_post_json(predict_url, single_payload)
        codes.append(c)
        lats.append(ms)
    scenarios["post_reload_immediate"] = {
        **_summarize_latencies(lats, codes),
        "reload_http_code": reload_code,
        "reload_ms": round(reload_ms, 2),
    }

    # Chờ OTel + Prometheus scrape xong rồi đọc ngược snapshot thật
    time.sleep(8.0)
    prom_cfg = FastPathConfig(
        window="5m",
        min_requests=20,
        consecutive_breaches=3,
        metric_selector=f'environment="{environment}"',
    )
    snap = query_prometheus_fast_metrics(prometheus_url, prom_cfg, timeout=20)
    ev = evaluate_fast_path_snapshot(snap, prom_cfg, current_streak=0)

    rec_p95 = _recommend_p95_threshold(
        scenarios["concurrent_8w_batch12"]["p95_ms"],
        scenarios["post_reload_immediate"]["p99_ms"],
        prom_p95_ms=snap.p95_latency_ms,
    )

    return {
        "workloads": scenarios,
        "prometheus_clean_check": {
            "total_requests": round(snap.total_requests, 1),
            "prom_p95_ms": round(snap.p95_latency_ms, 2),
            "error_5xx_rate_pct": round(snap.error_5xx_rate_pct, 3),
            "invalid_output_rate_pct": round(snap.invalid_output_rate_pct, 3),
            "watchdog_breached": ev.breached,
            "false_positive": ev.breached,
        },
        "recommended_p95_ms": rec_p95,
    }


# ---------------------------------------------------------------------------
# Pha B: Fault Injection (Smoke Test vs. Live Prometheus Polling)
# ---------------------------------------------------------------------------
def _send_batch_traffic(
    url: str,
    payload: dict[str, Any],
    count: int,
    workers: int = 1,
) -> tuple[int, int]:
    ok, err = 0, 0
    if workers <= 1:
        for _ in range(count):
            c, _ = _http_post_json(url, payload, timeout=15.0)
            if c == 200:
                ok += 1
            else:
                err += 1
        return ok, err

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_http_post_json, url, payload, 15.0) for _ in range(count)]
        for fut in concurrent.futures.as_completed(futs):
            c, _ = fut.result()
            if c == 200:
                ok += 1
            else:
                err += 1
    return ok, err


def run_fault_scenario(
    base_url: str,
    prometheus_url: str,
    run_tag: str,
    scenario_id: str,
    fault_cfg: dict[str, Any],
    payload: dict[str, Any],
    smoke_payloads: list[dict[str, Any]],
    p95_threshold_ms: float,
    *,
    poll_interval_sec: int = 8,
    window: str = "1m",
    requests_per_cycle: int = 30,
    transient_only: bool = False,
    expected_rollback: bool = True,
) -> dict[str, Any]:
    env_label = f"{run_tag}_{scenario_id}"
    fast_cfg = FastPathConfig(
        p95_latency_ms=p95_threshold_ms,
        error_5xx_rate_pct=1.0,
        invalid_output_rate_pct=0.1,
        window=window,
        min_requests=20,
        consecutive_breaches=3,
        poll_interval_sec=poll_interval_sec,
        metric_selector=f'environment="{env_label}"',
    )

    # 1. Đo Smoke Test (trên 5 mẫu để chạy nhanh) — dùng env riêng để không ảnh hưởng Live Polling
    _http_post_json(f"{base_url}/_fault", {**fault_cfg, "environment": f"{env_label}_smoke"})
    t_smoke = time.perf_counter()
    smoke_ev = run_serving_smoke_test(base_url, smoke_payloads[:5], fast_cfg)
    smoke_ttd_sec = round(time.perf_counter() - t_smoke, 2)

    # 2. Chuyển sang env_label sạch cho Live Polling & đợi Prometheus ghi mốc 0
    _http_post_json(f"{base_url}/_fault", {**fault_cfg, "environment": env_label})
    time.sleep(7.0)

    # 3. Đo Live Polling qua Prometheus thật (tối đa 4 chu kỳ)
    t_live = time.perf_counter()
    streak = 0
    triggered = False
    triggered_cycle = None
    last_snap = None
    last_reasons: list[str] = []

    for cycle in range(1, 5):
        if transient_only and cycle == 2:
            # Tắt lỗi sau chu kỳ 1 và đợi vượt qua cửa sổ window (25s) để kiểm chứng hồi phục
            _http_post_json(f"{base_url}/_fault", {"environment": env_label})
            time.sleep(max(30, poll_interval_sec * 3))
        # Dùng 4 luồng khi kịch bản có delay để giữ đủ lưu lượng (> min_requests) trong cửa sổ nhanh
        send_workers = 4 if float(fault_cfg.get("delay_ms", 0.0)) > 0 else 1
        _send_batch_traffic(
            f"{base_url}/predict", payload, requests_per_cycle, workers=send_workers
        )
        time.sleep(poll_interval_sec)
        snap = query_prometheus_fast_metrics(prometheus_url, fast_cfg, timeout=20)
        ev = evaluate_fast_path_snapshot(snap, fast_cfg, current_streak=streak)
        streak = ev.breach_streak
        last_snap = snap
        last_reasons = ev.reasons
        if ev.should_trigger:
            triggered = True
            triggered_cycle = cycle
            break

    # Reset fault về sạch sau kịch bản
    _http_post_json(f"{base_url}/_fault", {})
    live_ttd_sec = round(time.perf_counter() - t_live, 2) if triggered else None
    return {
        "scenario": scenario_id,
        "expected_rollback": expected_rollback,
        "smoke_blocked": smoke_ev.breached,
        "smoke_ttd_sec": smoke_ttd_sec,
        "live_triggered": triggered,
        "live_cycles": triggered_cycle,
        "live_ttd_sec": live_ttd_sec,
        "prod_equivalent_ttd_sec": (triggered_cycle * 30) if triggered_cycle else None,
        "prom_reqs": round(last_snap.total_requests, 1) if last_snap else 0.0,
        "prom_p95_ms": round(last_snap.p95_latency_ms, 1) if last_snap else 0.0,
        "prom_5xx_pct": round(last_snap.error_5xx_rate_pct, 2) if last_snap else 0.0,
        "prom_invalid_pct": round(last_snap.invalid_output_rate_pct, 2) if last_snap else 0.0,
        "pass_expectation": (triggered == expected_rollback),
        "reasons": last_reasons,
    }


def main() -> int:
    load_dotenv(REPO_ROOT / ".env")
    parser = argparse.ArgumentParser(
        description="Benchmark tải sạch & Fault Injection chốt ngưỡng Fast Path."
    )
    parser.add_argument("--_serve-fault-port", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--serving-url",
        default=None,
        help="URL Serving có sẵn cho Pha A (mặc định tự mở server test trên port 8001).",
    )
    parser.add_argument("--port", type=int, default=0, help="0 = tự chọn port rảnh")
    parser.add_argument("--prometheus-url", default="http://127.0.0.1:9090")
    parser.add_argument(
        "--poll-interval",
        type=int,
        default=8,
        help="Chu kỳ poll khi đo nhanh Pha B (giây); dùng 30 cho --production-timing.",
    )
    parser.add_argument("--window", default="25s")
    parser.add_argument("--production-timing", action="store_true")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=REPO_ROOT / "logs" / "fastpath_benchmark_report.json",
    )
    args = parser.parse_args()

    if args._serve_fault_port is not None:
        _run_fault_server(args._serve_fault_port)
        return 0

    poll_sec = 30 if args.production_timing else args.poll_interval
    win = "5m" if args.production_timing else args.window
    run_tag = f"fp{int(time.time()) % 100000}"

    sample_csv = REPO_ROOT / "data" / "sample" / "beijing_multisite_features.csv"
    smoke_payloads = load_smoke_payloads(sample_csv, max_samples=12)
    single_payload = smoke_payloads[0]
    batch_payload = {"features": [p["features"][0] for p in smoke_payloads[:12]]}

    # --- KHỞI ĐỘNG 1 SERVER BENCHMARK DUY NHẤT (tránh tải lại model MLflow nhiều lần) ---
    env_a = f"{run_tag}_clean"
    bench_proc, actual_port = _spawn_bench_server(args.port, env_a)
    bench_url = f"http://127.0.0.1:{actual_port}"
    try:
        # --- PHA A: BENCHMARK TẢI SẠCH ---
        print("\n[*] PHA A: Chạy Benchmark tải sạch (4 kịch bản)...")
        base_url_a = args.serving_url.rstrip("/") if args.serving_url else bench_url
        env_query_a = os.getenv("ENVIRONMENT", "demo") if args.serving_url else env_a
        phase_a = run_phase_a_clean_benchmark(
            base_url_a,
            args.prometheus_url,
            env_query_a,
            single_payload,
            batch_payload,
        )

        rec_p95 = phase_a["recommended_p95_ms"]
        print("\n" + "=" * 92)
        print("PHA A — KẾT QUẢ BENCHMARK TẢI SẠCH (CLIENT-SIDE & PROMETHEUS)")
        print("=" * 92)
        print(
            f"{'Kịch bản':<24} | {'Reqs':>5} | {'5xx':>4} | {'P50':>8} | {'P95':>8} | {'P99':>8} | {'Max':>8}"
        )
        print("-" * 92)
        for name, s in phase_a["workloads"].items():
            print(
                f"{name:<24} | {s['requests']:>5} | {s['errors_5xx']:>4} | "
                f"{s['p50_ms']:>6.2f}ms | {s['p95_ms']:>6.2f}ms | {s['p99_ms']:>6.2f}ms | {s['max_ms']:>6.2f}ms"
            )
        pc = phase_a["prometheus_clean_check"]
        print("-" * 92)
        print(
            f"[Prometheus Check] reqs={pc['total_requests']} | Prom P95={pc['prom_p95_ms']}ms | "
            f"5xx={pc['error_5xx_rate_pct']}% | invalid={pc['invalid_output_rate_pct']}% | "
            f"False Positive={pc['false_positive']}"
        )
        print(
            f"[Đề xuất ngưỡng P95] max(500ms, 2*P95_concurrent, 3*max(P99_post_reload, Prom_P95)) -> "
            f"FAST_PATH_P95_MS = {rec_p95:.0f} ms"
        )
        print("=" * 92)

        # --- PHA B: FAULT INJECTION ---
        print(
            f"\n[*] PHA B: Chạy Fault Injection (ngưỡng P95={rec_p95:.0f}ms, poll={poll_sec}s, win={win})..."
        )
        fault_specs = [
            (
                "1_latency_transient_1cycle",
                {"delay_ms": rec_p95 + 150.0},
                single_payload,
                25,
                True,  # transient_only -> chỉ lỗi chu kỳ 1 rồi hết
                False,  # kỳ vọng KHÔNG rollback
            ),
            (
                "2_latency_sustained_3cycles",
                {"delay_ms": rec_p95 + 150.0},
                single_payload,
                25,
                False,
                True,  # kỳ vọng ROLLBACK
            ),
            (
                "3_http_5xx_below_0.5pct",
                {"error_5xx_every": 200, "error_5xx_offset": 0},
                batch_payload,
                80,
                False,
                False,  # ~0.5% < 1.0% (lỗi ở req #200, không nổ ở req #1 gây flaky) -> KHÔNG rollback
            ),
            (
                "4_http_5xx_breach_4pct_batch12",
                {"error_5xx_every": 25},
                batch_payload,
                50,
                False,
                True,  # 4.0% > 1.0% (batch 12 trạm không bị pha loãng!) -> ROLLBACK
            ),
            (
                "5_invalid_output_breach_4pct",
                {"invalid_every": 25, "invalid_value": 2500.0},
                single_payload,
                50,
                False,
                True,  # 4.0% > 0.1% -> ROLLBACK
            ),
        ]

        phase_b: list[dict[str, Any]] = []
        for sid, fcfg, pay, req_cnt, trans, exp_rb in fault_specs:
            print(f"    -> Đang chạy kịch bản: {sid} ...")
            res = run_fault_scenario(
                bench_url,
                args.prometheus_url,
                run_tag,
                sid,
                fcfg,
                pay,
                smoke_payloads,
                p95_threshold_ms=rec_p95,
                poll_interval_sec=poll_sec,
                window=win,
                requests_per_cycle=req_cnt,
                transient_only=trans,
                expected_rollback=exp_rb,
            )
            phase_b.append(res)
    finally:
        _stop_proc(bench_proc)

    print("\n" + "=" * 118)
    print("PHA B — KẾT QUẢ FAULT INJECTION (SMOKE TEST vs. LIVE PROMETHEUS POLLING)")
    print("=" * 118)
    print(
        f"{'Kịch bản':<32} | {'Expect':>6} | {'Smoke':>6} | {'Live':>6} | "
        f"{'P95(Prom)':>9} | {'5xx%':>6} | {'Inv%':>6} | {'TTD(prod)':>9} | {'PASS':>4}"
    )
    print("-" * 118)
    for r in phase_b:
        exp_s = "RB" if r["expected_rollback"] else "OK"
        smk_s = "BLOCK" if r["smoke_blocked"] else "PASS"
        liv_s = "RB" if r["live_triggered"] else "OK"
        ttd_s = f"~{r['prod_equivalent_ttd_sec']}s" if r["prod_equivalent_ttd_sec"] else "N/A"
        ok_s = "PASS" if r["pass_expectation"] else "FAIL"
        print(
            f"{r['scenario']:<32} | {exp_s:>6} | {smk_s:>6} | {liv_s:>6} | "
            f"{r['prom_p95_ms']:>7.1f}ms | {r['prom_5xx_pct']:>5.2f}% | "
            f"{r['prom_invalid_pct']:>5.2f}% | {ttd_s:>9} | {ok_s:>4}"
        )
    print("=" * 118)

    report = {
        "phase_a_clean": phase_a,
        "phase_b_fault_injection": phase_b,
        "recommended_fast_path_config": {
            "p95_latency_ms": rec_p95,
            "error_5xx_rate_pct": 1.0,
            "invalid_output_rate_pct": 0.1,
            "window": "5m",
            "min_requests": 20,
            "consecutive_breaches": 3,
            "poll_interval_sec": 30,
        },
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[*] Đã lưu báo cáo JSON tại: {args.output_json}")
    return 0 if all(r["pass_expectation"] for r in phase_b) else 1


if __name__ == "__main__":
    sys.exit(main())
