# Sprint 3 Evidence — Fast Path Benchmark & Rollback Watchdog trên Beijing Replay Q1 2016

- **Ngày thực nghiệm:** 2026-12-20
- **Môi trường chạy:** Windows 11 (`win32`, Python `3.11.9` `.venv`) + Docker Compose (`minio`, `minio-init`, `postgres`, `mlflow`, `prometheus`)
- **Commit đối chiếu:**
  - `main`: `fe88e94` (chạy `scripts/benchmark_fast_path.py`)
  - PR #81 (`feat/vietnam-replay-2016-configs`): `279b5c1` (tạo Beijing Replay Q1 2016 và chạy `scripts/demo_watchdog_replay.py --prefix beijing_2016_q1_delay`)

---

## 1. Fast Path Benchmark trên `main` (So sánh Sprint 2 vs Sprint 3)

Chạy lại `scripts/benchmark_fast_path.py` trên nhánh `main` (`fe88e94`) với cùng bộ kịch bản tải sạch (Pha A) và bơm lỗi (Pha B) để đối chiếu với kết quả Sprint 2 (09/12/2026).

### 1.1. Pha A — Tải sạch (Client-side & Prometheus)

| Kịch bản / Chỉ số | Sprint 2 (09/12) | Sprint 3 trên `main` (20/12) | Ngưỡng Fast Path | Kết luận |
| :--- | :---: | :---: | :---: | :---: |
| `single_1row` (120 reqs) — P50 / P95 / P99 | `13.53` / `34.22` / `71.61 ms` | **`16.96` / `33.60` / `41.32 ms`** | P95 `< 500 ms` | ĐẠT |
| `minibatch_12stations` (120 reqs) — P50 / P95 / P99 | `17.20` / `35.02` / `51.46 ms` | **`19.77` / `33.36` / `40.10 ms`** | P95 `< 500 ms` | ĐẠT |
| `concurrent_8w_batch12` (240 reqs) — P50 / P95 / P99 | `136.91` / `242.82` / `274.93 ms` | **`97.91` / `164.31` / `178.57 ms`** | P95 `< 500 ms` | ĐẠT |
| `post_reload_immediate` (40 reqs) — P95 | `30.76 ms` (reload HTTP `0`) | **`28.99 ms`** (reload HTTP `200`, `521.31 ms`) | P95 `< 500 ms` | ĐẠT |
| **Prometheus `prom_p95_ms` (tải sạch)** | `48.47 ms` | **`24.38 ms`** | `< 500 ms` | ĐẠT |
| Tỷ lệ HTTP 5xx / Invalid Output (tải sạch) | `0.0%` / `0.0%` | **`0.0%` / `0.0%`** | `< 1.0%` / `< 0.1%` | ĐẠT |
| **False Positive (tải sạch)** | `false` (`0%`) | **`false` (`0%`)** | `0%` | ĐẠT |

### 1.2. Pha B — Fault Injection (5 kịch bản)

| # | Kịch bản | Kỳ vọng Rollback | Smoke Test chặn | Live Polling kích hoạt | TTD Live (Prod equiv.) | Số đo Prometheus | Kết quả |
| :-: | :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| 1 | `1_latency_transient_1cycle` | `false` | `true` (`3.34s`) | `false` | N/A | P95 `42.2 ms` | **PASS** |
| 2 | `2_latency_sustained_3cycles` | `true` | `true` (`3.37s`) | `true` (4 chu kỳ) | `51.64s` (`120s`) | P95 `975.0 ms > 500 ms` | **PASS** |
| 3 | `3_http_5xx_below_0.5pct` | `false` | `false` (`0.06s`) | `false` | N/A | 5xx `0.6% <= 1.0%` | **PASS** |
| 4 | `4_http_5xx_breach_4pct_batch12` | `true` | `true` (`0.06s`) | `true` (4 chu kỳ) | `35.62s` (`120s`) | 5xx `4.0% > 1.0%` | **PASS** |
| 5 | `5_invalid_output_breach_4pct` | `true` | `true` (`0.08s`) | `true` (4 chu kỳ) | `35.37s` (`120s`) | Invalid `4.0% > 0.1%` | **PASS** |

- **Nhận xét:** Trên `main` mới nhất (`fe88e94`), toàn bộ tải sạch có P95 thấp hơn nhiều so với ngưỡng `500 ms` (Prometheus P95 đạt `24.38 ms`, concurrent 8 luồng P95 cải thiện từ `242.82 ms` xuống `164.31 ms`), `reload` trả về HTTP `200` trong `521.31 ms`, **0% báo nhầm**, và **5/5 kịch bản Fault Injection đều PASS**.

---

## 2. Watchdog Slow Path trên Beijing Replay Q1 2016 (`0h / 24h / 72h`)

Thực nghiệm chạy trên bộ dữ liệu Beijing Replay Q1 2016 (`beijing_2016_q1_delay{0,24,72}h`) sinh từ nhánh **PR #81 (`279b5c1`)** cùng MLflow Registry thật (`pm25_forecasting_replay_demo`).

### 2.1. Tổng hợp 3 chỉ số chính cho Sprint 3

| Chỉ số | Kết quả đo thực tế |
| :--- | :--- |
| **Số lần quay về model cũ (Rollback count)** | **`3 / 3`** kịch bản model tệ (`0h`, `24h`, `72h`) đều tự động rollback `@champion` từ `v2 -> v1` và gắn tag `rollback_rejected=true` |
| **Thời gian phát hiện & rollback (Detection time)** | **`14h`** (delay `0h`), **`38h`** (delay `24h`), **`86h`** (delay `72h`) — đều ứng với `Bake elapsed = 13.0h` kể từ khi nhãn bắt đầu mở khóa |
| **Số lần báo nhầm (False positives)** | **`0`** trên kịch bản Control (model tốt trong suốt `72h` đầu: `NO_ACTION`, giữ `v2 -> v2`, `rejected=false`) |

### 2.2. Bảng tổng kết thực tế từ terminal

```text
==============================================================================================================
KẾT QUẢ CHẠY WATCHDOG TRÊN BEIJING REPLAY (0h / 24h / 72h)
==============================================================================================================
Kịch bản                 | Delay | Action     | Số giờ -> Rollback | Bake elapsed |   Champion | Rejected
--------------------------------------------------------------------------------------------------------------
Control (Model tốt)      |    0h | NO_ACTION  |                N/A |          N/A |     v2->v2 |    false
Model tệ (+25 µg/m³)     |    0h | ROLLBACK   |                14h |        13.0h |     v2->v1 |     true
Model tệ (+25 µg/m³)     |   24h | ROLLBACK   |                38h |        13.0h |     v2->v1 |     true
Model tệ (+25 µg/m³)     |   72h | ROLLBACK   |                86h |        13.0h |     v2->v1 |     true
==============================================================================================================
```

### 2.3. Diễn giải cơ chế kích hoạt
- **Control (Model tốt, `0h`):** Trong suốt 72 giờ giám sát không có lần báo nhầm nào (`NO_ACTION`, `v2 -> v2`).
- **Model tệ (`+25 µg/m³`):** Khi nhãn thực tế mở khóa đủ cửa sổ đánh giá và vi phạm liên tiếp `>= 3h` (`Rolling 24h MAE = 25.86 > 22.55 µg/m³` và `|Rolling 24h Bias| = 25.86 > 8.00 µg/m³` tại `Bake elapsed = 13.0h`, cộng `1h` forecast horizon), Watchdog tự động rollback `@champion` từ `v2` về `v1`, gắn `rollback_rejected=true` lên `v2` và ghi `rollback_audit.jsonl`:
  - Delay `0h` → rollback tại giờ thứ **`14h`**
  - Delay `24h` → rollback tại giờ thứ **`38h`** (`14h + 24h`)
  - Delay `72h` → rollback tại giờ thứ **`86h`** (`14h + 72h`)

---

## 3. Hướng dẫn tái lập (Reproducibility) & Xử lý lỗi thường gặp

### 3.1. Chạy lại Fast Path Benchmark trên `main`

```powershell
# Windows (PowerShell)
docker compose up -d minio minio-init postgres mlflow prometheus
.\.venv\Scripts\python.exe scripts\benchmark_fast_path.py --output-json logs\fastpath_benchmark_sprint3_main.json
```

### 3.2. Chạy Watchdog Slow Path trên Beijing Replay Q1 2016 (sau khi PR #81 được merge)

```powershell
# Windows (PowerShell)
docker compose up -d minio minio-init postgres mlflow
$env:MINIO_ENDPOINT = "http://localhost:9000"
$env:MINIO_ROOT_USER = "minioadmin"
$env:MINIO_ROOT_PASSWORD = "minioadmin123"
.\.venv\Scripts\python.exe -m ingest.historical_datasets --upload-minio
.\.venv\Scripts\python.exe -m ingest.replay_simulator --window q1 --all-delays

# Bật UTF-8 để tránh UnicodeEncodeError khi pipe log trên Windows PowerShell
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
.\.venv\Scripts\python.exe -X utf8 scripts\demo_watchdog_replay.py --prefix beijing_2016_q1_delay
```

```bash
# Linux / macOS (Bash / Zsh)
docker compose up -d minio minio-init postgres mlflow
export MINIO_ENDPOINT=http://localhost:9000
export MINIO_ROOT_USER=minioadmin
export MINIO_ROOT_PASSWORD=minioadmin123
.venv/bin/python -m ingest.historical_datasets --upload-minio
.venv/bin/python -m ingest.replay_simulator --window q1 --all-delays
.venv/bin/python scripts/demo_watchdog_replay.py --prefix beijing_2016_q1_delay
```

### 3.3. Lỗi thường gặp khi chạy trên Windows
1. **`ConnectionRefusedError` (`localhost:9000` / `localhost:5000`):** Kiểm tra `docker compose ps` đảm bảo `minio` và `mlflow` đã ở trạng thái `Up (healthy)`.
2. **`NoCredentialsError` khi chạy `replay_simulator`:** Khai báo lại 3 biến `MINIO_ENDPOINT`, `MINIO_ROOT_USER`, `MINIO_ROOT_PASSWORD` trong cùng cửa sổ terminal.
3. **`UnicodeEncodeError: 'charmap' codec can't encode character '\u2713'` khi pipe log trên Windows PowerShell:** Thêm `-X utf8` hoặc đặt `$env:PYTHONUTF8 = "1"` trước khi chạy `demo_watchdog_replay.py`.

---

## 4. Ghi chú phụ thuộc & rà soát PR liên quan

- **PR #81 (`feat/vietnam-replay-2016-configs`, commit `279b5c1`):** Đã kiểm thử thực tế lệnh mục 6 `docs/replay_simulator.md` trên Q1 2016. Nếu PR #81 thay đổi mốc quý trước khi merge vào `main`, báo cáo này sẽ được chạy lại và cập nhật số liệu cho khớp `main` trước hạn `25/12`.
- **PR #83 (`fix/verify-champion-same-week`):** Đã kiểm tra tương thích với Watchdog (`pytest` 61/61 pass trên Windows).
- **PR #84 (`feat/retraining-policy-metrics`):** Đã kiểm tra tương thích schema `MODEL_ROLLBACK` giữa `rollback_audit.jsonl` và `RollbackMonitor` (`pytest` 53/53 pass trên Windows).
