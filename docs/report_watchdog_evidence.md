# Sprint 3 Evidence — Fast Path Benchmark & Rollback Watchdog trên Beijing Replay Q1 2016
- **Người tạo:** Minh Nguyệt
- **Ngày thực nghiệm:** 2026-12-20 (bổ sung Control `24h/72h` & kiểm tra độ nhạy `+10 µg/m³` ngày 2026-12-21)
- **Môi trường chạy:** Windows 11 (`win32`, Python `3.11.9` `.venv`) + Docker Compose (`minio`, `minio-init`, `postgres`, `mlflow`, `prometheus`)
- **Commit đối chiếu:**
  - `main`: `fe88e94` (chạy `scripts/benchmark_fast_path.py`)
  - `main`: `187adcc` (đã merge PR #81 — dữ liệu Beijing Replay Q1 2016 và chạy `scripts/demo_watchdog_replay.py --prefix beijing_2016_q1_delay`)

---

## 1. Fast Path Benchmark trên `main` (So sánh Sprint 2 vs Sprint 3)

Chạy lại `scripts/benchmark_fast_path.py` trên nhánh `main` (`fe88e94`) với cùng bộ sạch (Pha A) và bơm lỗi (Pha B) để đối chiếu với kết quả Sprint 2 (09/12/2026).

### 1.1. Pha A — Tải sạch (Client-side & Prometheus)

> **Chú thích nhanh (Pha A — Tải sạch):**
> - `single_1row` / `minibatch_12stations`: 120 lượt gọi đơn (1 trạm) và theo lô (12 trạm).
> - `concurrent_8w_batch12`: 8 luồng song song (240 lô) kiểm tra chịu tải cao.
> - `post_reload_immediate`: Nạp model nóng (`/reload`) rồi gọi ngay 40 lượt.
> - **P95 `< 500 ms`**: 95% lượt gọi phải nhanh hơn 500 ms; **False Positive**: `0%` (không báo nhầm khi hệ thống bình thường).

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

> **Chú thích nhanh (Pha B — Bơm lỗi):**
> - **Smoke Test** (`< 5s`): chặn lỗi ngay lúc nạp model; **Live Polling**: chỉ rollback khi vi phạm **3 chu kỳ liên tiếp**; **TTD**: thời gian phát hiện lỗi.
> - **Kịch bản 1 & 3** (trễ thoáng qua 1 chu kỳ / lỗi 5xx `~0.5% < 1%`): **không rollback** (chống báo nhầm).
> - **Kịch bản 2, 4 & 5** (trễ kéo dài `≥ 3` chu kỳ / lỗi 5xx `4% > 1%` / PM2.5 `> 1000` ở mức `4% > 0.1%`): **rollback**.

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

Thực nghiệm chạy trên bộ dữ liệu Beijing Replay Q1 2016 (`beijing_2016_q1_delay{0,24,72}h`) theo `main` (**`187adcc`**, đã merge PR #81) cùng MLflow Registry thật (`pm25_forecasting_replay_demo`).

> **Chú thích nhanh (Watchdog Slow Path):**
> - **Slow Path**: Đo sai số dự báo (MAE / Bias) khi nhãn PM2.5 thật về.
> - **Control vs Model tệ**: Model tốt (`0` báo nhầm ở cả 3 mức trễ `0h / 24h / 72h`) đối chứng model bơm lệch (`+25 µg/m³` và kiểm tra độ nhạy `+10 µg/m³`) để kiểm tra tự rollback `v2 → v1`.
> - **Delay (`0h / 24h / 72h`)**: Thời gian chờ nhãn thật về; **Bake Window (`72h`)**: Giai đoạn theo dõi model mới (Control chạy `delay + 72h` để phủ trọn 72h sau khi nhãn mở khóa), lỗi liên tiếp `≥ 3h` → tự quay về `v1` và khóa `v2` (`rollback_rejected=true`).

### 2.1. Tổng hợp 3 chỉ số chính cho Sprint 3

| Chỉ số | Kết quả đo thực tế |
| :--- | :--- |
| **Số lần quay về model cũ (Rollback count)** | **`3 / 3`** kịch bản model tệ `+25 µg/m³` (`0h`, `24h`, `72h`) đều tự động rollback `@champion` từ `v2 -> v1` và gắn tag `rollback_rejected=true` *(kiểm tra thêm độ nhạy `+10 µg/m³` cũng đạt **`3 / 3`**)* |
| **Thời gian phát hiện & rollback (Detection time)** | **`14h`** (delay `0h`), **`38h`** (delay `24h`), **`86h`** (delay `72h`) — đều ứng với `Bake elapsed = 13.0h` kể từ khi nhãn bắt đầu mở khóa |
| **Số lần báo nhầm (False positives)** | **`0 / 3`** trên cả 3 mức trễ của kịch bản Control (`0h`, `24h`, `72h`, chạy đủ `72h` Bake Window sau khi mở khóa nhãn — tương ứng `72h / 96h / 144h` mô phỏng: `NO_ACTION`, giữ `v2 -> v2`, `rejected=false`) |

### 2.2. Bảng tổng kết thực tế từ terminal (Control `0h / 24h / 72h` & Model tệ `+25 µg/m³`)

```text
==============================================================================================================
KẾT QUẢ CHẠY WATCHDOG TRÊN BEIJING REPLAY (0h / 24h / 72h)
==============================================================================================================
Kịch bản                 | Delay | Action     | Số giờ -> Rollback | Bake elapsed |   Champion | Rejected
--------------------------------------------------------------------------------------------------------------
Control (Model tốt)      |    0h | NO_ACTION  |                N/A |          N/A |     v2->v2 |    false
Control (Model tốt)      |   24h | NO_ACTION  |                N/A |          N/A |     v2->v2 |    false
Control (Model tốt)      |   72h | NO_ACTION  |                N/A |          N/A |     v2->v2 |    false
Model tệ (+25 µg/m³)     |    0h | ROLLBACK   |                14h |        13.0h |     v2->v1 |     true
Model tệ (+25 µg/m³)     |   24h | ROLLBACK   |                38h |        13.0h |     v2->v1 |     true
Model tệ (+25 µg/m³)     |   72h | ROLLBACK   |                86h |        13.0h |     v2->v1 |     true
==============================================================================================================
```

### 2.3. Tóm tắt cơ chế kích hoạt
- **Control (Model tốt, `0h / 24h / 72h`):** Chạy trọn vẹn `72h` Bake Window sau khi nhãn mở khóa (tổng thời gian mô phỏng `72h / 96h / 144h`), **0 / 3 báo nhầm** (`NO_ACTION`, giữ nguyên `v2`).
- **Model tệ (`+25 µg/m³`):** Khi nhãn thật về, Watchdog cần **14h** (`1h` dự báo + `13h` xác nhận lỗi vượt ngưỡng `≥ 3h` liên tiếp: MAE `25.86 > 22.55`, `|Bias| 25.86 > 8.00`) để tự quay về `v1`, khóa `v2` và ghi `rollback_audit.jsonl`:
  - Delay `0h` → rollback tại **`14h`**
  - Delay `24h` → rollback tại **`38h`** (`14h + 24h`)
  - Delay `72h` → rollback tại **`86h`** (`14h + 72h`)

### 2.4. Kiểm tra độ nhạy với lỗi nhỏ hơn (`+10 µg/m³`)

Chạy bổ sung `scripts/demo_watchdog_replay.py --prefix beijing_2016_q1_delay --deploy-time 2016-02-01T00:00:00Z --bad-bias 10 --max-hours 150` để đo giới hạn phát hiện của Watchdog khi mức lệch nhỏ hơn `+25 µg/m³`:

```text
Kịch bản                 | Delay | Action     | Số giờ -> Rollback | Bake elapsed |   Champion | Rejected
--------------------------------------------------------------------------------------------------------------
Model tệ (+10 µg/m³)     |    0h | ROLLBACK   |                14h |        13.0h |     v2->v1 |     true
Model tệ (+10 µg/m³)     |   24h | ROLLBACK   |                38h |        13.0h |     v2->v1 |     true
Model tệ (+10 µg/m³)     |   72h | ROLLBACK   |                86h |        13.0h |     v2->v1 |     true
```

- **Nhận xét giới hạn phát hiện:** Ở mức lệch `+10 µg/m³`, `Rolling 24h MAE` đạt `~12.08 µg/m³` (chưa vượt ngưỡng MAE `22.55 µg/m³`), nhưng luật **`|Rolling 24h Bias| > 8.00 µg/m³ (≥ 3h)`** vẫn kích hoạt tại `|Bias| = 10.86 µg/m³` và rollback thành công **`3 / 3`** sau `14h / 38h / 86h` (`Bake elapsed = 13.0h`). Như vậy, với lỗi lệch hệ thống (bias), giới hạn phát hiện của Watchdog nằm ở ngưỡng **`> 8.00 µg/m³`**.

---
