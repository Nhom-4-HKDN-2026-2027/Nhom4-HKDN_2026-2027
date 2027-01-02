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

## 3. Mở rộng kiểm chứng Q4 2016 (Mùa khói mù) & Độ nhạy `+5 µg/m³` — So sánh Q1 vs Q4 2016

Thực nghiệm bổ sung ngày `2026-12-25` trên dữ liệu Beijing Replay **Q4 2016** (`beijing_2016_q4_delay{0,24,72}h`, gồm 2 mốc deploy: đầu tháng 11 `2016-11-01T00:00:00Z` và đỉnh khói mù tháng 12 `2016-12-15T00:00:00Z`) cùng mức lệch nhỏ **`+5 µg/m³`** (`--max-hours 150`, log gốc trên R2: `s3://nhom4-data/reports/watchdog/v1/watchdog_replay_q4_bias5_evidence.txt`, SHA-256 `93de0fdb640afa5c...`).

### 3.1. Bảng so sánh trực tiếp Q1 2016 vs Q4 2016 (`0h / 24h / 72h`)

| Quý / Mốc Deploy | Kịch bản | Delay `0h` | Delay `24h` | Delay `72h` | Bake elapsed | Kết luận & Nguyên nhân kích hoạt |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Q1 2016** (`2016-02-01`) | Control (Model tốt) | `NO_ACTION` | `NO_ACTION` | `NO_ACTION` | N/A | **0/3 báo nhầm** (giữ `v2`, MAE đỉnh `16.46 < 22.55`) |
| **Q1 2016** (`2016-02-01`) | Model tệ (`+5 µg/m³`) | `EMIT_DRIFT` (`139h`) | `NO_ACTION` | `NO_ACTION` | `138.0h` (ngoài Bake) | **0/3 rollback** trong Bake `72h` (dưới ngưỡng \|Bias\| `> 8.00`) |
| **Q1 2016** (`2016-02-01`) | Model tệ (`+10 µg/m³`) | `ROLLBACK` (`14h`) | `ROLLBACK` (`38h`) | `ROLLBACK` (`86h`) | `13.0h` | **3/3 rollback** (\|Bias\| `= 10.86 > 8.00`) |
| **Q1 2016** (`2016-02-01`) | Model tệ (`+25 µg/m³`) | `ROLLBACK` (`14h`) | `ROLLBACK` (`38h`) | `ROLLBACK` (`86h`) | `13.0h` | **3/3 rollback** (`MAE = 25.86 > 22.55` & \|Bias\| `= 25.86 > 8.00`) |
| **Q4 2016** (`2016-11-01`) | **Control (Model tốt)** | **ROLLBACK** (`55h`) | **ROLLBACK** (`79h`) | **ROLLBACK** (`127h`) | **`54.0h`** | **3/3 BÁO NHẦM** (`MAE ≤ 18.29 < 22.55`, nhưng \|Bias\| `= 8.17 > 8.00`) |
| **Q4 2016** (`2016-11-01`) | Model tệ (`+5 µg/m³`) | `EMIT_DRIFT` (`76h`) | `EMIT_DRIFT` (`100h`) | `EMIT_DRIFT` (`148h`) | `75.0h` | **0/3 rollback** (`+5` bù ngược trễ pha tăng PM2.5 nên qua Bake `72h`) |
| **Q4 2016** (`2016-11-01`) | Model tệ (`+10 µg/m³`) | `ROLLBACK` (`19h`) | `ROLLBACK` (`43h`) | `ROLLBACK` (`91h`) | `18.0h` | **3/3 rollback** (\|Bias\| `= 8.58 > 8.00`) |
| **Q4 2016** (`2016-12-15`, khói mù) | **Control (Model tốt)** | **ROLLBACK** (`18h`) | **ROLLBACK** (`42h`) | **ROLLBACK** (`90h`) | **`17.0h`** | **3/3 BÁO NHẦM** (`MAE ≤ 13.47 < 22.55`, nhưng \|Bias\| `= 11.17 > 8.00`) |
| **Q4 2016** (`2016-12-15`, khói mù) | Model tệ (`+5 µg/m³`) | `ROLLBACK` (`16h`) | `ROLLBACK` (`40h`) | `ROLLBACK` (`88h`) | `15.0h` | **3/3 rollback** (\|Bias\| `= 10.36 > 8.00`) |
| **Q4 2016** (`2016-12-15`, khói mù) | Model tệ (`+10 µg/m³`) | `ROLLBACK` (`14h`) | `ROLLBACK` (`38h`) | `ROLLBACK` (`86h`) | `13.0h` | **3/3 rollback** (\|Bias\| `= 10.71 > 8.00`) |
| **Q4 2016** (`2016-12-15`, khói mù) | Model tệ (`+25 µg/m³`) | `ROLLBACK` (`14h`) | `ROLLBACK` (`38h`) | `ROLLBACK` (`86h`) | `13.0h` | **3/3 rollback** (vượt cả MAE & \|Bias\|) |

### 3.2. Phân tích nguyên nhân & So sánh 2 quý (Q1 vs Q4)
- **Giới hạn phát hiện lỗi nhỏ (`+5 µg/m³`):** Trên Q1 2016, mức lệch `+5 µg/m³` cho **0/3 rollback** trong Bake Window `72h` (chỉ ghi nhận `EMIT_DRIFT_EVENT` tại `139h` ở `0h` delay). Trong khi đó `+10 µg/m³` đều rollback **`3/3`** trên cả Q1 (`14/38/86h`) lẫn Q4 (`19/43/91h` ở T11 và `14/38/86h` ở T12). Xác nhận ranh giới phát hiện lỗi lệch hệ thống nằm giữa **`+5`** và **`+10 µg/m³`** (ngưỡng `|Bias| > 8.00 µg/m³`).
- **Khác biệt lớn giữa Q1 và mùa khói mù Q4 (Control):**
  - **Q1 2016:** Model tốt giữ an toàn tuyệt đối (**`0/3` báo nhầm**).
  - **Q4 2016:** Model tốt bị **rollback nhầm `3/3`** ở cả đầu tháng 11 (`55h / 79h / 127h`, `Bake 54h`) lẫn đỉnh khói mù tháng 12 (`18h / 42h / 90h`, `Bake 17h`).
- **Nguyên nhân gốc rễ:** **Không phải do ngưỡng MAE `22.55`** (MAE của Control ở Q4 chỉ đạt `≤ 18.29` ở T11 và `≤ 13.47` ở T12), mà do **ngưỡng tuyệt đối cố định `|Rolling 24h Bias| > 8.00 µg/m³`**. Trong mùa khói mù Q4, PM2.5 tăng dốc liên tục suốt nhiều giờ khiến dự báo 1h-ahead bị trễ pha về một phía, đẩy `|Rolling 24h Bias|` tự nhiên vượt `8.00` (`8.17` và `11.17 µg/m³`).
- **Giải pháp đề xuất:** Chuyển luật Bias từ ngưỡng tuyệt đối cố định sang **so sánh trực tiếp `|Bias|` của `@champion` với `Persistence` trên cùng cửa sổ 24h** (chỉ rollback khi `|Bias_champion| > |Bias_persistence| + 8.00 µg/m³` trong `≥ 3h` liên tiếp). Cách này khớp với Tier 1 Persistence Gate của toàn dự án, tận dụng cột `y_pred_persistence` sẵn có (không tốn thêm CPU), triệt tiêu đúng trễ pha mùa khói mù Q4 mà vẫn bắt nhạy lỗi hệ thống ngay cả khi nền PM2.5 cao đi ngang.

---

## 4. Kiểm chứng sau khi áp nguyên tắc tương đối theo Persistence cho Slow Path (`2026-12-27`)

Đã triển khai bộ 3 luật Slow Path đối chiếu trực tiếp với `Persistence` trên cùng cửa sổ 24h trong `watchdog/evaluators.py` & `watchdog/models.py` (chỉ đọc các cột Persistence tường minh như `y_pred_persistence` / `persistence_prediction` / `baseline_prediction` / `error_persistence` — cố ý loại trừ `pm25_lag_1h` để tránh nhầm mốc `t-1h` trễ 2h trong Feature Table `CONTRACTS.md §1.2`; 0 CPU thêm, giữ tương thích ngược khi thiếu cột baseline; biên đệm mặc định `persistence_margin_multiplier = 1.05`):
- **Bias:** `|Rolling 24h Bias| > |Bias_persistence| + 8.00 µg/m³` (`≥ 3h` liên tiếp).
- **RMSE:** `Rolling 24h RMSE > max(38.25, 1.05 * RMSE_persistence)` (`≥ 3h` liên tiếp).
- **MAE:** `Rolling 24h MAE > max(22.55, 1.05 * MAE_persistence)` (`≥ 3h` liên tiếp).

Kèm 22/22 unit tests PASS trong `tests/test_rollback_watchdog.py`, chạy lại trọn bộ **36 kịch bản replay** Q1 & Q4 (`0h / 24h / 72h`, log gốc trên R2: `s3://nhom4-data/reports/watchdog/v1/watchdog_replay_q1_q4_relative_bias_rmse_evidence.txt`, SHA-256 `7b9eba8c5b8cdded...`) và kiểm chứng trực tiếp trên **model LightGBM thật** (`BeijingTrainer`, cửa sổ train 365 ngày).

### 4.1. Bảng đối chiếu Trước vs Sau khi áp Persistence-Relative Slow Path (`0h / 24h / 72h`)

| Quý / Mốc Deploy | Kịch bản | Trước sửa (Ngưỡng cứng tuyệt đối) | Bước 1: Chỉ sửa Bias | Bước 2: Đủ 3 luật (`1.05×` Persistence) | Đánh giá thay đổi |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Q1 2016** (`2016-02-01`) | Control (Model tốt) | `NO_ACTION` (`0/3`) | `NO_ACTION` (`0/3`) | **`NO_ACTION` (`0/3`)** | Giữ nguyên `0/3` báo nhầm |
| **Q1 2016** (`2016-02-01`) | Model tệ (`+5 µg/m³`) | `EMIT_DRIFT` (`139h`, `0h`) | `EMIT_DRIFT` (`139h`, `0h`) | `EMIT_DRIFT` (`141h`, `0h`) | Ranh giới nhất quán `> +5` trong Bake `72h` |
| **Q1 2016** (`2016-02-01`) | Model tệ (`+10 µg/m³`) | `ROLLBACK` (`14/38/86h`, `3/3`) | `ROLLBACK` (`14/38/86h`, `3/3`) | **`ROLLBACK` (`14/38/86h`, `3/3`)** | Giữ nguyên độ nhạy (`10.86 > 0.86 + 8.00`) |
| **Q1 2016** (`2016-02-01`) | Model tệ (`+25 µg/m³`) | `ROLLBACK` (`14/38/86h`, `3/3`) | `ROLLBACK` (`14/38/86h`, `3/3`) | **`ROLLBACK` (`14/38/86h`, `3/3`)** | Vượt cả relative MAE (`25.86 > 22.55`) & Bias |
| **Q4 2016** (`2016-11-01`) | **Control (Model tốt)** | **ROLLBACK (`55/79/127h`, `3/3` FP)** | **`NO_ACTION` (`0/3` FP)** | **`NO_ACTION` (`0/3` FP)** | **Triệt tiêu hoàn toàn báo nhầm T11 (`3/3 → 0/3`)** |
| **Q4 2016** (`2016-11-01`) | Model tệ (`+5 µg/m³`) | `EMIT_DRIFT` (`76/100/148h`) | `EMIT_DRIFT` (`76/100/148h`) | `EMIT_DRIFT` (`78/102/150h`) | Nhất quán (ngoài Bake `72h`) |
| **Q4 2016** (`2016-11-01`) | Model tệ (`+10 µg/m³`) | `ROLLBACK` (`19/43/91h`, `3/3`) | `ROLLBACK` (`32/56/104h`, `3/3`) | **`ROLLBACK` (`32/56/104h`, `3/3`)** | Bắt đủ `3/3` trong Bake (`31.0h`, `10.79 > 0.79 + 8.00`) |
| **Q4 2016** (`2016-11-01`) | Model tệ (`+25 µg/m³`) | `ROLLBACK` (`14/38/86h`, `3/3`) | `ROLLBACK` (`14/38/86h`, `3/3`) | **`ROLLBACK` (`14/38/86h`, `3/3`)** | Bắt tức thì (`Bake 13.0h`) |
| **Q4 2016** (`2016-12-15`, khói mù) | **Control (Model tốt)** | **ROLLBACK (`18/42/90h`, Bias `11.17`)** | ROLLBACK (`23/47/95h`, RMSE `43.21`) | **`NO_ACTION` (`0/3` FP trọn `72/96/144h`)** | **Triệt tiêu hoàn toàn báo nhầm đỉnh khói mù (`3/3 → 0/3`)** |
| **Q4 2016** (`2016-12-15`, khói mù) | Model tệ (`+5 µg/m³`) | ROLLBACK (`16/40/88h`, Bias) | ROLLBACK (`23/47/95h`, RMSE) | `EMIT_DRIFT` (`80/104h`, `0h/24h`) | Nhất quán ranh giới `> +5` trong Bake `72h` |
| **Q4 2016** (`2016-12-15`, khói mù) | Model tệ (`+10 µg/m³`) | `ROLLBACK` (`14/38/86h`, `3/3`) | `ROLLBACK` (`14/38/86h`, `3/3`) | **`ROLLBACK` (`14/38/86h`, `3/3`)** | Bắt tức thì (`10.57 > 0.57 + 8.00`) |
| **Q4 2016** (`2016-12-15`, khói mù) | Model tệ (`+25 µg/m³`) | `ROLLBACK` (`14/38/86h`, `3/3`) | `ROLLBACK` (`14/38/86h`, `3/3`) | **`ROLLBACK` (`14/38/86h`, `3/3`)** | Bắt tức thì (`Bake 13.0h`) |

### 4.2. Kiểm chứng bổ sung trên Model LightGBM thật (`BeijingTrainer`, 365 ngày)
- **Control (LightGBM tốt, `bias = 0`):** **`0 / 3` báo nhầm** trên cả `Q1 02-01` (peak MAE `16.52`), `Q4 11-01` (peak MAE `19.33`) và **đỉnh khói mù đỏ `Q4 12-15`** (peak MAE `43.89`, RMSE `65.38` — trước khi thêm biên đệm `+5%` từng bị báo nhầm tại `44h` khi chỉ kém Persistence đúng `+0.25 µg/m³` MAE).
- **Bắt lỗi thật trên LightGBM:** `+10 µg/m³` và `+25 µg/m³` đều bắt **`100%` ngay tại `14h`** trên cả 3 mốc; `+5 µg/m³` bắt ngay tại `14h` ở Q1 và Q4 T12.
- **Giữ nguyên cơ chế phát `EMIT_DRIFT_EVENT` ngoài `72h`:** Chạy trọn **92 ngày Q4 2016** (`2,208h`) không retrain, luật mới vẫn phát drift trên đủ **`12 / 12` trạm** (`MAE 41.91 > 26.86`, `RMSE 54.51 > 37.29`, `|Bias| 31.53 > 10.67`).

### 4.3. Kết luận & Kiến trúc phòng vệ 2 lớp
- **Kết quả:** Đạt **`0 / 9` báo nhầm** trên toàn bộ replay Q1 + Q4 và **`0 / 3` báo nhầm trên LightGBM thật** (kể cả đỉnh khói mù đỏ `15/12`), đồng thời giữ **`9 / 9` rollback** cho `+10 / +25 µg/m³` và **`12 / 12` trạm** phát drift suốt Q4.
- **Phối hợp 2 lớp chống rủi ro:** Lớp **Validation Gate 2–4 tuần** chặn model yếu hơn `v1` hoặc lệch nhẹ `≤ +5 µg/m³` từ trước khi deploy; lớp **Watchdog (`1.05×` Persistence + sàn PR #40)** làm lưới an toàn cuối cùng (0 CPU thêm, không tăng độ trễ Fast Path).

### 4.4. Giới hạn đã biết (Known Limitations)
- **Lỗi lệch nhỏ `+5 µg/m³` không kích hoạt tự quay về (`ROLLBACK`) trong Bake Window `72h` đầu:** Do sàn ngưỡng độ lệch tương đối `|Bias_champion| > |Bias_persistence| + 8.00 µg/m³` được giữ để loại bỏ hoàn toàn báo nhầm trong mùa khói mù Q4 (`0 / 9` replay, `0 / 3` LightGBM), mức lệch nhỏ `+5 µg/m³` không vượt ngưỡng trong 72h đầu mà chỉ phát `EMIT_DRIFT_EVENT` ở ngoài Bake Window (`78–150h`). Ranh giới phát hiện rollback an toàn của Watchdog nằm giữa `+5` và `+10 µg/m³`; các model lệch nhẹ `≤ +5 µg/m³` được kiểm soát ở lớp **Validation Gate `4 tuần`** (PR `#101`) trước khi promote lên `@champion`.

### 4.5. Log kiểm chứng trên Cloudflare R2 (`nhom4-data`)

| Tập log | R2 Object Key (`s3://nhom4-data/...`) | Dung lượng | SHA-256 |
| :--- | :--- | :---: | :--- |
| **36 kịch bản Q1 & Q4 (trước/sau sửa 3 luật)** | `reports/watchdog/v1/watchdog_replay_q1_q4_relative_bias_rmse_evidence.txt` | `4,875 bytes` | `7b9eba8c5b8cdded10171ceea9b1f984bdda967a62b910c0e4a595f093b72db0` |
| **Replay chi tiết Q4 & độ nhạy `+5 µg/m³` (trước sửa)** | `reports/watchdog/v1/watchdog_replay_q4_bias5_evidence.txt` | `161,426 bytes` | `93de0fdb640afa5c90e1fe3c6a7183afe2237f893ac2f2cbb4429dbab9b88072` |

Lệnh tải đối chiếu:
```bash
python scripts/shared_data.py pull reports/watchdog/v1/watchdog_replay_q1_q4_relative_bias_rmse_evidence.txt logs/watchdog_replay_q1_q4_relative_bias_rmse_evidence.txt
python scripts/shared_data.py pull reports/watchdog/v1/watchdog_replay_q4_bias5_evidence.txt logs/watchdog_replay_q4_bias5_evidence.txt
```

---
