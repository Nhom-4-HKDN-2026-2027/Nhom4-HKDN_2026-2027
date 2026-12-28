# Báo cáo Thực nghiệm: Cổng chấm nhiều tuần (Multi-Week Validation Gate: 1 / 2 / 4 tuần)

- **Ngày thực nghiệm:** `2026-12-27`
- **Nhánh:** `feat/validation-gate-n-weeks` (trên nền `origin/main` commit `f33ca87`)
- **Log gốc (local artifact, không commit do `.gitignore`):** `logs/validation_gate_n_weeks_evidence.txt`
- **Unit tests:** `pytest tests/test_validation_gate_n_weeks.py` (**50 / 50 PASS**)
- **Cấu hình chung:** `training_window_days = 365`, `validation_window_weeks ∈ {1, 2, 4}` (mặc định giữ nguyên `1 tuần = 7 ngày`), `min_training_samples = 720`, `min_validation_samples = 24`.

---

## 1. Bảng so sánh cổng `1 / 2 / 4` tuần trên 2 ô nhận nhầm

### Ô 1 — `Q1 2016` · Trễ nhãn `72h` · Chính sách `Drift-triggered` (Lịch K2 12 trạm)
- **Mốc đối chiếu (`No update`, cổng 1 tuần):** `n = 24,785`, `MAE = 9.1098 µg/m³`, `Persistence MAE = 9.5499 µg/m³` *(khớp chính xác 4 chữ số thập phân với bảng `sprint3-final`)*.

| Cổng validation | Số mẫu chấm / lần | Retrain | Accept / Reject | MAE toàn quý (µg/m³) | Δ MAE vs `No update` | Tổng Retrain CPU (s) | Δ Retrain CPU vs `1w` | CPU bước chấm cổng (`eval_cpu`) | Δ `eval_cpu` / lần chấm | Kết luận chặn nhận nhầm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`1 tuần` (7d, mặc định)** | ~1,983 | 2 | **1 Accept** / 1 Reject | `9.1407` | **`+0.0309` (tệ hơn)** | `9.53s` | `0.00s` | `0.2969s` (`0.148s`/lần) | `0.000s` | **Nhận nhầm** tại `2016-02-06T16:00Z` |
| **`2 tuần` (14d)** | ~3,959 | 2 | 1 Accept / 1 Reject | **`9.0950`** | **`-0.0148` (tốt hơn)** | `11.00s` | `+1.47s` (`+0.74s`/lần) | `0.4688s` (`0.234s`/lần) | **`+0.086s`** | Không gây hại (MAE tốt hơn `No update`) |
| **`4 tuần` (28d)** | ~7,943 | 2 | **0 Accept / 2 Reject** | `9.1120` | `+0.0022` | `12.81s` | `+3.28s` (`+1.64s`/lần) | `0.9219s` (`0.461s`/lần) | **`+0.313s`** | **Chặn thành công** lần nhận nhầm (`gate2_champion`) |

**Chi tiết 2 lần retrain ở Q1 72h:**
- **Lần #1 (`2016-01-02T16:00Z`):** Bị **REJECT** ở cả 3 mức cổng (`1w`: `gate1_baseline`; `2w` & `4w`: `gate2_champion`).
- **Lần #2 (`2016-02-06T16:00Z`):** Cổng `1 tuần` chấp nhận (`candidate_mae = 8.2354` vs `champion_mae = 8.5042`) nhưng làm MAE toàn quý tăng từ `9.1098 → 9.1407`. Cổng **`4 tuần`** mở rộng tập chấm lên `7,961` mẫu (`candidate_mae = 7.8790` vs `champion_mae = 7.9047`) → **REJECT (`gate2_champion`)**, chặn dứt điểm lần nhận nhầm.

---

### Ô 2 — `Q4 2016` · Trễ nhãn `24h` · Chính sách `Error-threshold`
- **Mốc đối chiếu (`No update`, cổng 1 tuần trên `main`):** `n = 25,170`, `MAE = 10.9411 µg/m³`, `Persistence MAE = 11.7718 µg/m³`.
- **Tham số policy:** `ErrorThresholdPolicy(reference_error=9.3483, window=100, degradation=0.20, min_training_samples=720)` + `CooldownGuard(24h)`.

| Cổng validation | Số mẫu chấm / lần | Retrain | Accept / Reject | MAE toàn quý (µg/m³) | Δ MAE vs `No update` | Tổng Retrain CPU (s) | Δ Retrain CPU vs `1w` | CPU bước chấm cổng (`eval_cpu`) | Δ `eval_cpu` / lần chấm | Kết luận |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`1 tuần` (7d, mặc định)** | ~1,976 | 12 | 0 Accept / 12 Reject | `10.9411` | `0.0000` | `70.03s` | `0.00s` | `1.9531s` (`0.163s`/lần) | `0.000s` | Chặn `12/12` (không nhận nhầm) |
| **`2 tuần` (14d)** | ~3,962 | 12 | 0 Accept / 12 Reject | `10.9250` | `-0.0162` | `76.97s` | `+6.94s` (`+0.58s`/lần) | `2.8906s` (`0.241s`/lần) | **`+0.078s`** | Chặn `12/12` |
| **`4 tuần` (28d)** | ~7,901 | 12 | 0 Accept / 12 Reject | `10.9314` | `-0.0097` | `90.28s` | `+20.25s` (`+1.69s`/lần) | `5.6875s` (`0.474s`/lần) | **`+0.311s`** | Chặn `12/12` |

> **Ghi chú đối chiếu với PR #88 (`sprint3-final`):** Trong bảng `sprint3-final`, ô `Q4 24h Error-threshold` có `11` lần retrain và `MAE = 10.9857` (lệch nhẹ so với `main` do PR #88 dùng file `CALIBRATION_FROZEN.json` riêng trên R2 và cờ `strict_initial_targets=True` chưa merge vào `main`). Khi tái lập trên `main` hiện tại bằng ngưỡng chuẩn từ validation tuần đầu (`9.3483`), cả 3 mức cổng `1 / 2 / 4` tuần đều từ chối `12/12` lần retrain và cho số đo chi phí CPU tăng thêm rất ổn định qua 12 lần chấm liên tiếp.
>
> **Vì sao `0 Accept` nhưng MAE giữa `1w / 2w / 4w` vẫn lệch nhẹ (`~0.002–0.016 µg/m³`)?** Trong `models/update_policies/replay.py` (`run_replay`), hàm `select_windows(initial_history, first_time, config)` dùng chung `config.validation_window_days` cho cả bước chia tập train / early-stopping của **model khởi tạo `v1`** đầu quý (`7d / 14d / 28d`). Vì vậy khi đổi cổng sang `2w` hoặc `4w`, chính model `v1` ban đầu đã được huấn luyện với ranh giới cắt train & early-stopping dịch lùi 1–3 tuần so với mốc `No update (1w)` — giải thích độ lệch nhẹ ở cả **Ô 2** (`10.9411` vs `10.9250` vs `10.9314`) lẫn **Ô 1 cổng `4w`** (`9.1120` vs `9.1098`, `0 Accept`).

---

## 2. Tổng kết đánh đổi (Hiệu quả chặn vs Chi phí CPU tăng thêm)

| Cấu hình cổng | Chi phí CPU bước chấm cổng tăng thêm / lần | Tổng Retrain CPU tăng thêm / lần (gồm chọn cửa sổ + fit + chấm) | Đánh giá |
| :--- | :---: | :---: | :--- |
| **`1 tuần` (mặc định)** | `0.00s` | `0.00s` | Nhanh nhất, nhưng dễ bị nhiễu theo tuần đơn lẻ (lọt lần nhận nhầm `Q1 72h` làm tệ `+0.0309` MAE). |
| **`2 tuần`** | **`+0.08 – 0.09s`** / lần chấm | `+0.58 – 0.74s` / lần retrain | Tăng gấp đôi mẫu chấm (~4,000 mẫu), chi phí gần như không đáng kể; ở `Q1 72h` đưa MAE xuống `9.0950` (tốt hơn `No update`). |
| **`4 tuần`** | **`+0.31s`** / lần chấm | `+1.64 – 1.69s` / lần retrain | Tăng gấp 4 mẫu chấm (~8,000 mẫu); **chặn tuyệt đối 2/2 lần retrain** ở `Q1 72h` và **12/12** ở `Q4 24h` với chi phí chấm cổng chỉ thêm `~0.31s`/lần. |

---

## 3. Liên kết sang bảng Watchdog Q4 & `+5 µg/m³`
- Xem bảng so sánh trực tiếp Watchdog **Q1 vs Q4 2016 (`0h / 24h / 72h`)** và kiểm tra độ nhạy **`+5 µg/m³`** tại [`docs/report_watchdog_evidence.md`](./report_watchdog_evidence.md) *(mục 3 & 4 được cập nhật trong nhánh `fix/watchdog-q4-relative-bias`)*.
