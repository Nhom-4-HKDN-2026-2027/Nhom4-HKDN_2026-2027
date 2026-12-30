# Báo cáo Thực nghiệm: Cổng chấm nhiều tuần (Multi-Week Validation Gate: 1 / 2 / 4 tuần)

- **Ngày thực nghiệm (cập nhật bản cố định `v1 = 1 tuần`):** `2026-12-29`
- **Nhánh:** `feat/validation-gate-n-weeks` (trên nền `origin/main` commit `f33ca87`)
- **Log gốc trên Cloudflare R2 (`nhom4-data`):**
  - Object key: `s3://nhom4-data/reports/validation_gate/v1/validation_gate_n_weeks_evidence.txt` (`17,274 bytes`)
  - SHA-256: `e960e593e15853ee9f595de1815de0b6ac342c08c4c1eb2eeb401f1fafde33dd`
  - Lệnh tải đối chiếu: `python scripts/shared_data.py pull reports/validation_gate/v1/validation_gate_n_weeks_evidence.txt logs/validation_gate_n_weeks_evidence.txt`
- **Unit tests:** `pytest tests/test_validation_gate_n_weeks.py` (**52 / 52 PASS**, bao gồm test kiểm chứng `v1` bất biến trên `1w / 2w / 4w`)
- **Cấu hình chung:** `training_window_days = 365`, **`initial_validation_window_days = 7` (cố định 1 tuần cho model khởi tạo `v1` đầu quý)**, `validation_window_weeks ∈ {1, 2, 4}` (mặc định giữ nguyên `1 tuần = 7 ngày`), `min_training_samples = 720`, `min_validation_samples = 24`.

---

## 1. Bảng so sánh cổng `1 / 2 / 4` tuần trên 2 ô nhận nhầm (cố định `v1 = 1 tuần`)

> **Kiểm soát biến nhiễu (`v1` parity check):** Trong `models/update_policies/replay.py`, bước khởi tạo model `v1` đầu quý được khóa cố định `initial_validation_window_days = 7` khi quét `validation_window_weeks ∈ {1, 2, 4}`. Mọi lượt chạy trong cùng một quý đều bắt đầu từ **cùng 1 model `v1` giống hệt nhau** (`initial_fingerprint` trùng khớp 100%); khi không chấp nhận cập nhật (`0 Accept`), `Δ MAE = 0.0000` tuyệt đối.

### Ô 1 — `Q1 2016` · Trễ nhãn `72h` · Chính sách `Drift-triggered` (Lịch K2 12 trạm)
- **Mốc đối chiếu (`No update`, `v1` 1 tuần):** `n = 24,785`, `MAE = 9.1098 µg/m³`, `Persistence MAE = 9.5499 µg/m³` *(khớp chính xác 4 chữ số thập phân với bảng `sprint3-final`; `initial_fingerprint = 8ea737275f08...`)*.

| Cổng validation | Số mẫu chấm / lần | Retrain | Accept / Reject | MAE toàn quý (µg/m³) | Δ MAE vs `No update` | Tổng Retrain CPU (s) | Δ Retrain CPU vs `1w` | CPU bước chấm cổng (`eval_cpu`) | Δ `eval_cpu` / lần chấm | Kết luận chặn nhận nhầm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`1 tuần` (7d, mặc định)** | `1,971` / `1,995` | 2 | **1 Accept** / 1 Reject | `9.1407` | **`+0.0309` (tệ hơn)** | `10.36s` | `0.00s` | `0.2656s` (`0.133s`/lần) | `0.000s` | **Nhận nhầm** tại `2016-02-06T16:00Z` |
| **`2 tuần` (14d)** | `2,438`\* / `3,978` | 2 | 1 Accept / 1 Reject | **`9.0908`** | **`-0.0189` (tốt hơn)** | `10.72s` | `+0.36s` (`+0.18s`/lần) | `0.3750s` (`0.188s`/lần) | **`+0.055s`** | Chấp nhận candidate tốt hơn (`v2` với early-stopping 14d) |
| **`4 tuần` (28d)** | `2,438`\* / `7,961` | 2 | **0 Accept / 2 Reject** | **`9.1098`** | **`0.0000`** | `10.64s` | `+0.28s` (`+0.14s`/lần) | `0.4844s` (`0.242s`/lần) | **`+0.109s`** | **Chặn tuyệt đối** lần nhận nhầm (`gate2_champion`) |

*\*Tại lần #1 (`2016-01-02T16:00Z`, mới qua 40 giờ từ đầu quý), `select_windows` tự động loại các mẫu trùng tập train của `v1` (kết thúc ở `first_time - 7d`) để chống rò rỉ dữ liệu, nên tập chấm không chồng lấn còn `2,438` mẫu; đến lần #2 (`2016-02-06T16:00Z`, sau 36 ngày), cổng `2w` và `4w` có đủ trọn vẹn `3,978` và `7,961` mẫu.*

**Chi tiết 2 lần retrain ở Q1 72h:**
- **Lần #1 (`2016-01-02T16:00Z`):** Bị **REJECT** ở cả 3 mức cổng (`1w` & `2w`: `gate1_baseline`; `4w`: `gate2_champion`).
- **Lần #2 (`2016-02-06T16:00Z`):**
  - Cổng **`1 tuần`** chấp nhận (`candidate_mae = 8.2354` vs `champion_mae = 8.5042`) nhưng làm MAE toàn quý xấu đi `9.1098 → 9.1407` (`+0.0309`).
  - Cổng **`2 tuần`** chấm trên `3,978` mẫu (`candidate_mae = 7.3031` vs `champion_mae = 7.5654`) và chấp nhận `v2` (lưu ý: ở bước retrain, `validation_window_days = 14` cũng là tập early-stopping của candidate `v2`), đưa MAE toàn quý về `9.0908` (`-0.0189`).
  - Cổng **`4 tuần`** mở rộng tập chấm lên `7,961` mẫu (`candidate_mae = 7.8790` vs `champion_mae = 7.9012`, chưa vượt chuẩn RMSE/cổng 2) → **REJECT (`gate2_champion`)**, chặn dứt điểm lần nhận nhầm và giữ nguyên MAE = `9.1098` (`Δ MAE = 0.0000`).

---

### Ô 2 — `Q4 2016` · Trễ nhãn `24h` · Chính sách `Error-threshold`
- **Mốc đối chiếu (`No update`, `v1` 1 tuần trên `main`, `target_time < 2016-12-29T00:00Z`):** `n = 25,158`, `MAE = 10.9448 µg/m³` *(khớp `10.945` của `sprint3-final`)*, `Persistence MAE = 11.7761 µg/m³` (`initial_fingerprint = 4e7d0fd768ec...`).
- **Tham số policy (tạm trên `main` trước khi `#88` merge):** `ErrorThresholdPolicy(reference_error=9.3483, window=100, degradation=0.20, min_training_samples=720)` + `CooldownGuard(24h)`.

| Cổng validation | Số mẫu chấm / lần | Retrain | Accept / Reject | MAE toàn quý (µg/m³) | Δ MAE vs `No update` | Tổng Retrain CPU (s) | Δ Retrain CPU vs `1w` | CPU bước chấm cổng (`eval_cpu`) | Δ `eval_cpu` / lần chấm | Kết luận |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`1 tuần` (7d, mặc định)** | `1,831–2,014` (~1,976) | 12 | 0 Accept / 12 Reject | `10.9448` | **`0.0000`** | `68.34s` | `0.00s` | `1.8125s` (`0.151s`/lần) | `0.000s` | Chặn `12/12` (không nhận nhầm) |
| **`2 tuần` (14d)** | `3,812–4,017` (~3,962) | 12 | 0 Accept / 12 Reject | `10.9448` | **`0.0000`** | `70.34s` | `+2.00s` (`+0.17s`/lần) | `3.0938s` (`0.258s`/lần) | **`+0.107s`** | Chặn `12/12`, MAE bất biến tuyệt đối |
| **`4 tuần` (28d)** | `5,997–8,019`\* (~7,960 sau T10) | 12 | 0 Accept / 12 Reject | `10.9448` | **`0.0000`** | `76.45s` | `+8.11s` (`+0.68s`/lần) | `5.1406s` (`0.428s`/lần) | **`+0.277s`** | Chặn `12/12`, MAE bất biến tuyệt đối |

*\*2 lần đầu ở giữa tháng 10 (`15–16/10`) tự động lọc các mẫu chồng lấn tập train của `v1` (`5,997` và `6,273` mẫu); từ lần #3 (`05/11`) trở đi có đủ trọn 28 ngày (`7,764–8,019` mẫu).*

> **Ghi chú đối chiếu với PR #88 (`sprint3-final`):** Trong bảng `sprint3-final`, ô `Q4 24h Error-threshold` có `11` lần retrain (`1 Accept` nhận nhầm, `MAE = 10.9857`) do `#88` dùng bộ khóa `CALIBRATION_FROZEN.json` (`reference_error = 9.566745215900015`, `SHA-256: 165c9f71...`, khóa tháng 11/2015) cùng cờ `strict_initial_targets=True` chưa merge vào `main`. Sau khi `#88` merge vào `main`, nhánh `#101` sẽ rebase và chạy lại ô Q4 theo đúng file hiệu chuẩn thống nhất để kiểm chứng trực tiếp ca nhận nhầm này.

---

## 2. Tổng kết đánh đổi & Kết luận chính / phụ

| Cấu hình cổng | Chi phí CPU bước chấm cổng tăng thêm / lần | Tổng Retrain CPU tăng thêm / lần (gồm chọn cửa sổ + fit + chấm) | Đánh giá |
| :--- | :---: | :---: | :--- |
| **`1 tuần` (mặc định)** | `0.00s` | `0.00s` | Nhanh nhất, nhưng dễ bị nhiễu theo tuần đơn lẻ (lọt lần nhận nhầm `Q1 72h` làm tệ `+0.0309` MAE). |
| **`2 tuần`** | **`+0.06 – 0.11s`** / lần chấm | `+0.17 – 0.18s` / lần retrain | Tăng gấp đôi mẫu chấm (~4,000 mẫu), chi phí gần như không đáng kể; ở `Q1 72h` đạt `9.0908` (`-0.0189`), **chỉ ghi nhận như quan sát phụ** vì lẫn yếu tố early-stopping 14 ngày của `v2`. |
| **`4 tuần`** | **`+0.11 – 0.28s`** / lần chấm | `+0.14 – 0.68s` / lần retrain | Tăng gấp 4 mẫu chấm (~8,000 mẫu); **chặn tuyệt đối 2/2 lần retrain** ở `Q1 72h` (`Δ MAE = 0.0000`, khớp hoàn toàn `No update`) và **12/12** ở `Q4 24h` với chi phí chấm cổng chỉ thêm `~0.28s`/lần. |

- **Kết luận chính:** Khi bật cổng chấm **`4 tuần`**, hệ thống **chặn tuyệt đối ca nhận nhầm** ở `Q1 72h` (`0 Accept / 2 Reject`, giữ nguyên `MAE = 9.1098`, `Δ MAE = 0.0000`) và giữ `0/12` ở `Q4 24h`, với chi phí CPU tăng thêm ở bước chấm cổng rất nhỏ (**`+0.11 – 0.28s` / lần chấm**). Mã nguồn vẫn giữ mặc định **`1 tuần`** để đảm bảo tương thích ngược, cổng `2 / 4` tuần là tùy chọn opt-in.
- **Quan sát phụ (không rút làm kết luận chính):** Kết quả ở cấu hình **`2 tuần`** (`Q1 72h`: `MAE = 9.0908`, `-0.0189` so với `No update`) **chỉ là kết quả phụ**, không dùng để khẳng định *"cổng 2 tuần tốt hơn"*. Lý do: dù model khởi tạo `v1` đầu quý đã được khóa cố định ở `1 tuần`, nhưng tại bước huấn luyện lại, candidate `v2` của cấu hình `2 tuần` cũng dùng cửa sổ `14 ngày` để dừng sớm (*early-stopping*) — nên mức giảm MAE này vẫn lẫn 2 yếu tố (cửa sổ early-stopping của `v2` và cửa sổ chấm cổng).

---

## 3. Liên kết sang bảng Watchdog Q4 & `+5 µg/m³`
- Xem bảng so sánh trực tiếp Watchdog **Q1 vs Q4 2016 (`0h / 24h / 72h`)** và kiểm tra độ nhạy **`+5 µg/m³`** tại [`docs/report_watchdog_evidence.md`](./report_watchdog_evidence.md) *(mục 3 & 4 được cập nhật trong nhánh `fix/watchdog-q4-relative-bias`, PR `#100`)*.
