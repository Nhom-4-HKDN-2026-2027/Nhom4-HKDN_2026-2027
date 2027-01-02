# Báo cáo vận hành 48 giờ thu thập dữ liệu Việt Nam · 01/01/2027

**Job thu thập trên `main` (PR `#93`) đã chạy ổn định `13/13` lượt thành công, `0` lỗi API và vượt mốc 48 giờ chạy thuần tự động không can thiệp.**
Hệ thống đạt `64,6` giờ chạy tự động liên tiếp (`10` lượt `schedule` sau lượt lấy bù `29/12 11:09Z`; tổng `75,6` giờ kể từ lượt đầu `29/12 00:09Z`) và chuyển mượt qua giao thừa sang phân vùng `raw/vietnam_live/2027-01/runs/`.

## Kết quả 48 giờ gần nhất trên R2 (`--report --hours 48`)

Từ `2026-12-30T03:00:00Z` đến trước `2027-01-01T03:00:00Z`, tương ứng
`10:00` ngày `30/12` đến trước `10:00` ngày `01/01` theo giờ Việt Nam (100% từ `7` lượt `schedule` tự động).

- Phủ `37/48` giờ với `259` dòng duy nhất trong khung (toàn R2 đã gộp `672` dòng thô từ `13` lượt → `532` dòng duy nhất, phủ `76/88` giờ).
- Mật độ: trung bình `5,40` dòng/giờ (`min = 0`, `max = 7`). Cả 5 trường thời tiết đầy đủ (`0` NaN trên `259/259` dòng trong khung 48h và `532/532` dòng toàn R2).
- PM2.5 hợp lệ trong khung 48h: `155/259` dòng đã ghi (`104` dòng NaN; cộng thêm `77` ô từ `11` giờ khuyết). Toàn R2 có `350/532` dòng hợp lệ.
- Tổng số lời gọi API lỗi: `total_failed_calls = 0`.

| Trạm | Giờ có PM2.5 (48h) | Giờ thiếu (48h) | Tỷ lệ thiếu | Ghi chú |
| --- | ---: | ---: | ---: | --- |
| `3276359`, `4946812`, `6123215`, `6552005` | 35/48 | 13 | 27,08% | `11` giờ khuyết do cron giãn cách `> 6h` và `2` giờ nguồn OpenAQ về trễ (`2026-12-30T10:00Z`, `2026-12-31T00:00Z`) |
| `4946813` | 15/48 | 33 | 68,75% | Nguồn OpenAQ ngừng cập nhật sau `2026-12-31T03:00:00Z` |
| `2161292`, `2161306` | 0/48 | 48 | 100,00% | Nguồn OpenAQ ngừng cập nhật từ `2026-12-20T00:00:00Z` |

## Đối chiếu khung 72 giờ tham khảo (`--report --hours 72`)

Từ `2026-12-29T03:00:00Z` đến trước `2027-01-01T03:00:00Z`:

- Phủ `60/72` giờ qua `12` lượt, `420` dòng duy nhất, trung bình `5,83` dòng/giờ (`min = 0`, `max = 7`), `0` lỗi API.
- Bốn trạm ổn định (`3276359`, `4946812`, `6123215`, `6552005`): `58/72` giờ có PM2.5 (thiếu `19,44%`).
- Trạm `4946813`: `38/72` giờ có PM2.5 (thiếu `47,22%`).
- Hai trạm `2161292`, `2161306`: `0/72` giờ có PM2.5 (thiếu `100,00%`).

## Lịch chạy, nguyên nhân giờ khuyết và hướng xử lý

Trong khung 48h có `11` giờ khuyết (`2026-12-30T03:00Z..04:00Z`, `2026-12-30T11:00Z..16:00Z`, `2026-12-31T07:00Z..09:00Z`).
Nguyên nhân là lịch `schedule` của GitHub Actions giãn cách `7–12` giờ (riêng tối `30/12`, lượt `#52823124273` chờ hàng đợi ~4 giờ 30 phút: `19:25Z → 23:55Z`) trong khi `main` vẫn đang dùng `LOOKBACK_HOURS = 6`.

Đã mở [PR #105](https://github.com/Nhom-4-HKDN-2026-2027/Nhom4-HKDN_2026-2027/pull/105) (`CI 2/2 passed`, đang chờ review) để nâng `lookback_hours` mặc định trên `main` từ `6h` lên `24h`, kết hợp `deduplicate_observations()` nhằm tự lấp giờ khuyết và cập nhật số đo về trễ mà không gây trùng dữ liệu.

## Carry-over Bước 1

- Đã đẩy đủ `12` file `replay_manifest.json` (`4` quý × `3` mức delay, kèm cutoff `72h` từng quý) và `SHA256SUMS` lên R2 (`nhom4-data`) tại `raw/beijing_replay/2016_v1/`.
- Xác nhận người export `12` bộ dữ liệu Nghĩa dùng là Nguyễn Quốc Tường (`@ngynqt`), đã đối chiếu khớp `12/12` SHA-256.

## Nguồn đối chiếu

- [PR #93 (đã merge vào `main`)](https://github.com/Nhom-4-HKDN-2026-2027/Nhom4-HKDN_2026-2027/pull/93)
- [PR #105 (nâng lookback lên 24h)](https://github.com/Nhom-4-HKDN-2026-2027/Nhom4-HKDN_2026-2027/pull/105)
- [Lượt tự động đầu tiên (#52414423321)](https://github.com/Nhom-4-HKDN-2026-2027/Nhom4-HKDN_2026-2027/actions/runs/52414423321)
- [Lượt lấy bù 24h (#52507706978)](https://github.com/Nhom-4-HKDN-2026-2027/Nhom4-HKDN_2026-2027/actions/runs/52507706978)
- [Lượt trễ hàng đợi tối 30/12 (#52823124273)](https://github.com/Nhom-4-HKDN-2026-2027/Nhom4-HKDN_2026-2027/actions/runs/52823124273)
- [Lượt mới nhất qua năm 2027 (#53084056747)](https://github.com/Nhom-4-HKDN-2026-2027/Nhom4-HKDN_2026-2027/actions/runs/53084056747)
- Prefix dữ liệu trên Cloudflare R2: `raw/vietnam_live/` (`2026-12/` và `2027-01/`).
