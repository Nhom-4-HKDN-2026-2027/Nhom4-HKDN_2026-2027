# PM2.5: cửa sổ train 90 và 365 ngày

Người thực hiện: Trương Hoàng Thiện.
Cập nhật: 14/12/2026.

## Thiết lập

- Feature Beijing từ pipeline dbt của Hương trên MinIO local.
- Validation: 7 ngày đầu các tháng 2, 4, 6, 8, 10, 12 năm 2016.
- Train trên 90 hoặc 365 ngày trước đầu validation.
- Chia theo target_time; bao gồm đầu và loại trừ cuối mỗi khoảng.
- Nhãn là PM2.5 đúng một giờ tiếp theo của cùng trạm.
- Persistence dùng PM2.5 hiện tại dự đoán giờ tiếp theo.
- LightGBM: 300 cây, learning_rate=0.05, num_leaves=31, seed=42, n_jobs=2.
- Chi tiết: comparison.csv và config.json.
- Nguồn bản sao lưu và SHA256: provenance.json.

## Kết quả lịch sử

Đây là báo cáo demo local ngày 09/12/2026, không phải lượt train mới.
Run ID và model URI trong CSV thuộc MLflow local cũ.

| Cửa sổ | Thắng cả MAE và RMSE | CPU fit trung bình | CPU fit min–max |
|---|---:|---:|---:|
| 90 ngày | 3/6 | 1.660 giây | 1.567–1.774 giây |
| 365 ngày | 5/6 | 3.704 giây | 3.514–4.309 giây |

CPU fit trung bình 365/90 ngày: 2.23 lần.
CPU đo bằng time.process_time() quanh bước fit, không phải toàn bộ workflow.
365 ngày thắng ở nhiều kỳ hơn nhưng tháng 2 kém hơn; không kết luận cửa sổ dài luôn tốt.
Thắng Persistence chưa đồng nghĩa đủ điều kiện thay champion.

## Quyết định và thay đổi

Thiện xác nhận mentor đã chốt mặc định PM2.5 là 365 ngày.
- models/train.py: default của split, train_model, CLI và metadata là 365.
- Tên run MLflow phản ánh cửa sổ thực tế.
- Truyền rõ 90 ngày vẫn được hỗ trợ.
- Không sửa file MLOps, cấu hình ELEC2 hoặc số liệu lịch sử.
- Trainer không tự đăng ký Registry version hoặc thay champion.

## Kiểm chứng ngày 14/12/2026

- CSV đủ 12 lượt; cấu hình, SHA256, số liệu và cờ thắng baseline nhất quán.
- Ruff đạt; 32 test đạt trong test_pm25_training_split.py,
  test_pm25_training_window.py và test_retraining_orchestrator.py.
- Test kiểm tra biên thời gian, override, cùng validation, train_model và CLI.
- MLflow SQLite riêng: cả 365 và 90 ngày log đúng tên run, params, metrics, artifacts.
- Model tải lại cho dự đoán khớp; không tạo Registered Model hoặc gán champion.
- Run kiểm thử 365: 52204c523ec84e98b35c28509b48480f.
- Run kiểm thử 90: b921845094564351b5339e32e9c3468a.
- Các run kiểm thử dùng dữ liệu giả lập và 5 cây, không đánh giá chất lượng dự báo.
- Toàn bộ test suite: 464 passed, 2 warnings trong 118.40 giây; PYTEST_EXIT=0.
- Ruff toàn repo đạt; format check: 97 files already formatted.
- Hai warning liên quan type hints của MLflow và deprecation httpx trong Starlette.

Giới hạn: CSV lịch sử không chứa từng dòng dự đoán để đối chiếu lại khóa validation.
Test dữ liệu giả lập xác nhận code hiện tại giữ cùng validation cho hai cửa sổ.

## Bàn giao

- Nhi đã cập nhật default retraining thành 365 ngày trong PR #75.
- Nghĩa kiểm tra training_window_days truyền vào trainer trong policy Beijing.
- Nơi truyền rõ 90 vẫn chạy 90 dù trainer đổi default.
- Contract trên main đã ghi cửa sổ 365 ngày. Vẫn cần kiểm tra các cấu hình truyền rõ cửa sổ trong từng thí nghiệm.

## Việc còn lại

- [x] Chạy Ruff, format check và toàn bộ pytest trên máy local.
- [ ] Xác nhận GitHub CI sau khi mở PR.
- [ ] Xác nhận Nhi và Nghĩa đã nhận cấu hình 365 ngày.
- [x] Contract trên main đã cập nhật cửa sổ 365 ngày qua PR #75.
- [ ] Gọi /predict với feature Việt Nam thật từ bảng include_vietnam của Hương — đang chờ xác nhận nguồn.
  MinIO local chưa có prefix pm25_hourly_features/; bảng huong_integration có các partition của 12 trạm Beijing, còn sprint2_input.parquet đã đọc cũng chỉ có 12 trạm Beijing.
  Chưa có bằng chứng hoàn thành dự đoán với trạm Việt Nam thật.
- [ ] Lưu input và phản hồi API; hoàn thiện PR và ticket.

Đổi tên trạm của một dòng Beijing không thay thế kiểm thử Việt Nam thật.
HTTP 200 không chứng minh độ chính xác tại Việt Nam khi chưa đánh giá với nhãn thật.

## Cập nhật sau khi đồng bộ main ngày 17/12/2026

- Nền main: fe88e94, đã tích hợp PR #75, #76, #72 và #77.
- Khôi phục đủ sáu file của task training-window, không có xung đột.
- Pytest sau tích hợp: 471 passed, 2 warnings trong 113.94 giây;
  PYTEST_EXIT=0.
- Hai warning liên quan type hints của MLflow và deprecation httpx
  trong Starlette.
- Kết quả 464 test ngày 14/12 ở trên là bằng chứng của phiên bản trước.
- Ruff sau tích hợp đạt; format check xác nhận 107 file đúng định dạng.
- Main đã có công cụ trao đổi dữ liệu Cloudflare R2; MinIO local vẫn riêng.
- Feature Chiang Mai là dữ liệu Thái Lan, chưa thay thế bằng chứng
  /predict với trạm Việt Nam thật.
- Mục kiểm thử Việt Nam thật vẫn chưa hoàn thành.
