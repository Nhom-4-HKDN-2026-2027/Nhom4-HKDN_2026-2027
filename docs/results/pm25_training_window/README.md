# PM2.5: cửa sổ train 90 và 365 ngày

Người thực hiện: Trương Hoàng Thiện.
Cập nhật: 18/12/2026.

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
- [x] Gọi /predict với dòng Việt Nam từ pipeline dbt của Hương, chế độ vietnam_sample.
- [x] Lưu input, phản hồi API và đối chiếu model MLflow.
- [ ] Hoàn thiện PR và cập nhật ticket.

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
- Tại ngày 17/12, mục Việt Nam chưa hoàn thành; xem kết quả bổ sung ngày 18/12 bên dưới.


## Kiểm thử API với dữ liệu Việt Nam ngày 18/12/2026

- Nguồn: hai CSV bàn giao OpenAQ/Open-Meteo trong data/sample;
  docs/ingest_setup.md ghi nhận từ đợt backfill ngày 16/11/2026.
  Chưa đối chiếu độc lập manifest gốc.
- Chạy pipeline dbt của Hương với source_mode=vietnam_sample,
  múi giờ Asia/Ho_Chi_Minh và lịch lễ vn.
  Đây là chế độ Việt Nam riêng, không phải lượt build include_vietnam=true.
- dbt build: PASS=32, WARN=0, ERROR=0, gồm 25 data tests.
- Xuất local: 815 dòng, 5 trạm, 5 file Parquet, đủ 13 feature;
  666 dòng có đầy đủ feature hữu hạn.
- Dòng kiểm thử: HCMC, station_id=3276359,
  event_time=2025-11-16T00:00:00Z; PM2.5 hiện tại 121 µg/m³.
- API local trả HTTP 200, status=success,
  target_time=2025-11-16T01:00:00Z.
- Dự đoán: 116.8749805527515 µg/m³.
- Model URI: models:/m-d24ce1ee984847eeb27b96523e09df77.
- API và model tải trực tiếp từ MLflow cho kết quả khớp,
  rtol=1e-7, atol=1e-7, trong cùng môi trường container.
- Bằng chứng: [vietnam_predict_verification.json](vietnam_predict_verification.json).
- Request giữ station_id dạng string; hour, weekday, month dạng integer.
- Dùng container demo cũ; chưa xác minh serving build từ main hiện tại.
  Còn cảnh báo lệch phiên bản pandas/cloudpickle so với model.
- Kết quả xác nhận tích hợp; không chứng minh chất lượng dự báo Việt Nam,
  không thay champion và không kiểm chứng tương thích giữa các môi trường.


## Bổ sung kiểm thử include_vietnam=true ngày 18/12/2026

- Chạy pipeline dbt với source_mode=beijing_minio và include_vietnam=true.
- Beijing đọc từ MinIO; Việt Nam đọc từ hai CSV bàn giao trong data/sample.
- Múi giờ và lịch lễ dùng cấu hình theo từng thành phố.
- dbt build: PASS=33, WARN=0, ERROR=0.
- Bảng kết hợp: Beijing 420.768 dòng/12 trạm;
  HCMC 164 dòng/1 trạm; Hanoi 651 dòng/4 trạm.
- Chọn dòng HCMC, station_id=3276359, trực tiếp từ Parquet bảng kết hợp.
- API local trả HTTP 200, status=success, dự đoán 116.8749805527515 µg/m³,
  target_time=2025-11-16T01:00:00Z, đúng +1 giờ.
- Request giống hệt lần kiểm thử vietnam_sample; dự đoán khớp kết quả
  tải trực tiếp model đã lưu trong vietnam_predict_verification.json.
  Đây không phải một lần tải trực tiếp model mới.
- Bằng chứng: [vietnam_include_verification.json](vietnam_include_verification.json).
- Hoàn tất kiểm thử cấu hình include_vietnam=true theo ticket.
  Các giới hạn về chất lượng dự báo và môi trường demo nêu trên vẫn áp dụng.
