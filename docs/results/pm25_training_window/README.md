# PM2.5: cửa sổ train 90 và 365 ngày

Người thực hiện: Trương Hoàng Thiện.
Cập nhật: 19/12/2026.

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
- Tại ngày 17/12, mục Việt Nam chưa hoàn thành; xem kết quả kiểm thử Việt Nam bên dưới.

## Kiểm thử Việt Nam: include_vietnam=true

Luồng báo cáo duy nhất:
Beijing trên MinIO + mẫu Việt Nam → dbt include_vietnam=true
→ chọn dòng Việt Nam → API /predict → đối chiếu trực tiếp model MLflow.

- Cấu hình: source_mode=beijing_minio, include_vietnam=true.
- Múi giờ/lịch lễ chọn theo từng thành phố.
- Nguồn Việt Nam: hai CSV OpenAQ/Open-Meteo trong data/sample;
  tài liệu repo ghi từ đợt backfill 16/11/2026.
  Chưa đối chiếu độc lập manifest gốc.
- dbt build đã chạy: PASS=33, WARN=0, ERROR=0, gồm 25 data tests.
  33 là tổng các mục seed/model/test thành công.
- Bảng kết hợp: Beijing 420.768 dòng/12 trạm;
  HCMC 164 dòng/1 trạm; Hanoi 651 dòng/4 trạm.
- Dòng HCMC 3276359 lấy từ Parquet bảng kết hợp,
  event_time=2025-11-16T00:00:00Z, PM2.5 hiện tại 121 µg/m³.
- API HTTP 200, status=success; target_time=2025-11-16T01:00:00Z,
  đúng +1 giờ; dự đoán 116.8749805527515 µg/m³.
- Đã tải trực tiếp model từ MLflow trong lần đối chiếu mới với
  chính request này; dự đoán khớp API, rtol=1e-7, atol=1e-7.
- Model URI: models:/m-d24ce1ee984847eeb27b96523e09df77.
- Bằng chứng độc lập, thời điểm kiểm tra và request/response:
  [vietnam_include_verification.json](vietnam_include_verification.json).
- station_id gửi dạng string; hour, weekday, month dạng integer.

Giới hạn: demo local trong container serving cũ, còn cảnh báo
pandas/cloudpickle; đối chiếu thực hiện trong cùng môi trường container.
Chưa kiểm chứng serving build từ main hiện tại hoặc độ chính xác
dự báo trên Việt Nam. Không thay champion.

## Kết luận và khả năng chạy lại

### Kết luận về cửa sổ và chi phí

Cửa sổ 365 ngày thắng Persistence ở cả MAE và RMSE tại 5/6 kỳ,
so với 3/6 kỳ của cửa sổ 90 ngày, nhưng CPU fit trung bình tăng
từ 1,660 lên 3,704 giây, khoảng 2,23 lần.
Riêng tháng 2, MAE 365 ngày là 13,2293, kém 90 ngày (12,1162)
và Persistence (12,6442); bảng tổng hợp chưa đủ xác định nguyên nhân,
cần phân tích thêm phân phối train và sai số từng trạm/thời điểm.
Mặc định 365 ngày thực hiện quyết định của mentor dựa trên kết quả nhiều kỳ,
không có nghĩa cửa sổ dài luôn tốt hơn hoặc tự đủ điều kiện thay champion.

### Khả năng chạy lại và truy cập model

Run ID/model URI trong báo cáo thuộc MLflow local của Thiện,
không phải địa chỉ model dùng chung mà người khác có thể tải trực tiếp.
CSV, config và provenance giúp kiểm tra số liệu và thiết lập lịch sử;
chúng chưa đủ để tái tạo toàn bộ thí nghiệm trên máy khác.
Để chạy lại cần cùng snapshot feature và môi trường/phụ thuộc đã ghi,
hoặc cần bàn giao model artifact cùng quyền truy cập kho tương ứng.
PR này chưa bàn giao model lên MLflow chung.

Ghi chú trình bày thay: [DEMO_HANDOFF.md](DEMO_HANDOFF.md).
