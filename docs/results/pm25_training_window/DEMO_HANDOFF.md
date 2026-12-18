# Ghi chú bàn giao demo — Trương Hoàng Thiện

Buổi demo: 20:00 Chủ nhật 20/12/2026.
PR: #80 — training window 365 ngày.

## Nội dung trình bày khoảng một phút

Phần của Thiện đã đổi mặc định trainer PM2.5 sang 365 ngày theo quyết định
review, đồng thời vẫn hỗ trợ truyền rõ 90 ngày. Bảng so sánh gồm sáu kỳ
năm 2016, mỗi kỳ đánh giá bảy ngày trên cùng mẫu validation.

Cửa sổ 365 ngày thắng Persistence ở cả MAE và RMSE tại năm kỳ,
còn 90 ngày thắng ba kỳ. Đổi lại, CPU fit trung bình tăng khoảng
2,23 lần: 3,704 so với 1,660 giây. Riêng tháng 2, 365 ngày kém hơn;
chưa đủ bằng chứng xác định nguyên nhân, nên không kết luận train dài
hơn luôn tốt hơn.

Phần tích hợp đã chạy bảng include_vietnam=true bằng dbt của Hương:
33 mục thành công, không lỗi, gồm 25 data tests. Dòng trạm TP.HCM
3276359 gọi API local thành công, dự đoán một giờ sau là 116,875 µg/m³.
Request từ bảng kết hợp đã được đối chiếu trực tiếp lại với model MLflow trong cùng container; hai kết quả khớp nhau.

## Bằng chứng để mở khi trình bày

- comparison.csv: 12 lượt, MAE/RMSE, Persistence và CPU.
- README.md: cấu hình, kết quả và giới hạn.
- vietnam_include_verification.json: request/response từ bảng kết hợp và đối chiếu trực tiếp model.
- Kiểm tra code đã báo cáo: 471 test pass, Ruff/format đạt.

## Lưu ý khi trả lời câu hỏi

- Báo cáo một luồng include_vietnam=true: 33 PASS, gồm 25 data tests.
- CPU chỉ đo fit, không phải toàn bộ workflow.
- API thành công xác nhận tích hợp, chưa chứng minh độ chính xác ở Việt Nam.
- Run/model thuộc MLflow local, chưa được bàn giao lên MLflow chung.
- Serving demo là container cũ, có cảnh báo pandas/cloudpickle.
- Chỉ đóng ticket theo quy trình sau khi PR được review và merge.
