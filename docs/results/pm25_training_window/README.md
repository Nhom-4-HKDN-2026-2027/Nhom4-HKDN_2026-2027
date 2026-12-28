# PM2.5: so sánh cửa sổ train và kiểm thử dự đoán

Người thực hiện: Trương Hoàng Thiện

Cập nhật: 28/12/2026

## Kết quả chính

Phần việc của mình là so sánh train bằng 90 và 365 ngày dữ liệu, cập nhật mặc định trong `models/train.py` và kiểm tra dự đoán với một dòng Việt Nam từ pipeline của nhóm Data.

Sau sáu kỳ đánh giá năm 2016, model 365 ngày thắng Persistence ở cả MAE và RMSE tại 5/6 kỳ; model 90 ngày thắng tại 3/6 kỳ. CPU dành cho bước fit của cửa sổ 365 ngày cao hơn trung bình khoảng 2,23 lần. Nhóm đã chọn **365 ngày làm mặc định**, thay đổi đã merge trong PR #80. Khi cần, vẫn có thể truyền cấu hình 90 ngày.

Kỳ tháng 2 là ngoại lệ: model 365 ngày kém cả 90 ngày và Persistence. Mình đã kiểm tra lại dự đoán, phân tích nhóm mẫu gây sai số và thử thêm `is_holiday` trên cả sáu kỳ. Sau review, mentor chốt **giữ 365 ngày và bộ 13 feature hiện tại**. Chi tiết các lần kiểm tra nằm bên dưới.

## So sánh 90 và 365 ngày

Dữ liệu Beijing lấy từ bảng feature của Hương trên MinIO local, gồm 420.768 dòng của 12 trạm. Hai cửa sổ dùng cùng tham số model và cùng mẫu validation ở mỗi kỳ; chỉ khác khoảng thời gian lấy dữ liệu train.

| Thành phần | Thiết lập |
|---|---|
| Các mốc đánh giá | Ngày 01/02, 01/04, 01/06, 01/08, 01/10 và 01/12 năm 2016 |
| Validation | 7 ngày kể từ mỗi mốc, theo UTC |
| Train | 90 hoặc 365 ngày ngay trước mốc validation |
| Cách chia | Theo `target_time`, lấy đầu khoảng và không lấy cuối khoảng |
| Nhãn | PM2.5 của cùng trạm tại đúng một giờ sau đầu vào |
| Persistence | Dùng PM2.5 hiện tại làm dự đoán cho giờ tiếp theo |
| LightGBM | 300 cây, `learning_rate=0.05`, `num_leaves=31`, `random_state=42`, `n_jobs=2` |

Dòng thiếu PM2.5 hiện tại hoặc thiếu nhãn được bỏ khỏi train và validation, không điền nhãn giả. MAE và RMSE càng thấp càng tốt. Trong báo cáo này, “thắng Persistence” nghĩa là cả hai chỉ số đều thấp hơn Persistence trên cùng tập mẫu.

Kết quả gốc được chạy local ngày 09/12/2026:

| Cửa sổ train | Số kỳ thắng Persistence | CPU fit trung bình | CPU fit nhỏ nhất–lớn nhất |
|---|---:|---:|---:|
| 90 ngày | 3/6 | 1,660 giây | 1,567–1,774 giây |
| 365 ngày | 5/6 | 3,704 giây | 3,514–4,309 giây |

Bảng đủ 12 lượt nằm trong [comparison.csv](comparison.csv), còn thiết lập nằm trong [config.json](config.json). CPU được đo bằng `time.process_time()` quanh bước fit, không tính thời gian đọc dữ liệu, đánh giá hoặc lưu model. Vì vậy, con số này không phải tổng thời gian chạy pipeline.

## Kiểm tra lại kỳ tháng 2

### Hai model có được so trên cùng dữ liệu không?

Mình tải lại artifact của hai run tháng 2 từ MLflow local và tính lại metrics từ từng dòng dự đoán. Hai run có cùng 1.976 khóa `(station_id, target_time)`, cùng nhãn và Persistence; hai bảng input cũng giống nhau theo thứ tự lưu. Metrics tính lại khớp số đã log. Khi chia lại dữ liệu nguồn, số mẫu train và nhãn validation cũng khớp kết quả cũ.

### Sai số tăng ở sáng 08/02 giờ Beijing

Kỳ validation bắt đầu từ `2016-02-01T00:00:00Z` và kết thúc trước `2016-02-08T00:00:00Z`. Beijing dùng UTC+8, nên kỳ này vẫn bao gồm các giờ đầu ngày 08/02 theo giờ địa phương.

Có 90 mẫu có `target_time` từ `2016-02-08 00:00` đến trước `08:00` theo giờ Beijing (UTC: `2016-02-07T16:00:00Z` đến trước `2016-02-08T00:00:00Z`), chiếm 4,55% validation. Model 365 ngày dự đoán thấp hơn thực tế rõ rệt trong nhóm này. Khi tách nhóm đó để đối chiếu, trên 1.886 mẫu còn lại, model 365 ngày tốt hơn cả 90 ngày và Persistence ở cả hai chỉ số.

**MAE trước và sau khi tách nhóm mẫu** — đơn vị µg/m³:

| Phạm vi đánh giá | Số mẫu | MAE 90 ngày | MAE 365 ngày | MAE Persistence |
|---|---:|---:|---:|---:|
| Toàn kỳ, giữ đủ mẫu | 1.976 | 12,1162 | 13,2293 | 12,6442 |
| Riêng sáng 08/02 giờ Beijing | 90 | 130,4989 | 159,3694 | 141,0111 |
| Sau khi bỏ 90 mẫu sáng 08/02 để đối chiếu | 1.886 | 6,4669 | **6,2555** | 6,5186 |

**RMSE trên cùng các nhóm mẫu** — đơn vị µg/m³:

| Phạm vi đánh giá | Số mẫu | RMSE 90 ngày | RMSE 365 ngày | RMSE Persistence |
|---|---:|---:|---:|---:|
| Toàn kỳ, giữ đủ mẫu | 1.976 | 44,0258 | 48,7993 | 46,0137 |
| Riêng sáng 08/02 giờ Beijing | 90 | 198,8689 | 222,3356 | 208,0949 |
| Sau khi bỏ 90 mẫu sáng 08/02 để đối chiếu | 1.886 | 11,9790 | **11,6644** | 12,3227 |

Nhóm 90 mẫu đóng góp +0,8362 µg/m³ vào chênh lệch MAE toàn kỳ giữa model 365 ngày và Persistence. Phần còn lại bù được 0,2511 µg/m³, nên cuối cùng model 365 ngày vẫn kém 0,5851 µg/m³. Sai số có dấu trung bình của model 365 ngày trong nhóm 90 mẫu là −129,34 µg/m³, nghĩa là model dự đoán thấp hơn thực tế trung bình 129,34 µg/m³.

**Kết quả chính vẫn giữ đủ 1.976 mẫu.** Bảng sau khi tách 90 mẫu chỉ để giải thích sai số, không dùng thay cho kết quả đánh giá toàn kỳ.

### Dữ liệu train thêm vào có gì khác?

| Tập dữ liệu | Số mẫu | Nhãn ≥500 µg/m³ | Tỷ lệ | Nhãn lớn nhất |
|---|---:|---:|---:|---:|
| Train 90 ngày | 25.378 | 392 | 1,545% | 741 |
| Train 365 ngày | 102.258 | 402 | 0,393% | 762 |
| Validation tháng 2 | 1.976 | 51 | 2,581% | 999 |

Tăng cửa sổ từ 90 lên 365 ngày thêm 76.880 mẫu, nhưng chỉ thêm 10 nhãn PM2.5 từ 500 µg/m³ trở lên. Nói cách khác, phần dữ liệu thêm vào chủ yếu có mức PM2.5 thấp hơn ngưỡng này; số mẫu cực cao tăng rất ít. Trong khi đó, validation có giá trị tới 999 µg/m³, vượt mức lớn nhất của cả hai tập train.

Đây là một hướng giải thích cho việc model 365 ngày dự đoán thấp trong đợt cực đoan. Tuy nhiên, phân tích hiện tại chưa tách riêng tác động của mùa vụ và các yếu tố khác để khẳng định nguyên nhân.

### Kết luận sau review

Mentor nhận định phần kết quả thua tập trung ở sáng mùng 1 Tết (08/02), một sự kiện hiếm có thể liên quan đến pháo hoa, thay vì kết luận cửa sổ 365 ngày nhìn chung kém hơn. Bảng đối chiếu hỗ trợ nhận định về nơi tập trung sai số: trên phần còn lại, MAE của model 365 ngày là **6,2555**, thấp hơn 90 ngày (**6,4669**) và Persistence (**6,5186**).

Khả năng liên quan đến pháo hoa do mentor nêu chưa được xác minh bằng dữ liệu nguồn trong phân tích này. Các đợt cực đoan hiếm dịp Tết vẫn là một hạn chế cần lưu ý khi đánh giá model.

## Thử thêm `is_holiday`

### Đã train thử như thế nào?

Pipeline Data và snapshot feature trên MinIO đã có `is_holiday`, nhưng bộ 13 feature của model chưa dùng cột này. Lịch Trung Quốc trong repo đánh dấu 07–08/02/2016 là Tết Nguyên Đán. Cờ được gắn theo ngày địa phương của `event_time`, không phải ngày của nhãn ở giờ tiếp theo.

Mình chạy script thí nghiệm riêng để **huấn luyện lại** hai phiên bản: bộ feature gốc và bộ feature gốc cộng thêm `is_holiday` dạng 0/1. Thí nghiệm gồm 24 lượt fit: 6 kỳ × 2 cửa sổ × 2 bộ feature. Mỗi cặp giữ cùng tham số, seed và mẫu validation. Cả 12 lượt dùng bộ feature gốc đều tái hiện metrics lịch sử.

Các model thử nghiệm không được log lên MLflow, không thay model API và không làm thay đổi `models/train.py` chính thức. Kết quả được lưu local.

Trong nhóm đầu vào ngày lễ, số mẫu PM2.5 cao phân bố như sau:

| Tập dữ liệu, chỉ lấy đầu vào ngày lễ | Số mẫu | Nhãn ≥500 µg/m³ | Tỷ lệ |
|---|---:|---:|---:|
| Train 90 ngày | 857 | 27 | 3,151% |
| Train 365 ngày | 7.853 | 35 | 0,446% |
| Validation tháng 2 | 361 | 51 | 14,127% |

Toàn bộ 51 nhãn validation từ 500 µg/m³ trở lên nằm trong nhóm đầu vào ngày lễ. Dù train 365 ngày có nhiều mẫu ngày lễ hơn, tỷ lệ nhãn cực cao trong nhóm này vẫn thấp hơn nhiều so với validation. Ngoài ra, `is_holiday` chỉ cho biết có phải ngày lễ hay không, không phân biệt riêng Tết với các dịp khác.

### Kết quả sáu kỳ

Với cửa sổ 365 ngày:

| Tháng | MAE gốc | MAE thêm ngày lễ | RMSE gốc | RMSE thêm ngày lễ |
|---|---:|---:|---:|---:|
| 2 | 13,2293 | 12,9047 | 48,7993 | 46,4870 |
| 4 | 9,3723 | 9,4782 | 17,5287 | 17,6827 |
| 6 | 7,7571 | 7,8220 | 10,9144 | 10,9851 |
| 8 | 7,9920 | 8,0033 | 12,0328 | 12,0333 |
| 10 | 9,0859 | 9,2480 | 15,2382 | 15,4003 |
| 12 | 16,6365 | 16,8487 | 25,7997 | 26,3610 |

Thêm ngày lễ giúp giảm cả MAE và RMSE ở tháng 2, nhưng vẫn chưa thắng Persistence của kỳ đó. Năm kỳ còn lại đều tăng cả hai chỉ số, dù có kỳ tăng rất ít. Với cửa sổ 90 ngày, chỉ một kỳ cải thiện đồng thời cả hai chỉ số.

Khi gộp toàn bộ mẫu validation của sáu kỳ:

| Cửa sổ | Bộ feature | MAE | RMSE | CPU fit trung bình |
|---|---|---:|---:|---:|
| 90 ngày | Gốc | 12,1122 | 28,3846 | 1,4852 giây |
| 90 ngày | Thêm ngày lễ | 12,2261 | 28,2779 | 1,5656 giây |
| 365 ngày | Gốc | 10,6998 | 25,3896 | 3,2275 giây |
| 365 ngày | Thêm ngày lễ | 10,7384 | 24,7916 | 3,4596 giây |

MAE tổng hợp được tính theo số mẫu; RMSE được tính từ MSE gia quyền theo số mẫu, không lấy trung bình trực tiếp các RMSE. CPU trong bảng thuộc lần thử ngày lễ này, nên không thay thế số đo CPU của lần chạy ngày 09/12.

Với cửa sổ 365 ngày, thêm ngày lễ làm MAE tổng hợp tăng khoảng 0,36%, còn RMSE giảm khoảng 2,36%. Số kỳ thắng Persistence ở cả hai chỉ số vẫn giữ nguyên: 5/6 với 365 ngày và 3/6 với 90 ngày.

Sau khi xem kết quả, mentor chốt **chưa thêm `is_holiday`, giữ bộ 13 feature và mặc định 365 ngày**. Kết luận này áp dụng cho cấu hình và các kỳ đã thử. Thí nghiệm mới chạy một seed, chưa kiểm định thống kê; sáu kỳ cũng đã được xem trong quá trình chọn ý tưởng, nên không phải tập đánh giá độc lập.

### Xác nhận trên bảng calendar Hương bàn giao — 28/12/2026

Hương đã bàn giao `beijing_pm25_hourly_features_with_calendar.parquet`, gồm 420.768 dòng và 12 trạm Beijing. Mình chạy lại 12 lượt fit: 6 kỳ × 2 phiên bản, đều dùng 365 ngày train. Baseline gọi trainer hiện tại với 13 feature; phiên bản thử thêm đúng `calendar_is_holiday` dạng 0/1. Giữ nguyên tham số LightGBM và cùng mẫu train/validation, không sửa trainer hoặc dbt.

Cờ mới khớp `is_holiday` cũ và seed lịch theo ngày của `event_time` ở Asia/Shanghai trong 2014–2017. Phần năm 2013 nằm ngoài các cửa sổ train/validation đang xét. Không thêm hai cờ lễ cùng lúc. `calendar_is_event` toàn False nên chưa thể đánh giá hiệu quả của sự kiện lịch sử; tên và loại ngày lễ chưa được dùng làm feature.

Nhãn được ghép đúng trạm tại `event_time + 1 giờ`, chia theo `target_time` UTC như trainer. Cả sáu kỳ khớp số mẫu train/validation lịch sử. Tổng cộng 11.788 mẫu validation có cùng khóa, nhãn, Persistence và cờ lễ với thí nghiệm cũ. Dự đoán của cả 12 lượt cũng khớp dự đoán cũ trong `rtol=atol=1e-7`; kiểm tra từng dòng được ghi trong `historical_checks.csv`.

Kết quả trên file mới, đơn vị MAE/RMSE là µg/m³:

| Tháng | Số mẫu | MAE gốc | MAE calendar | MAE Persistence | RMSE gốc | RMSE calendar | RMSE Persistence |
|---|---|---|---|---|---|---|---|
| 2 | 1976 | 13.229308 | 12.904690 | 12.644231 | 48.799281 | 46.487041 | 46.013667 |
| 4 | 1923 | 9.372264 | 9.478224 | 9.910556 | 17.528670 | 17.682741 | 19.394554 |
| 6 | 1937 | 7.757057 | 7.821965 | 8.216314 | 10.914376 | 10.985109 | 11.752415 |
| 8 | 1972 | 7.992028 | 8.003300 | 8.641988 | 12.032762 | 12.033258 | 13.231785 |
| 10 | 1991 | 9.085892 | 9.248044 | 10.133601 | 15.238214 | 15.400338 | 17.607872 |
| 12 | 1989 | 16.636544 | 16.848669 | 17.775767 | 25.799737 | 26.360960 | 27.683298 |

CPU fit trong lượt Thiện chạy ngày 28/12/2026 (`run-20261228-215139`), tính bằng giây:

| Tháng | CPU gốc | CPU calendar |
|---|---:|---:|
| 2 | 3.251255 | 3.514662 |
| 4 | 3.022541 | 3.578771 |
| 6 | 3.051586 | 3.236622 |
| 8 | 2.970641 | 3.232723 |
| 10 | 3.116371 | 3.244155 |
| 12 | 3.465887 | 3.264550 |

Tổng hợp trên 11.788 mẫu:

| Phiên bản | MAE | RMSE | CPU fit trung bình (giây) |
|---|---:|---:|---:|
| 13 feature hiện tại | 10.699845 | 25.389646 | 3.146380 |
| Thêm calendar | 10.738446 | 24.791559 | 3.345247 |
| Persistence | 11.242959 | 25.493790 | 0.000000 |

Persistence không cần fit; số 0 trong bảng chỉ biểu thị không có bước fit, không phải toàn bộ chi phí dự đoán bằng 0. CPU được đo quanh `fit`, mỗi biến thể chạy một lần/kỳ; đây không phải benchmark lặp nhiều lần. Thứ tự fit hai biến thể được đảo luân phiên giữa các kỳ, không thay thứ tự dữ liệu.

**Kết luận:** thêm `calendar_is_holiday` giảm cả hai sai số ở tháng 2 nhưng vẫn thua Persistence. Năm kỳ còn lại đều tăng MAE và RMSE so với model hiện tại. MAE gộp tăng khoảng 0,36%, trong khi RMSE gộp giảm khoảng 2,36%. Không kỳ nào đồng thời thắng Persistence ở cả hai chỉ số và không kém baseline ở cả hai chỉ số. Kết quả gộp cũng không đạt điều kiện vì MAE kém baseline. Vì vậy, giữ model **365 ngày, 13 feature**; không đưa calendar vào model phục vụ.

Đây là kết quả âm tính cho cờ holiday trong cấu hình đã thử, không phải kết luận mọi feature lịch/sự kiện đều không có ích. Các kỳ đã được dùng để xem và lựa chọn cấu hình trước đó; thí nghiệm một seed, không phải test độc lập. Cờ lễ công khai được giả định đã biết tại thời điểm dự báo. Luồng nhãn về chậm 0/24/72h không nằm trong kiểm tra này.

Script [experiment_pm25_calendar.py](../../../scripts/experiment_pm25_calendar.py) dùng trainer của repo. [calendar_comparison.csv](calendar_comparison.csv) là bản sao nguyên vẹn của `runs.csv` trong lượt chạy này: 12 dòng kết quả, gồm số mẫu, MAE/RMSE, Persistence và CPU/wall. MAE gộp tính theo số mẫu; RMSE gộp tính từ MSE gia quyền, không lấy trung bình trực tiếp RMSE từng kỳ.

Thông tin để đối chiếu lần chạy:

- Commit nền: `f33ca87cc390eb7554a6dae1245c7cc0b02120ef`; trainer không sửa.
- Python: `3.11.18`; numpy `2.4.6`; pandas `2.3.3`; lightgbm `4.7.0`; pyarrow `22.0.0`; mlflow `3.18.0`.
- File đầu vào: `beijing_pm25_hourly_features_with_calendar.parquet`, 11,560,998 bytes.
- SHA256 đầu vào: `9e1cd3504dbcc84e67422736c8c30fa19fb18d04d70286f461b08ef88157a8b9`.
- SHA256 script: `7bed2efa7a2f7e14d9000e787f7b48e4c7c8f0634eff0e96220771da82f7fec9`.
- SHA256 CSV tổng hợp: `ac01b1bbcd4b3ddcd4434eaa4589c7ab85c50c7b3c2fda5bfa9dfa7035050c5f`.
- Tham số: `n_estimators=300`, `learning_rate=0.05`, `num_leaves=31`, `random_state=42`, `n_jobs=2`, `verbosity=-1`.

Provenance đầy đủ, bảng kiểm tra và dự đoán từng dòng giữ local. Muốn chạy trên máy khác cần lấy đúng snapshot từ nhóm Data; hiện chưa ghi nhận đường dẫn R2 dùng chung của file này. Script không cần dịch vụ MLflow nhưng môi trường Python vẫn cần thư viện MLflow để import trainer.

Ví dụ chạy lại từ thư mục gốc repo, sau khi kích hoạt môi trường Python:

```bash
python scripts/experiment_pm25_calendar.py \
  --repo "$PWD" \
  --input "/duong/dan/beijing_pm25_hourly_features_with_calendar.parquet" \
  --output "/duong/dan/thu-muc-ket-qua-moi"
```

Thêm `--check-only` để chỉ kiểm tra dữ liệu và sáu mốc chia trước khi fit. Trên máy Thiện, thêm `--old-results data/raw/thien-holiday-6windows-2fbwphw4` để kiểm tra từng dòng với thí nghiệm cũ. Nếu không có các CSV lịch sử, bỏ tham số này: script vẫn kiểm tra baseline và Persistence với `comparison.csv`, nhưng không xác nhận khớp từng dự đoán lịch sử. Thư mục output phải chưa tồn tại. Chỉ dùng kết quả khi `provenance.json` ghi `status=complete`.

## Kiểm thử một dòng Việt Nam qua API

Mình chạy pipeline với `source_mode=beijing_minio` và `include_vietnam=true`, rồi chọn một dòng Việt Nam từ bảng Parquet kết hợp để gọi `/predict`.

dbt build đạt **33 PASS, 0 WARN, 0 ERROR**, trong đó có 25 data tests. Bảng đầu ra gồm:

| Thành phố | Số dòng | Số trạm |
|---|---:|---:|
| Beijing | 420.768 | 12 |
| HCMC | 164 | 1 |
| Hanoi | 651 | 4 |

Nguồn Việt Nam là hai CSV OpenAQ/Open-Meteo trong `data/sample`. Tài liệu repo ghi từ đợt backfill 16/11/2026; phần kiểm thử này chưa đối chiếu độc lập với manifest thu thập gốc.

| Nội dung kiểm tra | Kết quả |
|---|---|
| Trạm | HCMC, `3276359` |
| Thời điểm đầu vào | `2025-11-16T00:00:00Z` |
| PM2.5 hiện tại | 121 µg/m³ |
| Phản hồi API | HTTP 200, `status=success` |
| Thời điểm dự đoán | `2025-11-16T01:00:00Z`, đúng một giờ sau |
| PM2.5 dự đoán | 116,8749805527515 µg/m³ |
| Đối chiếu | Khớp dự đoán khi tải trực tiếp cùng model từ MLflow, `rtol=atol=1e-7` |

Trong request, `station_id` là chuỗi; `hour`, `weekday`, `month` là số nguyên để khớp schema model. Request, response và kết quả đối chiếu nằm trong [vietnam_include_verification.json](vietnam_include_verification.json).

Kết quả xác nhận dòng Việt Nam đã đi qua được luồng feature → API và cho dự đoán nhất quán với cùng model lấy từ MLflow. Đây là kiểm thử tích hợp, chưa phải đánh giá độ chính xác dự báo tại Việt Nam. Demo dùng container serving cũ, còn cảnh báo lệch phiên bản pandas/cloudpickle; lần đối chiếu trực tiếp cũng chạy trong container đó.

## Thay đổi code và kiểm thử

PR #80 đổi mặc định sang 365 ngày ở phần chia dữ liệu, `train_model`, CLI và metadata trong `models/train.py`. Tên run MLflow dùng số ngày thực tế; cấu hình 90 ngày vẫn được hỗ trợ. Trainer không tự đăng ký phiên bản model hoặc thay champion, vì phần đó thuộc luồng kiểm định của MLOps.

Các kiểm tra đã thực hiện:

- Sau khi đồng bộ main ngày 17/12/2026: **471 tests passed, 2 warnings**; Ruff check và format check đạt. Đây là kết quả lịch sử của phiên bản đã kiểm tra, không phải lượt CI mới cho lần sửa README này.
- Test cửa sổ train kiểm tra biên thời gian, mặc định 365 ngày, cấu hình ghi đè 90 ngày và việc giữ cùng validation.
- Kiểm thử MLflow riêng xác nhận tên run, params, metrics, artifacts và khả năng tải lại model cho cả hai cửa sổ. Dữ liệu giả lập trong test chỉ dùng kiểm tra chức năng.
- Phân tích tháng 2 đã tính lại metrics từ artifact. Thí nghiệm ngày lễ đã tái hiện đủ 12 baseline trước khi so sánh feature mới.

## Các file báo cáo và khả năng chạy lại

| File trong repo | Nội dung |
|---|---|
| [comparison.csv](comparison.csv) | Kết quả 12 lượt so sánh 90 và 365 ngày |
| [config.json](config.json) | Cấu hình và nguồn dữ liệu của thí nghiệm gốc |
| [provenance.json](provenance.json) | Nguồn bản sao lưu và SHA256 để kiểm tra file |
| [vietnam_include_verification.json](vietnam_include_verification.json) | Bằng chứng gọi API từ bảng `include_vietnam=true` và đối chiếu model |
| [calendar_comparison.csv](calendar_comparison.csv) | 12 lượt fit trên file calendar mới, gồm sai số và CPU |
| [experiment_pm25_calendar.py](../../../scripts/experiment_pm25_calendar.py) | Script chạy lại đối chứng 13/14 feature trên sáu kỳ |

Các dự đoán chi tiết và dữ liệu đầu vào được giữ local trên máy Thiện. Đợt xác nhận calendar ngày 28/12 bổ sung một script và một CSV tổng hợp; cấu hình, môi trường và SHA256 được ghi ngay trong README để đồng đội có thể chạy lại khi có đúng snapshot dữ liệu. Các phân tích lịch sử khác vẫn có giới hạn bàn giao như đã nêu.

Run ID và model URI trong báo cáo thuộc MLflow local của Thiện. Muốn chạy lại đầy đủ trên máy khác cần bàn giao cùng snapshot dữ liệu, môi trường chạy và quyền truy cập model/artifact tương ứng; chỉ các file trong repo chưa đủ để tái lập toàn bộ thí nghiệm lịch sử. Riêng script calendar mới không cần MLflow, nhưng cần file Parquet đã bàn giao.
