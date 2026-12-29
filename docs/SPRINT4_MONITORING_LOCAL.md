# Sprint 4 monitoring · local integration

Sprint 4 uses the Compose command builder from #95. The opt-in entry point
starts PostgreSQL, OTel Collector, Prometheus and Grafana with the base,
history and Sprint 4 files in that order. Existing dashboards remain available
alongside a separate Sprint 4 folder. Only Sprint 4 data is loaded by this importer.
Use Docker Compose 2.24.4+ for !override, Python 3.11 and requirements-dev.txt.
Run from the worktree root in PowerShell.

## Local stack

Set REPLAY_DB_PASSWORD and S4_GRAFANA_PASSWORD in the ignored .env.
Choose any unused local Compose project name. Use the same name for each step.
Pass --project NAME to either Sprint 4 command to override COMPOSE_PROJECT_NAME.
The four services use fixed host ports. Stop a previous Sprint 4 instance before
starting another. A different project name gives you a separate database volume.

~~~powershell
$env:COMPOSE_PROJECT_NAME = 's4-launcher-check'
python -m scripts.start_sprint4 --dry-run
python -m scripts.start_sprint4 up
python -m scripts.start_sprint4 status
python scripts/start_stack.py --status --with-history-dashboards
~~~

The last command checks shared launcher visibility using the same project name.
The original launcher passes explicit -f arguments. Its ordinary up command does
not include Sprint 4 and can recreate services using default ports. Use the
Sprint 4 entry point for this monitoring project. It leaves the API, MLflow,
Redpanda and MinIO outside the launch and uses Compose --wait rather than
the full stack probes. Check the endpoints after Grafana finishes provisioning.

Sign in as admin on http://127.0.0.1:13004 using S4_GRAFANA_PASSWORD.
Prometheus is at http://127.0.0.1:19094 and OTLP gRPC at 127.0.0.1:14317.

## Beijing quarterly policy and CPU dashboards

Use the evaluator report from PR #89 based on #88 results. For a preview before
merge, export the exact Git blob without checking out another contributor's code.

~~~powershell
$report = Join-Path $env:TEMP 's4-quarters.md'
git fetch origin refs/pull/89/head
if ($LASTEXITCODE) { throw 'Failed to fetch #89' }
git log -1 --oneline FETCH_HEAD
python -c "import pathlib,subprocess,sys; pathlib.Path(sys.argv[1]).write_bytes(subprocess.check_output(['git','show',sys.argv[2]+':docs/quarterly_2016_evaluation_results.md']))" $report FETCH_HEAD
if ($LASTEXITCODE) { throw 'Failed to export report' }
python -m scripts.import_sprint4_quarters $report
if ($LASTEXITCODE) { throw 'Invalid report' }
$summary = Join-Path $env:TEMP 's4-metrics-summary.csv'
git fetch origin refs/pull/88/head
if ($LASTEXITCODE) { throw 'Failed to fetch #88' }
git log -1 --oneline FETCH_HEAD
python -c "import pathlib,subprocess,sys; pathlib.Path(sys.argv[1]).write_bytes(subprocess.check_output(['git','show','FETCH_HEAD:models/reports/update_policies/sprint3-final/metrics_summary.csv']))" $summary
if ($LASTEXITCODE) { throw 'Failed to export summary' }
python -m scripts.import_sprint4_quarters $report --summary $summary
~~~

Report-only preview is read-only. A load requires both sources. Counts must
match exactly. Tolerances are 0.00005 for MAE and gains and 0.005 seconds for
CPU. On any mismatch, retain the prior snapshot and send the two commit IDs
and the first conflict to the owners. Once the pair matches and is approved:

~~~powershell
python -m scripts.import_sprint4_quarters $report --summary $summary --load-local
~~~

After the final results land, rerun with docs/quarterly_2016_evaluation_results.md.
Check provenance with Nghĩa and Quyên first. A preview is not the final K2 result.
The importer checks a complete 4 × 3 × 5 grid and paired sample counts, baseline
and rounded gains. It replaces only monitoring.s4_quarters transactionally in
the selected project. It creates the grafana_monitor login only when absent.
If that role already exists, use its current password in .env. The importer
does not rotate existing credentials. Reloading
the same file must still give 60 rows. Use the snapshot hash in the detail table.

- /d/s4-policy-2016 shows MAE, Persistence and gain on common station-hours.
- /d/s4-cpu-2016 shows total training CPU (initial + retraining, rejected attempts
  included) and reported retrains. No synthetic RMSE or hourly interpolation.
- Choose delay 0, 24 or 72 and optionally a quarter or policy. Count common
  station-hours once per quarter. Persistence is a reference column.
- RC2 November 2015 remains separate. After #88, verify its R2 restore independently
  for 90d and 365d with the six manifest hashes, 8,640 base rows and 2,160 extra
  Persistence rows per window. Do not insert these into the 2016 results.

## January 2016 · Policy Replay Comparison

Use the [accepted reproduction](https://github.com/Nhom-4-HKDN-2026-2027/Nhom4-HKDN_2026-2027/pull/79#issuecomment-8124184460).
Keep its provenance separate from RC2 and the quarterly results. Follow the
January download loop in the [handoff guide](https://github.com/Nhom-4-HKDN-2026-2027/Nhom4-HKDN_2026-2027/blob/85bdbb01ba384a0c17958bccb83dd62d9e816ebc/docs/SPRINT3_DASHBOARD_HANDOFF.md)
in Git Bash with a fresh directory outside Git and private read-only R2
credentials per [STORAGE_LAYOUT.md](STORAGE_LAYOUT.md). Expect 11 objects
totaling 1,612,867 bytes. Preserve original line endings. Verify the two
manifests against the handoff before checking their entries.

~~~bash
(
  set -e
  cd "$jan_root"
  echo '6ea21e6fbaafd4de6f7d635373a6a7e0f29f7d7d650a2eb57577db1b11035ee0  SHA256SUMS' | sha256sum -c -
  echo 'bf041f198204d1f6502dce928dc31549d94ed938022e7a8e1cb452f1819a925a  provenance/SHA256SUMS' | sha256sum -c -
  sha256sum -c SHA256SUMS
  (cd provenance && sha256sum -c SHA256SUMS)
)
~~~

Stop on any error. From the repo root validate the CSV before importing.
Check for 744 distinct UTC hours in January 2016 for each combination of
no_update and weekly with delays 0, 24 and 72 hours.

~~~bash
python - "$jan_root/policy_history.csv" <<'PY'
import csv, sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from retraining.policy_history_validation import validate_history
path = Path(sys.argv[1])
start = datetime(2016, 1, 1, tzinfo=timezone.utc)
expected = {(start + timedelta(hours=h), p, d) for h in range(744)
            for p in ("no_update", "weekly") for d in (0, 24, 72)}
with path.open(encoding="utf-8-sig", newline="") as fp:
    keys = {(datetime.fromisoformat(r["sim_time"]), r["policy"], int(r["delay_hours"]))
            for r in csv.DictReader(fp)}
if validate_history(path) != 4464 or keys != expected:
    raise SystemExit("Unexpected January series")
print("January validated: 6 x 744")
PY
~~~

After validation, export COMPOSE_PROJECT_NAME in Git Bash for the intended
local stack. Confirm docker compose ps postgres lists the correct container.
The importer updates matching keys, so check the existing experiment first.

~~~bash
python -m scripts.import_policy_history --input "$jan_root/policy_history.csv" --experiment-id jan2016_policy_check
~~~

Confirm six groups of 744 rows. Inspect both MAE and CPU in Policy Replay
Comparison for January 2016 UTC. No retraining or R2 writes are needed.

## Vietnam · độ phủ nhãn

Mỗi trạm tính riêng từ lúc exporter khởi động. Grafana hiển thị
`vn_label_coverage_ratio` là tỷ lệ dự báo đã ghép được nhãn trên tổng số
dự báo duy nhất theo giờ đích. Trạm chưa có dự báo không có tỷ lệ.
`vn_pending_hours` đếm dự báo chưa có nhãn, kể cả giờ đích chưa đến.
Chỉ số này không phân biệt nhãn đến trễ với dữ liệu bị mất. Gửi lại cùng
dự báo hoặc hiệu chỉnh nhãn không làm tăng số cặp. Cảnh báo ingest quá
hai giờ vẫn hoạt động độc lập.

## Vietnam · kiểm tra adapter Parquet

Mở [Grafana Vietnam](http://127.0.0.1:13004/d/s4-vietnam?var-environment=sample).
Bộ lọc `environment` tách ba nguồn dữ liệu.

| Chế độ | Mục đích | Kết quả cần thấy |
|---|---|---|
| `sample` | CSV mẫu Hà Nội và TP.HCM từ 15–21/11/2025, đổi sang Parquet | 7 panel quan trắc và dự báo. Ba panel workflow trống vì bộ mẫu không có log huấn luyện. |
| `demo` | Sự kiện giả lập qua OpenTelemetry | 10 panel, 1 retrain, 3,5 giây CPU, 1 rollback, 100% nhãn, 0 dự báo đang chờ |
| `live` | Quan trắc và dự báo thật, log workflow riêng | Có dữ liệu sau khi nối các nguồn thật. Không điền số 0 thay cho log còn thiếu. |

### Kiểm thử độc lập, không cần khóa R2 hoặc OpenAQ

Chạy trong worktree sau khi bật stack. Lệnh thứ nhất chỉ dùng dữ liệu trong repo.
Lệnh thứ hai cần Grafana, Prometheus và OTel Collector local.

~~~powershell
python -m pytest -q tests/test_sprint4_monitoring.py tests/test_sprint4_parquet.py tests/test_sprint4_serving.py tests/test_sync_sprint4_vietnam.py
python -m scripts.check_sprint4_parquet
~~~

Script tạo bảy phân vùng tạm, mô phỏng cặp request/response bằng trung bình
PM2.5 tại giờ t và t−1 để dự báo t+1. Persistence dùng số đo tại t.
Đây là phép thử ghép dữ liệu, không đo chất lượng model hoặc gọi Serving.
Phép đối chiếu độc lập join theo giờ UTC thực tế, không lấy hai dòng liền kề
khi chuỗi bị khuyết giờ. Dữ liệu gốc và file của nhóm được giữ nguyên.

Kết quả mẫu đã kiểm tra gồm 815 quan trắc, 5 trạm, 791 cặp trạm–giờ đủ dữ liệu.
Với 5 trạm có nhãn, bộ kiểm tra Grafana đối chiếu 51 giá trị. Ba giá trị
về độ trễ gồm hai nguồn và nguồn chậm nhất. Tám giá trị còn lại được kiểm
tra ở cả chế độ All và từng trạm (6 lựa chọn). Bộ lọc trạm không ảnh hưởng
đến độ trễ nguồn hoặc số liệu workflow. All lấy trung bình PM2.5 gần nhất
của từng trạm, có thể khác giờ đích. MAE được tính theo số cặp đã ghép,
tỷ lệ có nhãn bằng tổng số cặp đã ghép chia tổng số dự báo.
Mẫu cũ nên tuổi dữ liệu lớn là bình thường. Các quy tắc cảnh báo chỉ xét live.
Chế độ chạy một lần xuất một lượt metric. Nếu mở lại sau khi metric hết hạn,
chạy lại lệnh và xem 15 phút gần nhất. Muốn so sánh theo thời gian, dùng exporter liên tục.

### Đọc trực tiếp dữ liệu của Tường

Adapter đọc `date=YYYY-MM-DD/data.parquet` trong thư mục gốc được chỉ định.
Từ #93 (345e882), kiểm thử mẫu gọi trực tiếp write_idempotent_partitions
trong thư mục tạm. Test tích hợp còn dùng build_live_hourly_batch để kiểm tra
nhãn thiếu, đến muộn, ghi lặp và hiệu chỉnh. Với dữ liệu thật, chạy
`python -m scripts.export_sprint4_live --partitions` để đọc DEFAULT_OUTPUT_DIR
của ingest. Nếu job có --output-dir riêng, truyền đường dẫn sau --partitions.
Thêm --captures để đối chiếu dự báo. Chế độ --sample cần thư mục riêng.
Khi kiểm tra Grafana, mỗi truy vấn Prometheus chưa có dữ liệu được thử lại
sau 3 giây trong tối đa 45 giây. Lỗi truy vấn báo ngay. Khi chuyển mẫu, bộ kiểm tra cho phép tối đa 45 giây chờ thay số liệu cũ, sau đó báo sai lệch.
Không cần copy code ingest vào branch monitoring.

### Theo dõi tự động từ R2

Khởi động stack Sprint 4 và kiểm tra Serving đã nạp model. Ví dụ dưới dùng
Serving local cổng 18042. Đổi URL theo môi trường. Dùng cấu hình R2 chỉ đọc
trong .env. Chạy duy nhất một tiến trình cho mỗi bộ dữ liệu và model.

~~~powershell
python -m scripts.export_sprint4_live --r2 ../s4-live-cache --serving-url http://127.0.0.1:18042/predict --poll-seconds 300
~~~

Lệnh này thay thế hai terminal capture và exporter thủ công. Không chạy đồng
thời hai cách. Dùng thư mục trống riêng ngoài Git. Mỗi 5 phút, kiểm tra danh
sách đối tượng và ETag. Khi khởi động hoặc khi danh sách thay đổi, đọc lại
các cặp snapshot hoàn chỉnh qua #93 để cập nhật Parquet. Chi phí tải lại tăng
theo lịch sử. Nếu mất kết nối, giữ cache và thử lại ở vòng sau. Chỉ gọi
Serving với quan trắc giờ vừa kết thúc. Không dự báo bù giờ đã qua.

Giữ live-captures.jsonl cùng cache để khôi phục khi khởi động lại. Khi nhãn
tới, exporter ghép theo trạm và giờ đích, xuất metric live qua OTLP. Nếu
thiếu đầu vào, chỉ cập nhật được độ trễ và các cặp đã có. Không dùng dữ liệu
phát lại để lấp khoảng trống live. Workflow retraining và rollback vẫn cần
nguồn log riêng. Thêm --once để kiểm tra một lượt (có thể ghi dự báo thật).
Ctrl+C để dừng. Lệnh không tự khởi động lại sau khi tắt máy.

### Đồng bộ thủ công

For a read-only R2 refresh, set the shared S3 variables in the ignored
.env and run the command below from the repository root. Use a separate
empty cache. Repeat after a new ingest run. This downloads all complete
snapshots and upserts daily partitions using #93. It does not run inference.
Use this cache instead of data/raw/vietnam_live in both commands below.
Keep historical replay captures separate from live captures.

~~~powershell
python -m scripts.sync_sprint4_vietnam --cache ../s4-vietnam-cache
~~~

~~~powershell
$partitions = 'data/raw/vietnam_live'
# Chỉ kiểm tra freshness khi chưa có log dự báo
python -m scripts.export_sprint4_live --partitions $partitions --once
# Terminal 1 khi đã có dữ liệu giờ vừa kết thúc và Serving thật đang chạy
python -m scripts.capture_sprint4_serving --partitions $partitions --captures logs/vietnam/predict-captures.jsonl --url http://127.0.0.1:8000/predict
# Terminal 2 tại thư mục repo sau khi có capture đầu tiên
$captures = 'logs/vietnam/predict-captures.jsonl'
python -m scripts.export_sprint4_live --partitions $partitions --captures $captures
~~~

Chỉ dùng các lệnh trên cho dữ liệu thật. Thêm `--sample` khi thử bằng bản sao lịch sử.
Không chạy hai exporter cùng nhãn môi trường trên cùng Collector. Chỉ dùng một
luồng model và một tiến trình ghi cho mỗi file. Capture kiểm tra mỗi 30 giây
(hoặc một lượt với --once), chỉ gửi PM2.5 của giờ UTC vừa kết thúc. Lấy lag theo
đúng trạm và giờ 1, 3, 24 giờ trước, dùng null nếu thiếu. Lịch theo giờ Việt Nam.
Ví dụ lúc 10:10, #93 loại mốc 10:00 khỏi dữ liệu đầu vào. Dùng quan trắc
09:00–10:00 với timestamp 09:00 để ước tính PM2.5 của khoảng 10:00–11:00.
Đây là ước tính trong giờ đang diễn ra, không phải dự báo trước đủ 60 phút.
Lưu received_at theo UTC để biết lúc nhận kết quả. Không lùi về giờ cũ hơn
nếu thiếu dữ liệu. Bỏ qua trạm đã có nhãn đích trong Parquet và loại phản hồi
từ 11:00 trở đi. Khi API lỗi, thử lại trong cùng giờ. Khi khởi động lại,
bỏ qua trạm–giờ đã ghi thành công.
Capture lưu cặp request/response dưới dạng JSONL, không lưu HTTP headers.

Để kiểm tra riêng bằng Serving cục bộ cấu hình môi trường sample, chạy
`python -m scripts.check_sprint4_parquet --serving-port 18041` với stack đang hoạt động.
Chỉ thêm `--legacy-calendar` khi model thử nghiệm cũ yêu cầu hour, weekday,
month kiểu double. Chế độ này phát lại 6 quan trắc cuối mỗi trạm qua HTTP,
ghép nhãn tại t+1 và so sánh độc lập với Grafana. Không truyền cổng sẽ dùng
trung bình hai giờ làm dự báo mẫu. Ví dụ một dòng capture rút gọn bên dưới.

~~~json
{"request":{"timestamp":"2026-01-02T06:00:00+07:00","features":[{"station_id":"HN","pm25_ug_m3":16}]},"response":{"status":"success","target_time":"2026-01-02T00:00:00Z","predictions":[18]}}
~~~

- Dùng 8 cột của `ingest.feature_contract.FEATURE_COLUMNS`. Ngày phân vùng theo UTC, giờ có múi giờ rõ ràng. Không lấy bản ghi tương lai. Với hàng chưa đến giờ, adapter đọc lại ở vòng sau.
- Freshness theo nguồn là tuổi quan trắc hợp lệ mới nhất trên các trạm. OpenAQ cần PM2.5 hợp lệ, Open-Meteo cần đủ 5 trường thời tiết hợp lệ. Đây là tuổi dữ liệu, không đo thời điểm job kết thúc hay tình trạng riêng từng trạm.
- Nhãn đến trước hoặc sau dự báo đều được ghép bằng station_id và target_time. Dự báo phải có đúng một trạm, một giá trị và chân trời một giờ. Bản ghi dự báo trùng không được tính lại.
- Phân vùng được ghi thay thế có thể sửa nhãn cũ. Adapter trừ sai số cũ, cộng sai số mới và giữ nguyên số cặp, dự báo và Persistence gốc. Không hỗ trợ thu hồi nhãn bằng cách xóa dòng. Nếu nguồn xóa dữ liệu, dừng rồi chạy lại từ bộ file đầy đủ.
- Adapter đọc các file thay đổi mỗi 10 giây. Nếu Parquet hỏng, sai schema, trùng khóa hoặc lệch ngày UTC, xem cảnh báo trong terminal. Những ngày hợp lệ vẫn được xử lý. Dòng JSONL chưa ghi xong được đọc ở lượt sau.
- State lưu trong RAM cho đợt thử ngắn. Giữ đủ phân vùng và file capture khi restart. Không dùng nhiều model hoặc nhiều phiên forecast cho cùng một khóa trạm–giờ.

### Nguồn JSONL và workflow


Open /d/s4-vietnam and select demo to exercise all ten panels. Demo runs do
not send live metric labels or touch Serving, Registry or Watchdog.

~~~powershell
python -m scripts.export_sprint4_live --demo --once
Start-Sleep -Seconds 12
python -m scripts.check_sprint4_local $report
~~~

For a continuous preview omit --once and stop with Ctrl+C. Use an isolated demo
collector for integration tests. The live view needs the following two producers.

1. Run python -m scripts.export_sprint4_live --feed <path-to-feed.jsonl>.
   Use this alternative only for a normalized JSONL feed, one model per feed.
   Each complete JSON line must use an explicit timezone. Example format only:

~~~json
{"kind":"ingest","source":"openaq","observed_at":"2026-12-26T08:00:00+07:00"}
{"kind":"ingest","source":"openmeteo","observed_at":"2026-12-26T08:00:00+07:00"}
{"kind":"prediction","station_id":"HN","event_time":"2026-12-26T08:00:00+07:00","target_time":"2026-12-26T09:00:00+07:00","prediction":20,"current_pm25":18}
{"kind":"label","station_id":"HN","target_time":"2026-12-26T09:00:00+07:00","actual":21}
~~~

Use newest successfully ingested observation per source, never poll time or a
future forecast. Confirm with Tường and Hương. PM2.5 is in µg/m³. Pair by station
and UTC target hour, forecast horizon 1h. Persistence uses the observation known
at prediction time. Only complete triples enter both MAEs. Reordered labels update
the aggregates without moving the latest target backwards. Grafana plots samples
at export time, not backdated to target time. State is in memory for this short
pilot. Restart replays the available feed, so retain the full session and use
stable station IDs. Conflicting duplicates are logged and skipped.

2. Reuse the existing workflow follower with Nhi's run/event logs and Nguyệt's
   committed rollback audit. Use a single writer per live model/policy and only
   Vietnam sources in this collector. Replace placeholders with confirmed inputs.

~~~powershell
python -m scripts.export_workflow_metrics --follow --otlp-endpoint http://127.0.0.1:14317 --runs $runs --events $events --rollback-audit $audit --model-name $model --policy $policy
~~~

Workflow CPU is cumulative process CPU, distinct from offline fit CPU. Do not add
history and live counts. Empty series mean no telemetry, not verified zero.

## Alerts and checks

See http://127.0.0.1:19094/alerts. VietnamIngestStale fires when age > 7200 s.
VietnamIngestMissing covers missing live source metrics for 2 minutes, including
when only demo is running. These rules are local; no external notifications.

~~~powershell
python -m pytest -q tests/test_sprint4_monitoring.py tests/test_sprint4_parquet.py tests/test_start_sprint4.py tests/test_start_stack.py
docker run --rm --entrypoint /bin/promtool -v "${PWD}/infra/observability/sprint4:/rules:ro" -w /rules prom/prometheus:v3.2.1 test rules alerts.test.yml
python -m scripts.start_sprint4 stop
~~~

Before handoff, validate real R2, the approved #89 snapshot and live source
timestamps, delayed labels, retrain and rollback totals against source logs.
Capture 2016 and real Vietnam screenshots for the ClickUp task after integration.
No demo data should be presented as production evidence.
