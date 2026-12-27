# Sprint 3: offline policy history and AI cost dashboards

This change splits the PostgreSQL history importers and two Grafana dashboards
out of PR #66. PR #72 has already merged. It does not change training gates,
shared initial training, the retraining CLI, dbt hooks, or onboarding status.

## Setup

Run from the repository root. Add a private `REPLAY_DB_PASSWORD` to your local
`.env`. Do not commit its value. Set `POSTGRES_DB` to the database used by your
existing Compose stack (default `mlflow`). The policy importer creates the
`grafana_monitor` login, sets this password and grants SELECT on policy history.
Run it before the extended importer, which grants SELECT on extended history.

Activate the project Python environment first. Run both blocks in the same
PowerShell session.

```powershell
$pythonExe = (Get-Command python -CommandType Application | Select-Object -First 1).Source
docker compose up -d --wait postgres
$rc2Root = 'models/reports/update_policies/v1.1.0-rc.2'

foreach ($window in @(90, 365)) {
    & $pythonExe -m scripts.import_ai_extended_history --input "$rc2Root/monitoring/extended_history_${window}d.csv" --experiment-id "nov2015_ai_rc2_${window}d" --training-window-days $window --dry-run
    if ($LASTEXITCODE -ne 0) { throw "Validation failed: $window" }
}

foreach ($window in @(90, 365)) {
    & $pythonExe -m scripts.build_rc2_persistence --window $window
    if ($LASTEXITCODE -ne 0) { throw "Persistence validation failed for $window" }
    & $pythonExe -m scripts.import_policy_history --input "logs/rc2/policy_history_${window}d.csv" --experiment-id "nov2015_ai_rc2_${window}d"
    if ($LASTEXITCODE -ne 0) { throw "Policy import failed: $window" }
    & $pythonExe -m scripts.import_ai_extended_history --input "$rc2Root/monitoring/extended_history_${window}d.csv" --experiment-id "nov2015_ai_rc2_${window}d" --training-window-days $window
    if ($LASTEXITCODE -ne 0) { throw "Extended import failed: $window" }
}

docker compose -f docker-compose.yml -f docker-compose.dashboard-history.yml up -d grafana
```

Keep using both Compose files for subsequent Grafana updates. Other services
can continue using the base file. If the Grafana password is changed in `.env`,
rerun the policy importer to synchronize its database login.

The two dashboards are:

- **PM2.5 — Policy Replay Comparison**: January 2016 policy history, experiment
  `jan2016_policy_check`. Import that experiment's history CSV separately using
  `scripts.import_policy_history` if you want this historical dashboard populated.
- **PM2.5 - AI Policy Quality and Fit CPU (RC2)**: November 2015 replay, both
  training windows, four policies and delays 0/24/72h. It uses the two RC2 tables.

`scripts.build_rc2_persistence` reads the pinned RC2 prediction and policy-history
objects from Cloudflare R2 using the private `SHARED_S3_*` settings in `.env`;
it does not fall back to CSVs in Git or elsewhere. The six objects below are the builder/dashboard subset. The complete original November RC2 package was also restored in a clean workspace: 53 manifest entries plus `SHA256SUMS` (54 files), comprising 48 R2 objects and five Git payloads. All entry SHA256 values match the manifest; manifest SHA256 is `27b22fc02dc4059ff0f63a0a1f0a4ab0f76c6e300ff71cbdf310372e8415100c`. The complete per-file inventory is in canonical `run_metadata.json` under `rc2_full_recovery.files`. No RC2 object was uploaded or overwritten.

| R2 key (under `reports/update_policies/v1.1.0-rc.2/`) | Bytes | SHA256 |
|---|---:|---|
| `monitoring/policy_history_90d.csv` | 845,886 | `9772e7f23355789b52dc51923b6e571a4aaa2fe0fd5757cfcf808b56eb221a36` |
| `monitoring/policy_history_365d.csv` | 840,863 | `4cf508d0f2803761bef05f273ff9baaa71bb998ab9ac89c77a78ef3f105be9c9` |
| `beijing/90d/development_predictions.csv` | 17,029,441 | `59973313d914ce495e90db18c28a0cb656d5cd0039c86f81d7ab08b688e5810b` |
| `beijing/365d/development_predictions.csv` | 17,005,937 | `fda80eb8354143c245f533397c9a38bea355b76045bf3f2888265ef8d1ba93a3` |
| `monitoring/extended_history_90d.csv` | 1,960,465 | `81a52073a3ed6f507a9fec7f3491c657b81b28d7e55f590cb5332c2b42ce0e40` |
| `monitoring/extended_history_365d.csv` | 1,974,547 | `795a823c9206efa1c627848d84b54062ebef08531af69d35312838dc0e0b5e5c` |

From a clean checkout, with private `SHARED_S3_*` values set in the local environment, restore the complete 48-object R2 portion into the RC2 package directory. Five payload files and `SHA256SUMS` are already in Git. The manifest loop is the source of the object list; it skips those five Git payloads and verifies all 53 entries after download:

```bash
rc2_root=models/reports/update_policies/v1.1.0-rc.2
prefix=reports/update_policies/v1.1.0-rc.2/
while read -r expected relative; do
  case "$relative" in
    beijing/90d/evaluator/metrics_summary.csv|beijing/90d/run_metadata.json|beijing/365d/evaluator/metrics_summary.csv|beijing/365d/run_metadata.json|reproduce.py) continue ;;
  esac
  mkdir -p "$(dirname "$rc2_root/$relative")"
  python -m scripts.shared_data pull "$prefix$relative" "$rc2_root/$relative"
done < "$rc2_root/SHA256SUMS"
(cd "$rc2_root" && sha256sum -c SHA256SUMS)
```

Clean restore verified 54/54 files. Artifact-only evaluator reproduction matched RC2 `metrics_by_run.csv` and `metrics_summary.csv` exactly for both training windows with zero model fits. No RC2 package object was uploaded or overwritten.

For just the extended-history dashboard inputs, a clean checkout can pull and validate those two objects as follows (their pinned hashes are in the table above):

```bash
mkdir -p logs/rc2/recovered
python -m scripts.shared_data pull reports/update_policies/v1.1.0-rc.2/monitoring/extended_history_90d.csv logs/rc2/recovered/extended_history_90d.csv
python -m scripts.shared_data pull reports/update_policies/v1.1.0-rc.2/monitoring/extended_history_365d.csv logs/rc2/recovered/extended_history_365d.csv
sha256sum logs/rc2/recovered/extended_history_90d.csv logs/rc2/recovered/extended_history_365d.csv
python -m scripts.import_ai_extended_history --input logs/rc2/recovered/extended_history_90d.csv --experiment-id nov2015_ai_rc2_90d --training-window-days 90 --dry-run
python -m scripts.import_ai_extended_history --input logs/rc2/recovered/extended_history_365d.csv --experiment-id nov2015_ai_rc2_365d --training-window-days 365 --dry-run
python -m scripts.build_rc2_persistence --window 90
python -m scripts.build_rc2_persistence --window 365
```

The builder downloads and checks the two source files for each window directly
from R2. For recovery, obtain the extended-history objects at the keys above
and verify their listed SHA256 values before running the dry-run commands. The
R2 policy-history source contains 8,640 rows per window. The generated policy
CSV contains 10,800 rows, adding 720 hourly Persistence rows per delay. The
command refuses to replace an existing local output. Outputs are
`logs/rc2/policy_history_90d.csv` and `logs/rc2/policy_history_365d.csv`.
Extended-history dry-run validation passed for 8,640 rows and 12 runs per
window. No database import or Grafana changes are part of cloud recovery. The
extended event table is unchanged.
Persistence uses the released current-hour forecast column `y_pred_persistence`
and zero fit CPU. The horizontal reference repeats its MAE at each policy cost
for comparison. All four policies must agree on prediction IDs, labels, release
times and baseline predictions for each delay. The builder checks cumulative
matched counts and MAE at each hour before import.

## Deliverable screenshot

Open `http://localhost:3000/d/ai-nov2015-rc2-quality-cost` and choose training
window **365**, label delay **24**, UTC interval **2015-11-01 to 2015-12-01**.
Capture MAE vs cumulative fit CPU with all four policies and Persistence visible.
Keep the provenance panel visible when practical. Use a real Grafana screenshot,
not an illustration. Add it to the PR description after checking query results.

CPU is cumulative estimator-fit CPU for update attempts, including rejected
fits and excluding initial training. Do not add it to whole-attempt CPU. Offline
acceptance is not evidence of Registry promotion or a live Serving reload.

## January policy comparison

**Status: reproduction verified locally; cloud handoff pending owner acceptance.** The original `policy_history.csv` and initial MLflow receipt remain absent. A separately identified reproduction was run from historical protocol source commit `e0bfb82f65a1a3952ff8c012dc2c6dc4de25b180` and checksum-verified MinIO raw/features. It is not represented as the original export. Package workspace: `/home/trggonos/project/HKDN_Task2_Sprint3_work/jan2016-reproduction/package/` (8 files, 1,597,316 bytes; SHA256 of its `SHA256SUMS`: `6ea21e6fbaafd4de6f7d635373a6a7e0f29f7d7d650a2eb57577db1b11035ee0`). No R2 upload or production dashboard import has occurred.

The recoverable protocol is:

- UTC interval `[2016-01-01T00:00:00Z, 2016-02-01T00:00:00Z)`; scoring cutoff `2016-01-29T00:00:00Z` (72-hour tail).
- Six independent scenarios: `no_update` and `weekly` × label delays 0, 24 and 72 hours. Each scenario starts from the same shared initial model; no model or policy state carries between scenarios.
- Feature columns, in source order: `station_id`, `pm25_ug_m3`, `pm25_lag_1h`, `pm25_lag_3h`, `pm25_lag_24h`, `hour`, `weekday`, `month`, `temperature_c`, `relative_humidity_pct`, `wind_speed_m_s`, `wind_direction_deg`, `precipitation_mm`.
- Shared initial fit: delay-72 labels matured as of 2016-01-01; validation `[2015-12-22T00:00:00Z, 2015-12-29T00:00:00Z)`; 90-day training window; minimum 720 samples. The source calls `train_model` without overriding its LightGBM defaults: 300 estimators, learning rate 0.05, 31 leaves, seed 42, 2 jobs, verbosity -1.
- Weekly candidate fits: first at Jan 8 00:00 UTC, then every seven days while the next one-hour forecast is before the scoring cutoff. Training uses only labels available at that clock; validation ends at `now - delay` and spans the preceding seven days; training window 90 days; minimum 720 samples.
- Acceptance gate: candidate MAE and RMSE must each beat persistence; candidate MAE must beat current champion and be at most 98% of champion MAE; candidate RMSE must be at most 101% of champion RMSE.
- Predictions are queued by station and target hour and scored only when `label_available_at == now`; all six scenarios must have identical scored keys. Hourly history records cumulative matched count, MAE, RMSE, retraining CPU, attempts and accepted updates.
- CPU is estimator-fit process CPU for weekly candidates only. It excludes the shared initial fit and evaluation/prediction work. The historical source does not assert station coverage itself.
- The dashboard contract expects 744 hourly timestamps × 6 series = 4,464 history records; these are output checks, not sufficient training inputs.

The verified source input set is MinIO raw Beijing (manifest SHA256 `2d96ff038f45418781cf1758797881fb590953e4a24caa86ec750f254871f547`; source archive SHA256 `6b76e63af227a131612f4e6acb3b11cf346a0c18f504547681c4787135d0b422`; 420,768 rows, 12 stations) and MinIO feature prefix (60 objects, 12,948,531 bytes; object-inventory SHA256 `a649c66ce09dd0a2ab94bee725582b76583dec43c328cac7a283bcf721affe4d`). Raw and feature core values matched; all three lag columns matched past-only shifts with zero mismatches. Existing Q1 replay batches and emitted labels matched the verified raw data exactly. The new replay inputs use `[2015-09-22T23:00:00Z, 2016-02-01T00:00:00Z)`, enough for the source-derived 90-day train interval beginning Sep 23, the Dec 22–29 validation, and January delayed-label scoring. Their file SHA256 values are recorded in `source/reproduction_inputs.json` alongside the workspace package.

The reproduction produced 744 hourly ticks in each of six series (4,464 rows), 7,942 common scored station-target IDs, and passed the strict policy-history validator. The temporary isolated PostgreSQL import and the two Grafana panel query shapes returned 4,464 rows / 744 timestamps / six series; that test database and volume were removed. The source file's import key remains `jan2016_policy_check`; the artifact metadata keeps the distinct `jan2016_policy_check_reproduction` identity until accepted.

| Delay | No update MAE | Weekly MAE | No update RMSE | Weekly RMSE | Weekly fit CPU (s) | Attempts | Accepted |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0h | 10.248841 | 9.999473 | 18.430690 | 18.029358 | 2.022044 | 3 | 2 |
| 24h | 10.248841 | 10.217999 | 18.430690 | 18.413662 | 1.997960 | 3 | 1 |
| 72h | 10.248841 | 10.155106 | 18.430690 | 18.172510 | 1.999528 | 3 | 1 |

Across weekly scenarios: 9 attempts, 4 accepted, 5 rejected, 0 failed. The single shared initial fit had 24,992 training and 1,963 validation samples; its fit CPU is recorded separately and excluded from dashboard retraining CPU. The result is locally verified and ready for owner review. Upload to a new immutable R2 prefix and import to the real dashboard only after the owner accepts this new reproduction as the replacement source.

The local verified package is not yet a Phú handoff. After owner acceptance and immutable R2 publication, Phú should restore the accepted version to a clean checkout and run the repository's `scripts.import_policy_history` command with experiment ID `jan2016_policy_check`; do not use this agent-local workspace path or import before acceptance.

Policy Replay Comparison defaults to UTC from 2016-01-01 00:00 to
2016-02-01 00:00. Open the dashboard without time overrides in the URL.
Expect 744 hourly timestamps and six input series (4,464 rows). Weekly is
shown separately for delays of 0, 24 and 72 hours. No update shows the maximum
non-null value across delays at each hour. Check MAE and CPU independently.

## Review and onboarding

The branch intentionally excludes `retraining/policy_gate.py`,
`scripts/train_shared_initial.py`, `retraining/cli.py` changes and dbt post_hook
changes. This dashboard PR leaves `docs/TEAM.md` unchanged.
Request review and verify CI before merging. Attach the screenshot showing
MAE and cumulative fit CPU per policy to the dashboard PR.
