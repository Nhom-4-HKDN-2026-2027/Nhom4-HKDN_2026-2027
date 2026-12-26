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
it does not depend on the CSVs being present in Git. The R2 policy-history source
contains 8,640 rows per window. The generated policy CSV contains 10,800 rows,
adding 720 hourly Persistence rows per delay. The command refuses to replace an
existing local output. Use the generated file even when updating an existing
installation. The extended event table is unchanged.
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

Supply the January 2016 replay export separately. Adjust the path to your
local copy. The RC2 files above cover November 2015 only.

```powershell
$history = 'logs/policy-comparison/policy_history.csv'
if (-not (Test-Path -LiteralPath $history)) { throw "Missing replay export $history" }
& $pythonExe -m scripts.import_policy_history --input $history --experiment-id jan2016_policy_check
if ($LASTEXITCODE -ne 0) { throw "January policy import failed" }
```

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
