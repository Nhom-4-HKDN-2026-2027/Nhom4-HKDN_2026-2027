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

```powershell
docker compose up -d postgres
$rc2Root = 'models/reports/update_policies/v1.1.0-rc.2'

foreach ($window in @(90, 365)) {
    & $pythonExe -m scripts.import_ai_extended_history --input "$rc2Root/monitoring/extended_history_${window}d.csv" --experiment-id "nov2015_ai_rc2_${window}d" --training-window-days $window --dry-run
    if ($LASTEXITCODE -ne 0) { throw "Validation failed: $window" }
}

foreach ($window in @(90, 365)) {
    & $pythonExe -m scripts.import_policy_history --input "$rc2Root/monitoring/policy_history_${window}d.csv" --experiment-id "nov2015_ai_rc2_${window}d"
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

## Deliverable screenshot

Open `http://localhost:3000/d/ai-nov2015-rc2-quality-cost` and choose training
window **365**, label delay **24**, UTC interval **2015-11-01 to 2015-12-01**.
Capture MAE and cumulative update fit CPU with all four policy legends visible.
Keep the provenance panel visible when practical. Use a real Grafana screenshot,
not an illustration. Add it to the PR description after checking query results.

CPU is cumulative estimator-fit CPU for update attempts, including rejected
fits and excluding initial training. Do not add it to whole-attempt CPU. Offline
acceptance is not evidence of Registry promotion or a live Serving reload.

## Review and onboarding

The branch intentionally excludes `retraining/policy_gate.py`,
`scripts/train_shared_initial.py`, `retraining/cli.py` changes and dbt post_hook
changes. `docs/TEAM.md` stays unchanged: Phu's PR-merged box remains unchecked.
Request normal review and passing CI; check the onboarding item only after an
actual merge. The merged dashboard PR and screenshot are the Sprint 3 deliverable.
