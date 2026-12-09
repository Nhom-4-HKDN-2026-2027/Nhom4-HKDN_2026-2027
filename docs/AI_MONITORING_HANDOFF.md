# AI development prediction history

## Source and verification

Source branch: improve/task2-model-update-policies
Delivery commit: b74dc0d80d08357374e1754d33f1e5d32355e812
Package: models/reports/update_policies/v1.1.0-rc.1/

The delivery is partial research evidence, not the final experimental matrix.

The extracted files used CRLF line endings. A separate LF-normalized copy
was created, preserving the original extraction. All 32 files in SHA256SUMS
then matched their original checksums.

History was independently checked against prediction records and evaluator
results: run metadata, shared prediction identities, matched counts at each
history timestamp, cumulative MAE/RMSE and final persistence metrics.

Only labels available at each history timestamp contribute to its errors.

## Coverage

| Window | Available delays | Runs | History rows |
|---|---|---:|---:|
| 90 days | 24h, 72h | 8 | 5760 |
| 365 days | 0h, 24h, 72h | 12 | 8640 |

Each available run contains 7556 common prediction identities.

The simulation period is November 2015 UTC. History runs from
2015-11-01T00:00:00Z through 2015-11-30T23:00:00Z.

The 365-day zero-delay runs are P012 reconstructions. Original prediction-level
equality with P010 is unverified. The four missing 90-day zero-delay prediction
sets are not replaced with historical baseline runs.

## Import

Run commands from the repository root. Use the checksum-verified package copy.

```powershell
$package = "logs/ai-handoff/rc1-b74dc0d/models/reports/update_policies/v1.1.0-rc.1-verified-lf"

& $pythonExe -m scripts.import_ai_prediction_history --input "$package/monitoring/prediction_history_90d.csv" --experiment-id nov2015_ai_rc1_90d --training-window-days 90 --dry-run

& $pythonExe -m scripts.import_ai_prediction_history --input "$package/monitoring/prediction_history_365d.csv" --experiment-id nov2015_ai_rc1_365d --training-window-days 365 --dry-run
```

After successful validation, remove --dry-run to import. PostgreSQL must be
running and the existing grafana_monitor role must be available.

The importer validates the seven-column CSV before calling Docker. Rows are
upserted into monitoring.ai_prediction_history using
(experiment_id, run_id, sim_time). Reusing an experiment with a different
training window is rejected.

Distinct experiment IDs preserve the January 2016 results in the existing
monitoring.policy_history table.

## Dashboard

Configuration:
infra/observability/grafana/dashboards/ai-development-history.json

Dashboard: PM2.5 - AI Development History (partial delivery)

Select training window and additional label delay. The dashboard compares
four policies using cumulative MAE/RMSE on the simulated November UTC clock.

90d/0h returns no data because those prediction records are unavailable.
Intermediate curves across delays may contain different matured-label
populations, even though final available runs share the same identities.

## CPU and event limitations

The delivered prediction histories contain no CPU, attempt counts or accepted
update counts. Missing observations are not replaced with zero.

AI update-attempt CPU includes training and candidate evaluation. It is not
equivalent to estimator-fit CPU. The evaluator field total_cpu_seconds represents
initial plus update CPU; source metadata separately records total replay CPU.

Improved-run retraining event timestamps and separate fit/evaluation CPU are
unavailable. This integration therefore displays prediction quality only and
does not reconstruct CPU or retraining-event timelines.

Offline accepted updates do not establish Registry promotion or Serving reload.
This integration does not establish end-to-end HTTP policy replay.

## Validation performed

- 32 delivery checksums verified on the LF-normalized copy.
- Prediction/history/evaluator consistency verified for 20 available runs.
- Importer tests: 12 passed.
- PostgreSQL counts: 5760 rows / 8 runs and 8640 rows / 12 runs.
- Grafana checked at 90d/24h, 365d/0h and missing 90d/0h.

Delivery artifacts and local verification logs remain outside the committed
source files.
