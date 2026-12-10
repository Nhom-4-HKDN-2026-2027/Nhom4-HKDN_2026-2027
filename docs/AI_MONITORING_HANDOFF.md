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

## RC2 integration update

Source commit: 5251184587be968b3fd83df03da5b068aaf099ae.
Package: models/reports/update_policies/v1.1.0-rc.2/.

The RC1 coverage and limitations above describe the historical RC1 delivery.
RC2 supplies all 24 Beijing configurations: four policies, three additional
label delays and two training windows. Each run uses 7556 common prediction IDs.

Verification performed:
- 53 exact delivery checksums verified on a separate LF-normalized copy.
- All 24 runs reconciled against predictions and evaluator metrics.
- 99 attempt events reconciled against hourly CPU/outcome histories.
- 53 drift events reconciled against hourly extended histories.
- Nine-column histories reconciled with extended histories.
- PostgreSQL policy_history contains 8640 rows and 12 configurations per RC2 experiment.

Experiment IDs:
- nov2015_ai_rc2_90d
- nov2015_ai_rc2_365d

Dashboard: PM2.5 - AI Policy Quality and Fit CPU (RC2).
Configuration: infra/observability/grafana/dashboards/ai-development-cost.json.

The dashboard shows cumulative MAE, RMSE and update estimator-fit CPU.
Initial training CPU is excluded. Rejected fits retain their measured cost.
Events continue through the original replay, including after the common
forecast cutoff.

Fit CPU and replay candidate-evaluation CPU are components within whole-attempt
CPU. They must not be added to whole-attempt CPU. Trainer-internal validation
remains within attempt overhead rather than the separately measured replay
evaluation phase. Retained initial fit CPU remains unavailable/null.

The nine-column import remains separate from the extended-history import.
monitoring.ai_extended_history now stores 8640 rows and 12 runs per window,
including drift, accepted/rejected/failed outcomes and separate CPU scopes.
Final run totals reconcile to 99 attempts, 8 accepted, 91 rejected, 0 failed
and 53 drift events across both windows.

The RC2 Grafana dashboard displays six panels: MAE, RMSE, cumulative update
fit CPU, training attempts, detected drift events and offline update outcomes.
Extended validator/importer tests: 21 passed. PostgreSQL import and Grafana
display were checked locally.

Live OTel snapshot experiment/window/delay dimensions remain pending.
Explicit event outcome must be used to distinguish post-fit evaluation failures.

RC1 and January 2016 results are preserved. Live HTTP/OTel integration,
integrated-main regression and the final onboarding item remain separate
pending checks.
