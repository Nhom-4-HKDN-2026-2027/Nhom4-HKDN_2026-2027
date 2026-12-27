# Sprint 3 — Task 2 results and recovery status

## Scope and protocol

Quarterly Independent Replay, 2016 Beijing PM2.5, 12 stations, four independent quarters, five policies, label delays 0/24/72h, one-hour forecast, 365-day training window, seven-day validation, seed 42, minimum 720 samples and UTC. Each quarter resets model and policy state. Quarter-end cutoff is passed once; the evaluator applies the 72-hour tail once.

K2 source: PR #90 commit `ae0d61eb8eab003c6b415e89503492a2d201142d`; event JSON SHA256 `4801480857441d490e1f54eab2141d1d17fdeed1021aeeaf96d02ba6f3a57cb5`. Detector `ks_harmonic_neff_k2`, K=2, alpha=.005/feature, feature fraction=.30, 30-day window, seven-day step. The accepted global experiment uses quorum 3/12, consecutive quorum ticks, first-tick trigger, four-tick/28-day global cooldown and a separate 24-hour consumer cooldown.

Quorum 3/12 was selected as the team-approved aggregation rule for one shared model: requiring corroboration from multiple stations reduces sensitivity to isolated station alerts, while avoiding the stronger requirement of a majority or all stations drifting simultaneously. This is a design rationale, not evidence that 3/12 is statistically optimal.

## K2 matrix and results

The immutable package is `s3://nhom4-data/reports/update_policies/sprint3-final-k2-all12-20261226T134310Z/`: 342 objects, 2,110,957,014 bytes; root SHA256 `1ab7ae6fb971d20d0c0f9dbb1dc4d97f8b4042e696588e6cb26ecd28cfcfe4bb`. It contains 60 runs (24 K2 plus 36 compatible historical runs) and 1,483,365 predictions; common IDs by quarter: 24,785 / 24,319 / 24,629 / 25,158. Run/prediction evidence and statistical outputs are in R2. No K2 result was changed during this handoff.

| Policy | MAE | RMSE | Retrain CPU (s) | Attempts | Accepted | Rejected | Failed |
|---|---:|---:|---:|---:|---:|---:|---:|
| No update | 9.080418 | 17.363820 | 0.000000 | 0 | 0 | 0 | 0 |
| Weekly | 9.076778 | 17.347175 | 946.807816 | 150 | 8 | 142 | 0 |
| Error-threshold | 9.083168 | 17.368587 | 421.741748 | 67 | 4 | 63 | 0 |
| Drift-triggered | 9.083003 | 17.364703 | 71.034150 | 12 | 1 | 11 | 0 |
| Periodic + drift | 9.078777 | 17.360242 | 961.228172 | 162 | 9 | 153 | 0 |

Pooled Persistence MAE/RMSE: 9.558231 / 18.472867. Total accounting: 391 attempts = 22 accepted + 369 rejected + 0 failed. Bootstrap (10,000, seed 42), Friedman, Wilcoxon and Holm results are in the evaluator package. A non-significant result is not evidence of equivalence.

## RC2 November 2015 recovery

Source prefix: `reports/update_policies/v1.1.0-rc.2/`. The original manifest has 53 entries plus `SHA256SUMS`; manifest SHA256 `27b22fc02dc4059ff0f63a0a1f0a4ab0f76c6e300ff71cbdf310372e8415100c`. R2 LIST returned exactly 48 matching objects; five Git payloads completed the package. All 54 files now exist under `models/reports/update_policies/v1.1.0-rc.2/` and all 53 entries pass SHA256. The 48 R2 objects total 40,116,249 bytes; full restored package totals 40,265,625 bytes. Payloads are ignored by Git and were not staged.

Both 90d and 365d histories retain 12 runs. Each policy history and extended history has 8,640 rows; Persistence builder output is 10,800 rows per window. Prior artifact-only metrics reproduction matched exactly; no RC2 training or production/dashboard import was run in this recovery.

## January 2016 Policy Replay Comparison

The original CSV and MLflow receipt remain missing. Owner accepted the protocol-based reproduction as the new handoff. Historical source commit `e0bfb82f65a1a3952ff8c012dc2c6dc4de25b180`; checksum-pinned raw/features and exact protocol/input provenance are in the uploaded package and sidecars. This is a reproduction, not the lost original.

New immutable R2 prefix: `reports/update_policies/jan2016-policy-check-reproduction-20261227T153750Z/`. It has 11 objects, 1,612,867 bytes. The eight-file reproduction package manifest SHA256 remains `6ea21e6fbaafd4de6f7d635373a6a7e0f29f7d7d650a2eb57577db1b11035ee0`; the sidecar provenance manifest SHA256 is `bf041f198204d1f6502dce928dc31549d94ed938022e7a8e1cb452f1819a925a`. All 11 objects were LISTed, GET into an empty directory and SHA-verified; strict history validation passed after restore.

| Delay | No update MAE | Weekly MAE | No update RMSE | Weekly RMSE | Weekly CPU (s) | Attempts | Accepted |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0h | 10.248841 | 9.999473 | 18.430690 | 18.029358 | 2.022044 | 3 | 2 |
| 24h | 10.248841 | 10.217999 | 18.430690 | 18.413662 | 1.997960 | 3 | 1 |
| 72h | 10.248841 | 10.155106 | 18.430690 | 18.172510 | 1.999528 | 3 | 1 |

The January result has 4,464 history rows (744 hourly ticks × six policy-delay series), 7,942 common station-target IDs, 24,992 initial training samples and 1,963 validation samples. One shared initial fit and nine weekly candidate fits were run: 4 accepted, 5 rejected, 0 failed. Weekly CPU excludes the initial fit. The strict validator, isolated PostgreSQL import and both Grafana MAE/CPU query shapes passed. No production database import was performed.

## Provenance limits, tests and status

The K2 global schedule is reproduced, but the underlying all-station detector inputs/calibration are not independently regenerable; independent out-of-sample status is not established. January inputs are independently checksum-verified, but the original January export is not recovered. Existing four historical final-consolidation R2 keys remain 404; their cause is unknown and they do not affect RC2/K2/current January packages.

At the January execution checkpoint: Python 3.11, `pip check`, Ruff check/format and full pytest passed (636 passed, 0 skipped, 2 third-party warnings). Isolated monitoring import/query checks passed. No RC2/K2 retraining occurred. Final GitHub Actions and reviewer state must be read from PR #88; PR #88 is not merged. Consumer acknowledgements remain pending.

For restore commands and dashboard use, see [Sprint 3 dashboard handoff](SPRINT3_DASHBOARD_HANDOFF.md). Full predictions, run metadata, evaluator outputs and provenance stay in R2; Git keeps the small canonical summary package only.
