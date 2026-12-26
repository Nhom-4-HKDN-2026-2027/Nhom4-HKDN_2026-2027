# Sprint 3 — Task 2 final execution journal

**Scope:** Quarterly Independent Replay, five update policies, 12 Beijing stations, three label delays and four independent quarters. Full run-level/prediction-level records, evaluator outputs and the expanded case journal are in the immutable versioned R2 package below. No production retraining, registry promotion, serving deployment or PR merge was performed.

## Protocol and source pins

- Branch: `feat/task2-sprint3-quarterly-handoff`; working base was local task branch `b8904cfa7f5b2ed774ad31da34bd36020899fff6` (two commits ahead of its remote at audit time).
- K2 source: PR #90 commit `ae0d61eb8eab003c6b415e89503492a2d201142d`; official event JSON SHA256 `4801480857441d490e1f54eab2141d1d17fdeed1021aeeaf96d02ba6f3a57cb5`.
- Evaluator: PR #89 commit `5260593aa54b8635f107fa671e36d3bedfa51d30`.
- 365d training, 7d validation, 1h horizon, seed 42, 720 minimum samples, weekly 7d, UTC; independent quarter state; delays 0/24/72h. Common prediction IDs: Q1 24,785; Q2 24,319; Q3 24,629; Q4 25,158.
- K2: `ks_harmonic_neff_k2`, K=2, alpha .005/feature, fraction .30, 2014–15 calibration as reported, 2016 evaluation, 30d window/7d step. One global 12-station model; quorum 3/12; first tick in consecutive quorum episode triggers; global cooldown 4 ticks/28d; consumer cooldown 24h. These are separate clocks.

## Results and evidence

- Schedule reproduced: 12 stations, 93 unique events, 28 station triggers; 19 opportunity-linked, 8 local-only, 1 absorbed; 4 global opportunities: 2016-01-02 16:00Z (support 4), 2016-02-06 16:00Z (11), 2016-04-16 16:00Z (4), 2016-07-09 16:00Z (3); Q4 none. Support counts stations with drift, including suppressed station triggers. Two equal-count `top_features` can swap order; schedule times/counts remain stable.
- K2 quarterly training: 24/24 measured runs, no failed runs; 593,346 predictions. Combined with 36 compatible historical No-update/Weekly/Error-threshold runs: 60 runs and 1,483,365 prediction records. Per quarter: 15 runs; 371,775 / 364,785 / 369,435 / 377,370 records. Combined attempt accounting: 391 = 22 accepted + 369 rejected + 0 failed. Exact common IDs and initial fingerprints were checked before reuse.
- Official evaluator ran separately per quarter with quarter-end UTC cutoff; its 72h tail rule applied once. Bootstrap: 10,000 resamples, seed 42; station/run statistics and Friedman/Wilcoxon/Holm outputs are preserved. Restore-time metric reproduction is artifact-only and made zero model fits.
- Full regression: Python 3.11; `pip check`, Ruff check and format pass; pytest 621 passed, 0 skipped, 2 third-party warnings.
- RC2 reviewer fix: pinned Cloudflare R2 inputs restored and SHA checked; 90d and 365d history sources each 8,640 rows, builder output 10,800 rows each; strict history validation passed. No DB/dashboard import.
- Report: `docs/sprint3-final-report.html`; Brave desktop and 390px mobile render checked.

## R2 and recovery blocker

New immutable package: bucket `nhom4-data`, prefix `reports/update_policies/sprint3-final-k2-all12-20261226T134310Z/`; 342 objects, 2,110,957,014 bytes. Root `SHA256SUMS` SHA256: `1ab7ae6fb971d20d0c0f9dbb1dc4d97f8b4042e696588e6cb26ecd28cfcfe4bb`. Upload, exact inventory, clean restore and per-file SHA verification passed; restored 60-run metric reproduction passed.

Four older references under `reports/update_policies/sprint3-final/final-consolidation-20261221T160104Z/` still return 404: `SHA256SUMS`, `metrics_summary.csv`, `reproduce.py`, `run_metadata.json`. Matching bytes were recovered locally/Git; root cause is not established. No old key was overwritten or re-uploaded. The new versioned package is the verified handoff; the old missing-key incident remains recorded.

## K2 provenance limits and acceptance

The PR #90 schedule implementation/output is reproducible and pinned. The notebook's underlying all-12 station input/calibration source is unavailable, so raw detector regeneration, full preprocessing causality and independent out-of-sample status are not established. Asia/Shanghai detector timestamps and one-hour event availability were preserved as separate UTC fields; no benchmark runs trigger before availability. No shared contract was changed.

#88 and #90 remain open; #89 remains draft at audit. Reviewer approval and dependent merges are pending. Sprint 3 is technically supported by measured runs and verified handoff evidence, but is not officially closed. Do not infer equivalence from non-significant tests.

## Reproduction and handoff

Restore using the existing `models/reports/update_policies/sprint3-final/reproduce.py pull` command with the prefix above and the root manifest SHA; then run `verify` and `metrics`. Run PR #89 evaluator separately for each quarter with quarter-end UTC cutoff and `--stat-unit both --bootstrap-resamples 10000 --bootstrap-seed 42`. Full training is not reproduced by these artifact commands. Prediction CSV, runs CSV, full evaluator outputs, per-run K2 diagnostics, source provenance and journal are in the R2 package; canonical Git package contains only `metrics_summary.csv`, `run_metadata.json`, `SHA256SUMS`, and `reproduce.py`.


**Final regression after merging latest `origin/main` (including PR #91/#92/#95/#96):** `pip check`, Ruff check/format pass; real-fixture `pytest -v` 631 passed, 0 skipped, 2 third-party dependency warnings. Changed legacy package assertions now read the final evaluator summary schema and pin the new R2 manifest record; no benchmark output was regenerated.


**CI run 529 result:** failed only because the PR runner checkout did not contain the unmerged PR #90 commit object needed by `git show`; the exact opportunity source bytes are now preserved in canonical `run_metadata.json`, and the runner uses them only when the pinned commit object is unavailable, verifying both source commit and SHA. A regression test covers that shallow-checkout path.

**Final regression after CI source-pinning fix:** `pip check`, Ruff check/format and canonical Git-package verifier pass; real-fixture full suite **632 passed, 0 skipped, 2 third-party dependency warnings**. GitHub Actions CI run 531 passed after the fix.
