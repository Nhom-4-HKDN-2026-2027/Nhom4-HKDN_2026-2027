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

## CASE 00 — Metadata/recovery finalization preflight (2026-12-26)

**Goal/input/source:** Preserve checkpoint `6ef9a03aa4dddd9ef36a9dddd40f0161236632e7` and establish clean state before metadata or recovery edits. **Method:** Fetch origin; inspect branch, worktrees, recent history, contracts, storage rules and Python dependency state. Search for `AGENTS.md`. **Result:** Current branch is `feat/task2-sprint3-quarterly-handoff`, HEAD matches checkpoint and origin task branch, working tree clean, `pip check` passes. `origin/main` is `f33ca87cc390eb7554a6dae1245c7cc0b02120ef`. No `AGENTS.md` is present in the repo. Existing worktrees were inventoried and left unchanged. `adaptive-ml-thesis` instructions were read earlier in this execution thread. **Risk/limit:** Existing canonical metadata contains stale current pointers to the Sentinel-era evaluation; no mutation has occurred yet. **Status: PASS.**

## CASE 01 — Canonical metadata audit, before edits

**Goal/input/source:** Map every metadata pointer and consumer in the four-file `sprint3-final` Git package, while preserving historical package records. **Method:** Read `run_metadata.json`, package reproducer, tests and repository references. **Finding:** Top-level `version` says K2 but `canonical_evaluation_version`, `R2.prefix`, `R2.root_*`, all four quarter `R2_prefix` and evaluator block still identify the earlier evaluation/PR #86 contract. `final_k2_all12_handoff` identifies the current 342-object K2 prefix and manifest. `cloud_objects` has the legacy catalog plus the K2 manifest; historical missing-key snapshot is nested under the old published package record. Current in-repo consumers are the K2 quarterly runner (`final_k2_all12_handoff`), final-package tests (`runs`, `cloud_objects`, `cloud_reference_audit`, `historical_recovery`) and `reproduce.py` (`historical_recovery`; its `pull` uses explicit CLI prefix and manifest, not metadata). **Compatibility constraint:** Do not remove/rename `runs`, `historical_recovery`, `cloud_objects` or historical snapshot fields; update canonical pointers and add versioned K2 inventory without changing historical values. **Status: PASS.** Canonical aliases now resolve to K2; prior evaluation pointers and per-run history remain captured in normalization history and the historical package catalog.

## CASE 02 — Canonical metadata normalization plan

**Goal/input/source:** Make the verified K2 package the single current evaluation pointer while retaining legacy metadata, 60 per-run records and all historical manifests. **Dependency map:** In-repo readers are limited to `scripts/run_k2_quarterly_benchmark.py` (K2 source payload), `models/reports/update_policies/sprint3-final/reproduce.py` (historical recovery graph and explicit pull CLI), and `tests/test_sprint3_final_package.py` (run matrix, cloud catalog, historical graph). The evaluator consumes quarterly R2 CSVs, not this root metadata. **Method:** Preserve existing fields and data; replace current aliases (`canonical_evaluation_version`, `R2`, quarter pointers, evaluator/reproduction current fields) with the K2 version; move legacy R2/PR86 values into a clearly named historical section; add all current 342 objects to the catalog from the verified root manifest. Keep per-run source lineage unchanged. **Result:** Canonical version, root prefix/manifest, four quarter handoff references and evaluator now point consistently to K2/PR #89. The 342-object package snapshot and 911-entry current/historical/RC2 catalog are present. Run provenance remains 24 measured K2 runs plus 36 historical reuses; reused source checkpoints and hashes remain intact. **Status: PASS.**

## CASE 03 — K2 clean restore plan

**Status: PASS.** See CASE 03 result above: clean pull, exact 342-object inventory and checksums, and metric reproduction passed with zero model fits.

## CASE 04 — RC2 clean recovery plan

**Status: PASS** for clean artifact recovery and importer validation. Missing-object and checksum-mismatch fail-closed unit tests are included; no database or Grafana writes occurred.

## CASE 03 — K2 restore result

Detached checkpoint `6ef9a03` with no local artifacts pulled the published K2 prefix to a new empty directory via the existing reproducer. LIST and restored inventory both contained 342 objects / 2,110,957,014 bytes; root manifest hash remained `1ab7ae6fb971d20d0c0f9dbb1dc4d97f8b4042e696588e6cb26ecd28cfcfe4bb`. Per-file SHA and exact inventory passed. Artifact metrics reported 60 runs, 391/22/369/0 attempts/accepted/rejected/failed and zero model fits. The four quarter matrices have 15 runs each; prediction IDs, run linkage and fingerprints match the restored snapshot. Full-precision pooled MAE/RMSE/CPU exactly match the approved table. **Status: PASS; no training or inference run.**

## CASE 04 — RC2 clean recovery result

From the detached clean checkout (no RC2 source CSVs), the current builder GET/size/SHA-verified all four pinned R2 inputs. The 90d and 365d commands each validated 8,640 source history rows and produced 10,800 output rows; strict `validate_history` passed. The two extended-history R2 objects were also restored at their manifest-pinned SHA values (1,960,465 and 1,974,547 bytes); `scripts.import_ai_extended_history --dry-run` validated 8,640 rows / 12 runs for each window. No database, Docker or Grafana mutation occurred. The policy importer uses the same strict history validator invoked by the builder; its DB import was deliberately not run. **Status: PASS for clean artifact recovery and importer validation; production dashboard import not performed.**

## CASE 05 — Historical four-key 404 result

HEAD on all four old final-consolidation keys still returns HTTP 404. Each exact expected SHA matched both local `final-package-readback` and Git commit `0147aa7d4cc9952043879d5cc06ed9dfee1590ae`. Root cause remains unknown. The old prefix remains incomplete, but exact bytes are recoverable; the published K2 package is unaffected. No upload or overwrite was attempted. **Status: PARTIAL, incident isolated and historical lineage retained.**

## CASE 07 — Result invariance

Read-only recomputation from the clean restored predictions matched the supplied pooled metrics to six decimal places: No update 9.080418/17.363820; Weekly 9.076778/17.347175; Error-threshold 9.083168/17.368587; Drift-triggered 9.083003/17.364703; Periodic + drift 9.078777/17.360242 (MAE/RMSE). Persistence is 9.558231/18.472867. Retrain CPU totals also match: 0 / 946.807816 / 421.741748 / 71.034150 / 961.228172 seconds in the same policy order. **Status: PASS; no prediction, metric or benchmark result changed.**

## CASE 08 — Canonical pointer, recovery and regression tests

**Goal/input:** Keep the current K2 package authoritative while preserving older evaluation/RC2 lineage; guard clean recovery and failure paths. **Changes:** Added regression assertions for current K2 canonical/version/quarter handoff pointers, 342-object package inventory, evaluator SHA/source, 24+36 provenance split, and preserved historical 404 references. Added RC2 tests that fail closed on missing R2 object and checksum mismatch; no local fallback. Updated Phú dashboard handoff with six RC2 object keys, sizes, SHA256 values, recovery commands and expected rows. **Commands/results:** `.venv/bin/python -m ruff check .` PASS; `.venv/bin/python -m ruff format --check .` PASS (131 files); `.venv/bin/python -m pip check` PASS; full `pytest -v` with verified K2 event fixture: 636 passed, 0 skipped, 2 dependency warnings. `git diff --check` and staged diff check PASS before final metadata refresh. **Limit:** R2 clean recovery is evidenced separately in CASE 03/04; no model training, benchmark inference, database import or Grafana mutation. **Status: PASS.**

## CASE 09 — Historical incident and final handoff state

All four old final-consolidation keys still return 404 from R2; each expected byte stream matches the local readback and Git commit `0147aa7d4cc9952043879d5cc06ed9dfee1590ae`. Cause is unknown; no key was recreated or overwritten. The incident does not affect the K2 342-object restore or six-object RC2 recovery. **Status: PARTIAL** for old-prefix completeness; current K2 and RC2 handoffs remain independently verified.

## PHASE FINAL — Main integration and PR #88 readiness (2026-12-26)

| Hạng mục | Kết quả | Evidence |
|---|---|---|
| Main SHA | `f33ca87cc390eb7554a6dae1245c7cc0b02120ef` | `git fetch origin --prune`; `HEAD..origin/main` rỗng; main là ancestor của feature |
| Feature validation SHA | `267c2df9de2ca0c15a07021f303e9731e2cc7926` | Pushed PR #88 head; branch đã đồng bộ với origin |
| Main ahead/behind feature | `0/13` | `git rev-list --left-right --count origin/main...HEAD`; không có merge mới cần tạo |
| PR #88 mergeability | `MERGEABLE`, `BLOCKED` bởi `REVIEW_REQUIRED` | PR #88; review của `christxhoa` là COMMENTED, chưa có approval |
| Git objects audited | 160 (13 commit, 83 tree, 64 blob) | Quét object range `origin/main..HEAD`, credential pattern hits = 0 |
| Credential findings | Không phát hiện | `.env` không được track; không có sensitive key/certificate paths; GitHub Secret Scanning API trả 404, nên alert list không truy cập được |
| K2 recovery | PASS, 342/342; 2,110,957,014 bytes; 60 runs, zero model fits | Local clean restore SHA root `1ab7ae6f…fe4bb`; metric-only reproduction: 391/22/369/0 |
| Quyên handoff | Đã đăng | [PR #89 handoff](https://github.com/Nhom-4-HKDN-2026-2027/Nhom4-HKDN_2026-2027/pull/89) |
| Phú RC2 recovery | PASS, 6/6 object; 90d/365d 8,640 source và 10,800 output rows | Clean recovery và importer dry-run CASE 04; [PR #79 handoff](https://github.com/Nhom-4-HKDN-2026-2027/Nhom4-HKDN_2026-2027/pull/79) |
| Contract compatibility | PASS; không có main delta kể từ feature integration | `origin/main` đã là ancestor; không có interface mới để hòa giải |
| Regression | PASS: 636 passed, 0 skipped, 2 dependency warnings | Full local suite với SHA-pinned K2 fixture |
| GitHub Actions | PASS | [51969238294](https://github.com/Nhom-4-HKDN-2026-2027/Nhom4-HKDN_2026-2027/actions/runs/51969238294), [51969243265](https://github.com/Nhom-4-HKDN-2026-2027/Nhom4-HKDN_2026-2027/actions/runs/51969243265), both at `267c2df9` |
| Training executions | 0 | Phase Final |
| Benchmark inference executions | 0 | Phase Final |
| R2 write operations | 0 | Phase Final |

`git diff` between main and feature showed no missing upstream commits; existing merge commit `8aa5d38` already integrates `f33ca87`. No merge conflict or code integration change was needed. K2 and RC2 sources, metadata and results were not changed in this phase. GitHub branch-protection endpoint also returned 404, so protection rules could not be independently read. Historical four-key R2 404 remains documented with unknown cause and does not affect current K2 or RC2 recovery. **Conclusion: TECHNICALLY READY — AWAITING APPROVAL.** Do not merge PR #88 automatically.


## FINAL RECOVERY OVERRIDE — Full RC2 and Phú dashboard blocker (2026-12-26)

**Scope correction:** Earlier CASE 04/04B language that called RC2 “PASS” referred only to the six inputs used by the Persistence and extended-history checks. That was not full package recovery and did not establish complete dashboard handoff. The canonical metadata now distinguishes `rc2_full_recovery` from the six-object subset.

**RC2 original package:** Clean restore contained 54 files: 53 entries in the original `models/reports/update_policies/v1.1.0-rc.2/SHA256SUMS` plus the manifest itself. The 53 entries split into 48 R2 objects and five Git payloads. Every entry matched the pinned SHA256, and the manifest SHA256 is `27b22fc02dc4059ff0f63a0a1f0a4ab0f76c6e300ff71cbdf310372e8415100c`. R2 prefix `reports/update_policies/v1.1.0-rc.2/` already held all 48 expected objects; no upload or overwrite occurred. The 54-file restore is in the local isolated recovery directory and the full per-file path/size/SHA/source inventory is recorded at `rc2_full_recovery.files` in canonical `run_metadata.json`.

**RC2 verification:** Both windows contain 12 runs, 90,672 prediction rows, and 7,556 common prediction IDs per run. For 90d, 49 attempts = 0 accepted + 49 rejected + 0 failed. For 365d, 50 attempts = 8 accepted + 42 rejected + 0 failed. Policy and extended histories each have 8,640 source rows per window; the Persistence builder produced 10,800 rows/window; strict history validation and extended-history dry-run passed (8,640 rows, 12 runs/window). Read-only metric reproduction matched the original `metrics_by_run.csv` and `metrics_summary.csv` exactly (maximum numeric delta 0) for both windows. No model fits, database imports or Grafana changes were performed. The RC2 release provenance still records the original reconciliation caveats: 19 new, 4 original P011, 1 reconstructed P012, and original P010 predictions not recovered.

**January dashboard input:** BLOCKED. Monitoring handoff contract expects `logs/policy-comparison/policy_history.csv`, experiment `jan2016_policy_check`, 744 hourly timestamps, six input series and 4,464 rows. Searches across repository/Git history, local project/backups, the complete R2 bucket inventory, connected Drive and ClickUp found no original January export. November RC2 and 2016 K2 are distinct protocols and were not substituted. No file, checksum or upload key can be proposed without source bytes. Phú needs the original January export plus provenance/SHA256 before Policy Replay Comparison can be validated/imported. Therefore RC2 November package restore is PASS; full Phú dashboard handoff and overall final acceptance remain BLOCKED.

**Execution counters for this recovery:** training 0; benchmark inference 0; experimental result modifications 0; R2 uploads/overwrites/deletes 0; credential uploads 0. Historical four-key final-consolidation 404 incident remains independent, cause unknown; its original bytes match Git/local copy. K2 package remains the previously verified 342-object immutable package and its result values were not changed.

## CASE 00–12 — Full recovery and final delivery check (2026-12-26)

| Hạng mục | Kết quả | Evidence |
|---|---|---|
| RC2 manifest | 53/53 entries; 54/54 files tính cả `SHA256SUMS` | Clean restore; SHA256 của từng entry và manifest đều khớp; manifest SHA `27b22fc02dc4059ff0f63a0a1f0a4ab0f76c6e300ff71cbdf310372e8415100c` |
| RC2 source split | 48 R2 objects + 5 Git payloads | R2 LIST = 48 objects / 40,116,249 bytes; tracked Git source checkpoint `585692022947d6b3721bde0fa5ce2a31d79f24bc` |
| RC2 artifacts | PASS, complete November package | Predictions, runs, drift, retraining events, diagnostics, evaluator outputs, histories and 23 provenance files are present per source manifest |
| RC2 metric reproduction | PASS | 90d and 365d `metrics_by_run.csv` and `metrics_summary.csv` reproduced exactly from saved predictions/runs; maximum numeric delta 0; zero model fits |
| RC2 monitoring | PASS for November inputs | 8,640 policy-history rows and 8,640 extended-history rows/window; Persistence output 10,800/window; strict validator and extended importer dry-run PASS for both windows; no database/Grafana write |
| January policy dashboard source | **BLOCKED** | Original `logs/policy-comparison/policy_history.csv` not found in Git/history, local backups, full R2 inventory, connected Drive or ClickUp. Required 744 timestamps / 6 series / 4,464 rows cannot be verified without source. No substitute or upload made |
| K2 immutable package | PASS, unchanged | 342/342 objects; 2,110,957,014 bytes; manifest root SHA `1ab7ae6fb971d20d0c0f9dbb1dc4d97f8b4042e696588e6cb26ecd28cfcfe4bb`; 60 runs / 1,483,365 predictions; previous verified metrics unchanged |
| K2 provenance | Preserved | 24 measured K2 + 36 compatible reused; K2 schedule input remains commit `ae0d61eb8eab003c6b415e89503492a2d201142d`, event JSON SHA `4801480857441d490e1f54eab2141d1d17fdeed1021aeeaf96d02ba6f3a57cb5`; raw detector regeneration/out-of-sample status remains unestablished |
| Regression | PASS | `pip check`; Ruff check; Ruff format; full suite **636 passed, 0 skipped, 2 warnings** with the SHA-pinned real K2 fixture; canonical package verifier and `SHA256SUMS` pass |
| Git object security | PASS for detected credential patterns | 2,228 objects streamed at checkpoint `62a568e8b4f6496a99e8e7dfaeae273db2af2e5e` (1,630 reachable via refs/reflogs, 598 unreachable/dangling); `git fsck --full` exit 0. No AWS/GitHub/Slack/private-key/Cloud secret pattern hits. `.env` is untracked. Matches against local environment values were only local service defaults equal to checked-in `.env.example`; private `SHARED_S3_ACCESS_KEY`/`SHARED_S3_SECRET_KEY` values did not match Git objects. GitHub secret-scanning endpoint is unavailable (404), so server-side alert inventory was not independently read |
| External HTML | Structural update PASS; browser visual check not verified | `/home/trggonos/project/HKDN_Task2_Sprint3_Bao_Cao_Final.html` updated in place; 22 inline SVG figures, internal anchors unique/valid; Brave/browser runtime unavailable here |
| Execution counters | No experiment or cloud mutation | Training 0; benchmark inference 0; experimental result edits 0; R2 uploads 0; overwrites 0; deletions 0; credential uploads 0 |

**Final state: BLOCKED.** The November RC2 package and K2 data are verified, but Phú's full dashboard handoff is incomplete until the original January 2016 replay source and provenance are supplied. PR #88 remains open and is not merged; reviewer approval is still pending. The existing four-key historical final-consolidation 404 incident remains unresolved in cause, with original bytes matching Git/local recovery. No new R2 version was created because no verified additional source bytes were available.
