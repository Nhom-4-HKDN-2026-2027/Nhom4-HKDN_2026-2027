# Task 2 research evidence — v1.1.0-rc.1, partial delivery

This is development evidence, not the official final research matrix. P014-A is **partial — owner review required**; P014-B is blocked. Source revision: f93a2a535938e9098b71f829520e5421e436840c; baseline: 06e43e2e8c811dc8316879db850576b62644be38. The existing baseline directory remains authoritative for v1.0.0.

## Beijing

`beijing/90d` contains eight original P011 measured configurations (24h/72h); 0h P010 predictions are not available here. `beijing/365d` contains eight original P011 delayed configurations and four distinct P012 reconstructed 0h executions. P012 agrees with P010 aggregate results and fingerprints, but original P010 row-level equality and environment parity cannot be established. Its own CPU measurements remain attached to its own runs. Delivery IDs for P011 are derived identifiers; P012 IDs are recorded execution IDs. Each run has 7,556 common identities. `baseline_0h` contains four separate historical baseline runs for comparison; they are not P010 executions. Initial fingerprint parity with baseline is not established. The evaluation cutoff is 2015-11-30 23:00 UTC, with forecast cutoff 2015-11-27 23:00 UTC; label delay is additional to the one-hour forecast horizon. The evaluator output's `total_cpu_seconds` is initial plus update CPU, not total replay CPU. Source metadata separately records total replay CPU. P011 attempt CPU includes training and candidate evaluation; it is not a fit-only metric.

`training_window_comparison.json` includes 24 aggregate P010/P011 configurations; it is not a 24-run prediction matrix. P009 per-period validation is a separate experiment. Measured prediction records, evaluator output and provenance metadata are separated by window to preserve the evaluator schema.

## Elec2

`delayed_7712` contains 18 measured configurations across three delays with 7,712 common identities each. Run identifiers are derived delivery identifiers, not original recorded run IDs. `causal_8000/aggregate_evidence.json` reports seven P010 causal configurations and previous-label benchmark aggregates; prediction-level evidence was not found. Three threshold traces are from separate P011 traced executions on the 8,000-sample stream, not prediction files from P010. The learning-rate file covers 0.05 and 0.1, and the delayed no-update run uses 0.01; those are separate experiments. Keep the 8,000 and 7,712 populations separate.

## Monitoring and CPU

`monitoring/prediction_history_*` contains only cumulative prediction counts and error from observed label arrivals, and is **not** a nine-column importer file. No event timestamps or per-event CPU were recovered for the improved Beijing executions. PR #66 at 39a843cec0d8cfb619b4dd38c203d47df342bd45 requires explicit `--experiment-id` and non-null cumulative `retrain_cpu_seconds`; its comparison uses official trainer estimator-fit CPU. AI update-attempt CPU includes candidate evaluation and cannot be substituted. Preserve fit CPU, update-attempt CPU and total replay CPU as separate measurements. Use distinct November 90d/365d experiment IDs, add policy support and snapshot dimensions for experiment/window/delay, avoid January 2016 collisions, and separate offline replay from live Serving and Registry promotion. No monitoring database or dashboard was changed.

## Remaining evidence and rerun proposal

Original P010 90d/0h and 365d/0h prediction records, P010 Elec2 8,000 prediction records, and improved Beijing per-event attempt/drift timestamps with separate estimator-fit and candidate-evaluation CPU remain unavailable. If owners want complete original-like coverage, approve only targeted new executions: four 90d/0h Beijing policies and, if required, seven causal Elec2 configurations; capture predictions, run IDs, timestamped attempt outcomes, fit/evaluation CPU and drift events with the matching source/environment fingerprints. Monitoring histories for all requested improved runs require per-event instrumentation and targeted replay for each affected configuration (up to 24 Beijing runs), with new IDs and CPU kept with their own predictions. No replay or training was performed in P014-R01. The exact computational cost is unmeasured; recorded replay CPU in the aggregate metadata provides historical per-run observations, not a guarantee.

`recovery_evidence.csv` identifies source inventories; `experiment_manifest.json` and `SHA256SUMS` cover delivery files. See the canonical journal for the execution log and current quality gates.

## Delivery review record

**PARTIAL RESEARCH DELIVERY:** Beijing prediction coverage is 20/24 improved configurations. Four P012 365d/0h configurations are reconstructed; the four original P010 90d/0h prediction sets are unavailable. Baseline 0h evidence remains separate. P010 Elec2 causal results are aggregate-only. Improved Beijing event-level retraining timestamps and outcomes were not retained in the recovered records, and the monitoring importer history has not been delivered. Estimator-fit CPU and AI update-attempt CPU have different scopes as described above.

CASE22-R01's earlier `SHA256SUMS` has three mismatches; its later `SHA256SUMS-v2` verified successfully. Regression against integrated main was not performed. The final research matrix was not executed and final research approval and team acceptance remain pending.
