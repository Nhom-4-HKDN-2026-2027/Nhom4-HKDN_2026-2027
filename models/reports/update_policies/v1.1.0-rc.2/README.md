# Beijing development evidence — v1.1.0-rc.2

P016-R01 completes the bounded November 2015 Beijing evidence package. Read
`experiment_manifest.json` for actual counts, verification results and source
identities. This package contains new P016 executions and five retained RC1
no-update runs. Reconstructed P012 evidence remains identified as reconstructed;
no original P010 prediction records are claimed recovered.

Verified matrix: 19 new + 4 original P011 + 1 reconstructed P012 run = 24
configurations, 181,344 scored records and 7,556 exact common identities per run.
There are 99 attempts: 8 accepted, 91 rejected, 0 failed; 53 drift events.
Each window has 90,672 prediction rows and 8,640 hourly monitoring rows.
Independent MAE/RMSE deviations from full-precision historical aggregates are at
most 1.78e-15; attempt/outcome/drift counts and model fingerprints agree.

`beijing/90d/` and `beijing/365d/` contain separate strict evaluator inputs,
metrics, metadata, training diagnostics, drift points and retraining events.
Additional identity/CPU fields are kept outside the evaluator input schemas.
Evaluator metric outputs and logs are included. Its redundant scored-prediction
CSVs are retained in the external execution checkpoint and can be regenerated
from the provided inputs with the unchanged evaluator commands below.
`monitoring/` contains importer-compatible history and extended cumulative
history. `provenance/` records source/configuration/recovery/validation evidence.
Elec2 artifacts remain in `../v1.1.0-rc.1/elec2/` and are not duplicated here.

Development only: November UTC replay, one-hour horizon, additional delays
0/24/72h, seed 42, seven-day validation, training windows 90/365d. Policy,
detector, cooldown, sample requirements and official trainer parameters remain
those recorded in P010/P011/P012. All policy comparisons within one window and
delay must have identical initial fingerprints and exact scoring identities.
The common forecast cutoff is November 27 23:00 UTC; the last label cutoff is
November 30 23:00 UTC. Attempts continue through the original full-month replay.

## Verify and evaluate

From this directory, run `sha256sum -c SHA256SUMS`. From the project root, in its
existing Python 3.11 virtual environment, run the unchanged evaluator:

```sh
.venv/bin/python evaluate.py --predictions models/reports/update_policies/v1.1.0-rc.2/beijing/90d/development_predictions.csv --runs models/reports/update_policies/v1.1.0-rc.2/beijing/90d/development_runs.csv --cutoff 2015-11-30T23:00:00Z --output-dir /tmp/p016-evaluate-90d
.venv/bin/python evaluate.py --predictions models/reports/update_policies/v1.1.0-rc.2/beijing/365d/development_predictions.csv --runs models/reports/update_policies/v1.1.0-rc.2/beijing/365d/development_runs.csv --cutoff 2015-11-30T23:00:00Z --output-dir /tmp/p016-evaluate-365d
```

The evaluator's `total_cpu_seconds` is initial training plus update attempts.
Whole replay process CPU is separately named `replay_cpu` in run metadata.
Monitoring `retrain_cpu_seconds` is fit-only; evaluator `retrain_cpu_seconds`
retains the established AI whole-attempt scope. These are different contracts.
See `cpu_scope_metadata.json` for measured boundaries and null semantics.

## Reproduce without publication

Use source revision and hashes in the manifest, applying the included AI-only
`provenance/instrumentation.patch` to that clean revision when necessary. The
patches use zero context to keep their artifact diffs free of context-line
whitespace; apply with `git apply --unidiff-zero` at the recorded clean revision.
The optional `provenance/notebook.patch` appends only the RC2 evidence cells. The
official trainer, evaluator and acceptance gates are unchanged. Keep the
notebook's final-execution approval gates disabled. Install from the project's
existing dependency lock; the measured environment is recorded in provenance.
The independent verifier also checks the current source files against the
measured hashes and validates PR #66's pinned importer without database writes:

```sh
.venv/bin/python models/reports/update_policies/v1.1.0-rc.2/provenance/verify_delivery.py --project-root "$PWD" --package models/reports/update_policies/v1.1.0-rc.2 --output /tmp/p016-independent-verification.json
```

Configure access to the existing official MinIO service using the project's
normal environment setup. No credentials are included. With RC1 present and
checksum-valid, run this package's runner with a new output directory:

```sh
.venv/bin/python models/reports/update_policies/v1.1.0-rc.2/reproduce.py --project-root "$PWD" --output /tmp/p016-new-measurements
```

The runner reads official MinIO observations, validates their fixed manifest,
preserves the exact common population and self-checks temporal availability,
outcome accounting, CPU nesting, initial model parity and configuration coverage.
It executes 19 configurations and retains five proven no-update RC1 runs.
Each new execution gets a new UUID; CPU and predictions remain together.
It refuses an existing output directory and preserves individual execution
receipts before matrix export. A new reproduction has its own measured CPU;
it does not replace this delivery's measurements. No production writes occur.

`provenance/executed_runner.py` preserves the exact measured runner, whose hash
is recorded by each new execution. `reproduce.py` additionally normalizes the
retained timestamp columns before combining tables, so strict evaluator CSVs
use one UTC timestamp format. This serialization correction changes no instant,
prediction, event or CPU measurement and required no experimental rerun.

## Limits

Candidate-evaluation CPU measures the replay validation/prediction/gate phase.
The unchanged official trainer also validates internally; its internal validation
CPU is not separately exposed and remains in attempt overhead. Fit plus replay
evaluation does not equal whole-attempt CPU. Initial fit-only CPU is unavailable
for retained runs and remains null. Historical CPU and new CPU are kept separate.
The 19 new runs measured 134.290613554s update fit CPU, 12.323272866s replay
candidate-evaluation CPU and 433.019387835s whole-attempt CPU. The residual
286.405501415s includes the additional processing described in the CPU metadata.
New-run initial training CPU is 82.133607802s; initial plus update is
515.152995637s; whole replay CPU is 787.969659907s. These nested scopes must
not be added together. Retained-run CPU is reported separately, and historical
hardware/load parity with new executions is not established.

This is an offline artifact handoff. Database import, Grafana changes, live
HTTP/OTel end-to-end integration, integrated-main regression, final research
approval and team acceptance are separate pending actions. No final research
matrix, Elec2 experiment, Registry promotion or Serving alias change was run.
