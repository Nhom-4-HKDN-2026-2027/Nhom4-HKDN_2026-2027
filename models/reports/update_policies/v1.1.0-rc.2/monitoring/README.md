# November 2015 RC2 policy history

The two `policy_history_*d.csv` files use PR #66's exact nine-column importer
schema at `c44a41aaac7c9d924d787d3e8e234c7725f7cd2d`. Policy values are the
evaluator names: `No update`, `Weekly`, `Drift-triggered`, `Periodic + drift`.
The importer accepts these names; dashboard queries need matching series.

From a checkout containing Phú's PR, after Phú reviews and authorizes database
import, use distinct experiment IDs:

```sh
python scripts/import_policy_history.py --input models/reports/update_policies/v1.1.0-rc.2/monitoring/policy_history_90d.csv --experiment-id nov2015_ai_rc2_90d
python scripts/import_policy_history.py --input models/reports/update_policies/v1.1.0-rc.2/monitoring/policy_history_365d.csv --experiment-id nov2015_ai_rc2_365d
```

No database import is performed by this delivery. Keep January 2016 and RC1
experiments intact. The existing policy comparison dashboard hardcodes January
and two policies; select the RC2 experiment IDs, all four policy values, delay
and November UTC range in a separate view. The RC1 prediction-only dashboard
reads a different table and does not automatically display these histories.

Each row is the state after actual label arrivals and attempt events at that
simulation hour. Prediction errors use only the exact common scoring cohort;
update and drift counts include the complete original November replay, including
events after the common forecast cutoff. Until a prediction's label arrives it
does not enter metrics. Errors are empty before the first matched label.

`retrain_cpu_seconds` is cumulative official estimator-fit CPU only. Extended
history keeps candidate-evaluation CPU and whole-attempt CPU separate, as well
as accepted/rejected/failed outcomes and drift count. Nested CPU measurements
must not be added to whole-attempt CPU. See `../cpu_scope_metadata.json`.

Event CSVs and run metadata identify the execution behind each curve. Five
retained no-update runs have proven absent attempts/drift, so their update counts
and CPU are zero. Their unmeasured initial fit CPU remains null. The four P011
no-update execution identifiers were derived during RC1 delivery; the P012
365d/0h identifier was recorded during that reconstructed execution.

AI snapshot Gauge labels at this PR revision omit experiment/window/delay.
Phú must add these dimensions or export a single isolated scenario to avoid
overwriting series. The snapshot's legacy outcome helper uses
`training_succeeded`; use explicit `outcome` for any post-fit evaluation failure.
Offline accepted updates do not represent Registry promotion or Serving reload.
