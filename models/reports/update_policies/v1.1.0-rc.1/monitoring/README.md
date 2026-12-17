# Prediction-only monitoring evidence

These hourly cumulative curves use actual recorded label arrival timestamps and include only the 7,556 common scoring identities. Errors before the first matched label are empty. They cover the November UTC simulation clock and do not include attempts, accepted updates or CPU. They are not compatible with PR #66's nine-column importer. The latter's comparison measures estimator-fit CPU, while AI attempt CPU includes candidate evaluation; per-event times and separate CPU measurements are missing. See the package README for the compatibility proposal.
