# Automated Retraining Workflow – orchestration scaffold

This scaffold adds the orchestration layer without assuming unresolved Data Pipeline,
AI, drift-event, or persistent cooldown implementation details.

## Files

- `retraining/config.py`: values already stated in `CONTRACTS.md`.
- `retraining/types.py`: requests, outcomes, Candidate and run-record data structures.
- `retraining/ports.py`: interfaces for Data, AI, MLflow Registry, evaluation, Serving,
  cooldown, logging, and alerts.
- `retraining/cooldown.py`: process-local cooldown implementation for local tests only.
- `retraining/run_logger.py`: JSON Lines run logger; the destination path is injected.
- `retraining/orchestrator.py`: one shared flow callable by scheduled and drift triggers.
- `tests/test_retraining_orchestrator.py`: tests using fakes; no MinIO, MLflow, or API required.

## Important integration boundaries

1. `DataProvider` must later read the agreed Feature Table location and schema from MinIO.
2. `Trainer` must call the official AI training interface. This scaffold does not train a model.
3. `ModelRegistry.register_candidate()` must register without assigning `@champion`.
4. `CandidateEvaluator` must implement the final approved baseline/Champion rules, same-test-set
   comparison, schema checks, and latency validation. This scaffold intentionally does not copy
   the current `verify_champion.py` policy because its Persistence RMSE gate needs confirmation
   against the Contract's initial-deployment wording.
5. `InMemoryCooldownStore` loses state on process restart and is not suitable as the final shared
   cooldown store. Replace it with a durable, atomic adapter after the team agrees on storage.
6. Scheduler and Redpanda listener are deliberately not included yet. Both should create a
   `RetrainingRequest` and call the same `RetrainingOrchestrator.run()` method.

## Local test

From the repository root, after copying the `retraining/` and test file into the project:

```bash
python -m pytest -q tests/test_retraining_orchestrator.py
ruff check retraining tests/test_retraining_orchestrator.py
ruff format --check retraining tests/test_retraining_orchestrator.py
```

The orchestrator returns a `RetrainingOutcome` and attempts to write one run record for success,
rejection, skip, and failure. A failure after alias promotion attempts to restore the previous alias;
if there was no previous Champion, the registry adapter must remove the alias. Production adapters
must implement these semantics carefully and test them against the actual services.
