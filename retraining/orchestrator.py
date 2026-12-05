"""Shared orchestration flow used by scheduled and drift-triggered requests."""

import logging
import time
import traceback
import uuid
from datetime import datetime, timedelta, timezone
from typing import Callable

from retraining.config import RetrainingConfig
from retraining.ports import (
    CandidateEvaluator,
    CooldownStore,
    DataProvider,
    FailureAlerter,
    ModelRegistry,
    RunLogger,
    ServingReloader,
    Trainer,
)
from retraining.types import (
    RetrainingOutcome,
    RetrainingRequest,
    RetrainingRunRecord,
    RunStatus,
    TriggerType,
)

logger = logging.getLogger(__name__)


class RetrainingOrchestrator:
    """Coordinate adapters without owning data preparation or model training logic."""

    def __init__(
        self,
        *,
        config: RetrainingConfig,
        data_provider: DataProvider,
        trainer: Trainer,
        registry: ModelRegistry,
        evaluator: CandidateEvaluator,
        serving: ServingReloader,
        cooldown_store: CooldownStore,
        run_logger: RunLogger,
        alerter: FailureAlerter | None = None,
        clock: Callable[[], datetime] | None = None,
        cpu_clock: Callable[[], float] = time.process_time,
    ) -> None:
        self.config = config
        self.data_provider = data_provider
        self.trainer = trainer
        self.registry = registry
        self.evaluator = evaluator
        self.serving = serving
        self.cooldown_store = cooldown_store
        self.run_logger = run_logger
        self.alerter = alerter
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.cpu_clock = cpu_clock

    def run(self, request: RetrainingRequest) -> RetrainingOutcome:
        """Run one attempt and ensure a rejected/failed Candidate cannot replace Champion."""
        run_id = uuid.uuid4().hex
        started_at = self.clock()
        cpu_started = self.cpu_clock()
        champion_before: str | None = None
        candidate_version: str | None = None
        promoted = False
        promotion_attempted = False
        status = RunStatus.FAILED
        message = "Retraining failed"
        error_text: str | None = None

        try:
            if request.trigger_type is TriggerType.DRIFT:
                if request.trigger_retraining is not True:
                    status = RunStatus.SKIPPED
                    message = "Drift event does not request retraining"
                    return self._finish(
                        request=request,
                        run_id=run_id,
                        started_at=started_at,
                        cpu_started=cpu_started,
                        status=status,
                        promoted=False,
                        message=message,
                    )

                cooldown = timedelta(hours=self.config.drift_cooldown_hours)
                if not self.cooldown_store.try_acquire(now=started_at, cooldown=cooldown):
                    status = RunStatus.SKIPPED
                    message = "Drift retraining skipped: cooldown is active"
                    return self._finish(
                        request=request,
                        run_id=run_id,
                        started_at=started_at,
                        cpu_started=cpu_started,
                        status=status,
                        promoted=False,
                        message=message,
                    )

            champion_before = self.registry.get_champion_version(
                model_name=self.config.model_name,
                alias=self.config.model_alias,
            )
            dataset = self.data_provider.load_training_data(
                config=self.config,
                as_of=started_at,
            )
            artifact = self.trainer.train(dataset, config=self.config, request=request)
            registered = self.registry.register_candidate(artifact, config=self.config)
            candidate_version = registered.version

            evaluation = self.evaluator.evaluate(
                registered,
                champion_version=champion_before,
                config=self.config,
            )
            if not evaluation.accepted:
                status = RunStatus.REJECTED
                message = evaluation.summary or "Candidate did not pass evaluation"
                return self._finish(
                    request=request,
                    run_id=run_id,
                    started_at=started_at,
                    cpu_started=cpu_started,
                    status=status,
                    promoted=False,
                    candidate_version=candidate_version,
                    champion_before=champion_before,
                    message=message,
                )

            # Mark the attempt before the remote call: a timeout can occur after the
            # Registry has changed the alias, so the exception path must restore it.
            promotion_attempted = True
            self.registry.promote(
                model_name=self.config.model_name,
                alias=self.config.model_alias,
                version=candidate_version,
            )
            loaded_version = self.serving.reload(expected_version=candidate_version)
            if str(loaded_version) != str(candidate_version):
                raise RuntimeError(
                    "Serving loaded an unexpected version: "
                    f"expected {candidate_version}, got {loaded_version}"
                )

            promoted = True
            status = RunStatus.SUCCEEDED
            message = f"Candidate {candidate_version} promoted and loaded by Serving"
            return self._finish(
                request=request,
                run_id=run_id,
                started_at=started_at,
                cpu_started=cpu_started,
                status=status,
                promoted=promoted,
                candidate_version=candidate_version,
                champion_before=champion_before,
                message=message,
            )

        except Exception as exc:  # noqa: BLE001 - boundary of the orchestration workflow
            error_text = "".join(traceback.format_exception(exc))
            message = f"Retraining failed: {exc}"
            logger.exception("Retraining run %s failed", run_id)

            if promotion_attempted:
                try:
                    self.registry.restore_alias(
                        model_name=self.config.model_name,
                        alias=self.config.model_alias,
                        previous_version=champion_before,
                    )
                    if champion_before is not None:
                        self.serving.reload(expected_version=champion_before)
                except Exception:  # noqa: BLE001 - preserve original failure and log rollback failure
                    rollback_error = traceback.format_exc()
                    error_text = f"{error_text}\nRollback failure:\n{rollback_error}"
                    logger.exception("Rollback failed for retraining run %s", run_id)

            if self.alerter is not None:
                try:
                    self.alerter.notify_failure(run_id=run_id, message=message)
                except Exception:  # noqa: BLE001 - alert delivery must not mask workflow result
                    logger.exception("Failure alert could not be sent for run %s", run_id)

            return self._finish(
                request=request,
                run_id=run_id,
                started_at=started_at,
                cpu_started=cpu_started,
                status=RunStatus.FAILED,
                promoted=False,
                candidate_version=candidate_version,
                champion_before=champion_before,
                message=message,
                error=error_text,
            )

    def _finish(
        self,
        *,
        request: RetrainingRequest,
        run_id: str,
        started_at: datetime,
        cpu_started: float,
        status: RunStatus,
        promoted: bool,
        candidate_version: str | None = None,
        champion_before: str | None = None,
        message: str,
        error: str | None = None,
    ) -> RetrainingOutcome:
        finished_at = self.clock()
        cpu_seconds = max(0.0, self.cpu_clock() - cpu_started)
        record = RetrainingRunRecord(
            run_id=run_id,
            trigger_type=request.trigger_type.value,
            requested_at=request.requested_at,
            started_at=started_at,
            finished_at=finished_at,
            cpu_seconds=cpu_seconds,
            status=status.value,
            promoted=promoted,
            candidate_version=candidate_version,
            champion_before=champion_before,
            event_id=request.event_id,
            error=error,
        )
        try:
            self.run_logger.record(record)
        except Exception:  # noqa: BLE001 - logger failure should be visible, not hide run outcome
            logger.exception("Could not persist retraining run record %s", run_id)

        return RetrainingOutcome(
            run_id=run_id,
            status=status,
            promoted=promoted,
            candidate_version=candidate_version,
            champion_before=champion_before,
            message=message,
        )
