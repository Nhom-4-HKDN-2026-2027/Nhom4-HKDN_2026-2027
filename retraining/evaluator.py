"""CandidateEvaluator adapter delegating to scripts/verify_champion.py."""

import os
import subprocess
import sys
from pathlib import Path
from typing import Callable, Mapping

from retraining.config import RetrainingConfig
from retraining.types import EvaluationResult, RegisteredCandidate

DEFAULT_VERIFY_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "verify_champion.py"


class VerifyChampionEvaluator:
    """Evaluate a Candidate by invoking the shared scripts/verify_champion.py gate."""

    def __init__(
        self,
        *,
        script_path: Path | str = DEFAULT_VERIFY_SCRIPT,
        env: Mapping[str, str] | None = None,
        runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    ) -> None:
        self.script_path = Path(script_path)
        self.env = dict(env) if env is not None else None
        self.runner = runner

    def evaluate(
        self,
        candidate: RegisteredCandidate,
        *,
        champion_version: str | None,
        config: RetrainingConfig,
    ) -> EvaluationResult:
        del champion_version  # verify_champion.py resolves @champion directly from MLflow
        cmd = [
            sys.executable,
            str(self.script_path),
            "--model-name",
            config.model_name,
            "--require-same-week",
            "--expected-validation-days",
            str(config.validation_window_days),
        ]
        if candidate.version:
            cmd.extend(["--candidate-version", str(candidate.version)])
        else:
            cmd.extend(["--candidate-run-id", str(candidate.run_id)])

        merged_env = {**os.environ, **self.env} if self.env is not None else None
        completed = self.runner(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            env=merged_env,
        )
        accepted = completed.returncode == 0
        output = (completed.stdout or completed.stderr or "").strip()
        summary = (
            f"verify_champion.py passed for candidate {candidate.version or candidate.run_id}"
            if accepted
            else f"verify_champion.py rejected candidate {candidate.version or candidate.run_id}: "
            f"{output[-300:] if output else f'exit code {completed.returncode}'}"
        )
        return EvaluationResult(
            accepted=accepted,
            summary=summary,
            checks={"verify_champion": accepted},
        )
