"""ModelRegistry adapter calling models/register_model.py (#59) and MLflowClient."""

import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Mapping

from retraining.config import RetrainingConfig
from retraining.types import RegisteredCandidate, TrainingArtifact

DEFAULT_REGISTER_SCRIPT = Path(__file__).resolve().parent.parent / "models" / "register_model.py"
_VERSION_RE = re.compile(r"Version\s+(\d+)")


class MlflowRegisterModelRegistry:
    """Register candidates via models/register_model.py (#59) with full MLflow/MinIO env."""

    def __init__(
        self,
        *,
        register_script_path: Path | str = DEFAULT_REGISTER_SCRIPT,
        tracking_uri: str | None = None,
        env: Mapping[str, str] | None = None,
        runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
        client: Any = None,
    ) -> None:
        self.register_script_path = Path(register_script_path)
        self.tracking_uri = tracking_uri
        self.env = dict(env) if env is not None else {}
        self.runner = runner
        self._client = client

    def _build_env(self, config: RetrainingConfig) -> dict[str, str]:
        merged = {**os.environ, **self.env}
        if self.tracking_uri:
            merged["MLFLOW_TRACKING_URI"] = self.tracking_uri
        merged.setdefault("MODEL_NAME", config.model_name)
        merged.setdefault("MODEL_ALIAS", config.model_alias)
        return merged

    def _get_client(self) -> Any:
        if self._client is None:
            import mlflow
            from mlflow.tracking import MlflowClient

            tracking_uri = self.tracking_uri or os.getenv(
                "MLFLOW_TRACKING_URI", "http://localhost:5000"
            )
            mlflow.set_tracking_uri(tracking_uri)
            self._client = MlflowClient(tracking_uri=tracking_uri)
        return self._client

    def get_champion_version(self, *, model_name: str, alias: str) -> str | None:
        from scripts.verify_champion import is_mlflow_not_found_error

        client = self._get_client()
        try:
            mv = client.get_model_version_by_alias(name=model_name, alias=alias)
            return str(mv.version)
        except Exception as exc:
            if is_mlflow_not_found_error(exc):
                return None
            raise

    def register_candidate(
        self,
        artifact: TrainingArtifact,
        *,
        config: RetrainingConfig,
    ) -> RegisteredCandidate:
        cmd = [
            sys.executable,
            str(self.register_script_path),
            "--model-name",
            config.model_name,
            "--no-alias",
        ]
        if artifact.run_id:
            cmd.extend(["--run-id", str(artifact.run_id)])
        if artifact.model_uri:
            cmd.extend(["--model-uri", str(artifact.model_uri)])

        env = self._build_env(config)
        if artifact.run_id:
            env["RUN_ID"] = str(artifact.run_id)
        if artifact.model_uri:
            env["MODEL_URI"] = str(artifact.model_uri)

        completed = self.runner(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        if completed.returncode != 0:
            details = (completed.stderr or completed.stdout or "").strip()
            raise RuntimeError(
                f"register_model.py failed with code {completed.returncode}: {details}"
            )

        output = completed.stdout or ""
        match = _VERSION_RE.search(output)
        if not match:
            raise RuntimeError(f"Could not parse registered version from output: {output!r}")

        return RegisteredCandidate(
            version=match.group(1),
            run_id=str(artifact.run_id),
        )

    def promote(self, *, model_name: str, alias: str, version: str) -> None:
        client = self._get_client()
        client.set_registered_model_alias(name=model_name, alias=alias, version=str(version))

    def restore_alias(
        self,
        *,
        model_name: str,
        alias: str,
        previous_version: str | None,
    ) -> None:
        client = self._get_client()
        if previous_version is None:
            client.delete_registered_model_alias(name=model_name, alias=alias)
        else:
            client.set_registered_model_alias(
                name=model_name,
                alias=alias,
                version=str(previous_version),
            )
