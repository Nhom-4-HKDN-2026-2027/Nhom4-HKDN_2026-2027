"""Concrete DataProvider and ServingReloader adapters for end-to-end retraining runs."""

import json
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from retraining.config import RetrainingConfig


def _default_s3_loader(uri: str) -> pd.DataFrame:
    from models.train import load_feature_table

    return load_feature_table(uri)


class FeatureTableDataProvider:
    """Load feature tables from MinIO S3 (via models/train.py) or local CSV/Parquet files."""

    def __init__(
        self,
        source_uri: str | Path,
        *,
        s3_loader: Callable[[str], pd.DataFrame] | None = None,
    ) -> None:
        self.source_uri = str(source_uri)
        self.s3_loader = s3_loader or _default_s3_loader

    def load_training_data(self, *, config: RetrainingConfig, as_of: datetime) -> pd.DataFrame:
        del config, as_of
        if self.source_uri.startswith("s3://"):
            return self.s3_loader(self.source_uri)

        path = Path(self.source_uri)
        suffix = path.suffix.lower()
        if suffix == ".parquet":
            return pd.read_parquet(path)
        if suffix == ".csv":
            return pd.read_csv(path, dtype={"station_id": "string"})
        raise ValueError(
            f"Unsupported input format for FeatureTableDataProvider: {self.source_uri}"
        )


class HttpServingReloader:
    """Trigger FastAPI POST /reload and return the active model_version."""

    def __init__(
        self,
        serving_url: str = "http://localhost:8000",
        *,
        timeout_seconds: float = 15.0,
        urlopen_fn: Callable[..., Any] = urllib.request.urlopen,
    ) -> None:
        self.serving_url = serving_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.urlopen_fn = urlopen_fn

    def reload(self, *, expected_version: str) -> str:
        del expected_version
        reload_url = f"{self.serving_url}/reload"
        req = urllib.request.Request(
            reload_url,
            data=b"",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.urlopen_fn(req, timeout=self.timeout_seconds) as resp:
            status = getattr(resp, "status", 200)
            if status != 200:
                raise RuntimeError(f"Serving reload returned HTTP {status}")
            payload = json.loads(resp.read().decode("utf-8"))
        version = payload.get("model_version")
        if not version:
            raise RuntimeError(f"Serving reload response missing model_version: {payload!r}")
        return str(version)
