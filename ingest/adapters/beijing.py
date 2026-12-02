"""Read the Beijing manifest and its checksummed observation partitions from MinIO."""

import hashlib
import json
from io import BytesIO
from pathlib import PurePosixPath

import pandas as pd

from ingest.feature_contract import FEATURE_COLUMNS, select_window
from ingest.minio_storage import create_client


def read_observations(settings, *, start_utc, end_utc) -> pd.DataFrame:
    bucket, prefix = settings["bucket"], settings["prefix"]
    client = create_client()

    def read_object(path):
        with client.get_object(Bucket=bucket, Key=f"{prefix}/{path}")["Body"] as body:
            return body.read()

    manifest = json.loads(read_object("manifest.json"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("sha256_checksum"), dict):
        raise ValueError(
            "Beijing manifest needs a sha256_checksum mapping of Parquet paths to digests"
        )
    parts = []
    for path, checksum in manifest["sha256_checksum"].items():
        key = PurePosixPath(path)
        if key.is_absolute() or ".." in key.parts or key.suffix != ".parquet":
            raise ValueError(f"Invalid manifest Parquet path: {path}")
        if start_utc is not None and key.parts[0].startswith("year="):
            year = int(key.parts[0].removeprefix("year="))
            last_year = (end_utc - pd.Timedelta(hours=1)).year
            if not start_utc.year <= year <= last_year:
                continue
        payload = read_object(path)
        if hashlib.sha256(payload).hexdigest() != checksum:
            raise ValueError(f"Checksum mismatch for {prefix}/{path}")
        frame = pd.read_parquet(BytesIO(payload), columns=FEATURE_COLUMNS)
        parts.append(select_window(frame, start_utc, end_utc))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=FEATURE_COLUMNS)
