"""Publish and read the original CSV bytes used in the drift notebooks."""

import hashlib
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from botocore.exceptions import ClientError

from ingest.minio_storage import create_client, exists
from ingest.pipeline_config import PROJECT_ROOT

REVISION = "ff1a08706a706e08c5d043c08b408719c70d3619"
INPUTS = {
    "notebook_inputs/elec2/electricity.csv": (
        "data/electricity.csv",
        "b65fe68d54c39d4a50d95b3d611b22dbf70cb0fc7a89748bdbd7bf7a10974e80",
    ),
    "notebook_inputs/elec2/electricity-normalized.csv": (
        "notebooks/label_free_detection_prototype/electricity-normalized.csv",
        "2edcdbafd4e402b8d5c59294f6c37c14bac534ac55a18810fb9aa2ca737d8e9f",
    ),
    "notebook_inputs/air_quality/PRSA_Data_Aotizhongxin_20130301-20170228.csv": (
        "notebooks/label_free_detection_prototype/PRSA_Data_Aotizhongxin_20130301-20170228.csv",
        "8f8457efef51dea61dd3c38ebbccd9fa25f5a6ba2a23e90e5b500b25015f4f27",
    ),
}


def _verify(key, data):
    expected = INPUTS[key][1]
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"{key}: checksum mismatch (expected {expected}, got {actual})")
    return data


def read_input(key, client=None) -> bytes:
    """Read and verify a notebook CSV from the raw bucket."""
    if client is None:
        client = create_client()
    with client.get_object(Bucket="raw", Key=key)["Body"] as body:
        return _verify(key, body.read())


def cached_input(key: str, target: Path) -> Path:
    """Return the verified file, publishing complete downloads to the cache atomically."""
    if target.exists():
        _verify(key, target.read_bytes())
    else:
        data = read_input(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as directory:
            staged = Path(directory) / target.name
            staged.write_bytes(data)
            try:
                target.hardlink_to(staged)
            except FileExistsError:
                _verify(key, target.read_bytes())
    return target


def _git_blob(path):
    return subprocess.check_output(["git", "show", f"{REVISION}:{path}"], cwd=PROJECT_ROOT)


def migrate(client) -> list[str]:
    """Create missing objects and verify every remote object against its pinned digest."""
    uploaded = []
    for key, (path, _) in INPUTS.items():
        if not exists(client.head_object, Bucket="raw", Key=key):
            data = _verify(key, _git_blob(path))
            try:
                client.put_object(Bucket="raw", Key=key, Body=data, IfNoneMatch="*")
                uploaded.append(key)
            except ClientError as error:
                if error.response["ResponseMetadata"]["HTTPStatusCode"] != 412:
                    raise
        read_input(key, client)
    return uploaded


if __name__ == "__main__":
    uploaded = migrate(create_client())
    print(f"Uploaded {len(uploaded)} CSV objects; verified {len(INPUTS)} in raw.")
