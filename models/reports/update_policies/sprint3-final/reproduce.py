"""Verify or reproduce metrics from this immutable evaluation export; never fit a model.

verify/metrics: python reproduce.py verify --root <evaluation-or-quarter>
pull: load private SHARED_S3_* environment; supply the root SHA256SUMS digest from handoff.
Canonical PR86 rejects Error-threshold until its owner integrates the fifth policy.
"""

import argparse
import hashlib
import json
import math
import os
import sys
import zipfile
from datetime import timedelta
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import jsonschema
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.update_policies.policies import (  # noqa: E402
    CooldownGuard,
    ErrorThresholdPolicy,
    PolicyDecision,
)


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def target(root, relative):
    rel = Path(relative)
    if rel.is_absolute() or ".." in rel.parts or "\\" in relative:
        raise ValueError("Unsafe package path")
    path = root / rel
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Package path escapes destination")
    return path


def checksum_records(payload):
    records = []
    for line in payload.decode("utf-8").splitlines():
        digest, relative = line.split("  ", 1)
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Invalid SHA256 entry")
        records.append((digest, relative))
    if len({p for _, p in records}) != len(records):
        raise ValueError("Duplicate checksum path")
    return records


def verify(root):
    manifest = root / "SHA256SUMS"
    records = checksum_records(manifest.read_bytes())
    expected = {r for _, r in records} | {"SHA256SUMS"}
    actual = {f.relative_to(root).as_posix() for f in root.rglob("*") if f.is_file()}
    if actual != expected:
        raise ValueError("Local inventory differs from SHA256SUMS")
    for digest, relative in records:
        if sha(target(root, relative).read_bytes()) != digest:
            raise ValueError("Checksum mismatch: " + relative)
    return len(actual)


def metrics(root):
    import numpy as np
    import pandas as pd

    quarters = sorted(p for p in root.iterdir() if p.is_dir() and (p / "handoff_quyen").exists())
    if not quarters and (root / "handoff_quyen").is_dir():
        quarters = [root]
    if not quarters:
        raise ValueError("No quarterly handoff package")
    totals = [0, 0, 0, 0]
    for quarter in quarters:
        folder = quarter / "handoff_quyen"
        p = pd.read_csv(folder / "predictions.csv", float_precision="round_trip")
        r = pd.read_csv(folder / "runs.csv", float_precision="round_trip")
        m = json.loads((folder / "run_metadata.json").read_text())
        if len(r) != 15 or p.duplicated(["run_id", "prediction_id"]).any():
            raise ValueError("Invalid fifteen-run matrix")
        expected = {(policy, delay, 42) for policy in m["policies"] for delay in [0, 24, 72]}
        if (
            set(zip(r.policy, r.label_delay_hours, r.seed)) != expected
            or r.run_id.duplicated().any()
        ):
            raise ValueError("Policy/delay/seed matrix mismatch")
        if not (r.retrain_count == r.accepted_count + r.rejected_count + r.failed_count).all():
            raise ValueError("Attempt accounting mismatch")
        if set(p.run_id) != set(r.run_id) or p.policy.nunique() != 5:
            raise ValueError("Run/policy inventory mismatch")
        sets = [set(g.prediction_id) for _, g in p.groupby("run_id")]
        common = set.intersection(*sets)
        digest = sha("".join(i + "\n" for i in sorted(common)).encode("utf-8"))
        if any(s != common for s in sets) or digest != m["common_prediction_ids_sha256"]:
            raise ValueError("Common population mismatch")
        forecast = pd.to_datetime(p.forecast_time, utc=True)
        available = pd.to_datetime(p.label_available_time, utc=True)
        if not (
            forecast + pd.Timedelta(hours=1) < pd.Timestamp(m["target_cutoff_exclusive"])
        ).all():
            raise ValueError("Target cutoff violation")
        if not (available == forecast + pd.to_timedelta(p.label_delay_hours + 1, unit="h")).all():
            raise ValueError("Delayed label mismatch")
        ref = None
        for run_id, g in p.groupby("run_id"):
            truth = g.sort_values("prediction_id")[
                ["prediction_id", "y_true", "y_pred_persistence"]
            ].reset_index(drop=True)
            if ref is None:
                ref = truth
            else:
                pd.testing.assert_frame_equal(ref, truth, check_exact=True)
            if not np.isfinite(g[["y_true", "y_pred", "y_pred_persistence"]]).all().all():
                raise ValueError("Nonfinite mandatory predictions")
            measured = next(x for x in m["runs"] if x["run_id"] == run_id)
            for name, values in [("", g.y_pred), ("persistence_", g.y_pred_persistence)]:
                error = g.y_true - values
                for metric, value in [
                    ("mae", abs(error).mean()),
                    ("rmse", np.sqrt((error**2).mean())),
                ]:
                    if not math.isclose(
                        value, measured[name + metric], rel_tol=1e-12, abs_tol=1e-12
                    ):
                        raise ValueError("Metric mismatch")
        for i, col in enumerate(
            ["retrain_count", "accepted_count", "rejected_count", "failed_count"]
        ):
            totals[i] += int(r[col].sum())
    return {
        "quarters": len(quarters),
        "runs": 15 * len(quarters),
        "attempts_accepted_rejected_failed": totals,
        "model_fits": 0,
        "scope": "artifact/metric reproduction;NOT full training reproduction",
    }


def pull(args):
    import os

    import boto3
    from botocore.config import Config

    if args.destination is None or args.prefix is None or args.manifest_sha256 is None:
        raise ValueError("pull requires destination, prefix and manifest-sha256")
    if not args.prefix.startswith("reports/update_policies/"):
        raise ValueError("Unexpected shared-storage prefix")
    if os.environ["SHARED_S3_BUCKET"] != "nhom4-data":
        raise ValueError("Unexpected bucket")
    client = boto3.client(
        "s3",
        endpoint_url=os.environ["SHARED_S3_ENDPOINT"],
        aws_access_key_id=os.environ["SHARED_S3_ACCESS_KEY"],
        aws_secret_access_key=os.environ["SHARED_S3_SECRET_KEY"],
        region_name=os.environ.get("SHARED_S3_REGION", "auto"),
        config=Config(
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
        ),
    )
    prefix = args.prefix.rstrip("/") + "/"

    def get(relative):
        with client.get_object(Bucket="nhom4-data", Key=prefix + relative)["Body"] as body:
            return body.read()

    payload = get("SHA256SUMS")
    if sha(payload) != args.manifest_sha256:
        raise ValueError("Root manifest checksum mismatch")
    args.destination.mkdir(parents=True, exist_ok=False)
    records = [(args.manifest_sha256, "SHA256SUMS")] + checksum_records(payload)
    for digest, relative in records:
        data = payload if relative == "SHA256SUMS" else get(relative)
        if sha(data) != digest:
            raise ValueError("Remote checksum mismatch: " + relative)
        file = target(args.destination, relative)
        file.parent.mkdir(parents=True, exist_ok=True)
        with file.open("xb") as output:
            output.write(data)
    return {"files_restored": verify(args.destination), **metrics(args.destination)}


# Research controls are relocated verbatim from the archived runners, never executed as training.


CUTOFF = pd.Timestamp("2016-03-29T00:00:00Z")
COUNTS = {"q2": 24319, "q3": 24629, "q4": 25158}
ZIP_SHA = "c9a21044a5b0ac615ebfb76937cf384b3cd8fe105c2f3c4e2509d1e7aacf29c5"


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def target_path(root, relative):
    key = PurePosixPath(relative)
    if key.is_absolute() or ".." in key.parts or "\\" in relative:
        raise ValueError("Unsafe artifact path")
    root = root.resolve()
    target = root.joinpath(*key.parts)
    if not target.resolve().is_relative_to(root):
        raise ValueError("Artifact escapes recovery root")
    return target


def verified(payload, record):
    if len(payload) != record["bytes"] or digest(payload) != record["sha256"]:
        raise ValueError(f"Checksum mismatch: {record['path']}")
    return payload


def restore_bytes(root, record, payload):
    payload = verified(payload, record)
    path = target_path(root, record["path"])
    if path.exists():
        verified(path.read_bytes(), record)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also protects an object created after the existence check.
    with path.open("xb") as output:
        output.write(payload)


def cloud_client():
    import boto3
    from botocore.config import Config
    from dotenv import load_dotenv

    load_dotenv(override=False)
    required = (
        "SHARED_S3_ENDPOINT",
        "SHARED_S3_BUCKET",
        "SHARED_S3_ACCESS_KEY",
        "SHARED_S3_SECRET_KEY",
    )
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        raise ValueError("Missing private configuration: " + ", ".join(missing))
    if os.environ["SHARED_S3_BUCKET"] != "nhom4-data":
        raise ValueError("Unexpected shared bucket")
    return boto3.client(
        "s3",
        endpoint_url=os.environ["SHARED_S3_ENDPOINT"],
        aws_access_key_id=os.environ["SHARED_S3_ACCESS_KEY"],
        aws_secret_access_key=os.environ["SHARED_S3_SECRET_KEY"],
        region_name=os.environ.get("SHARED_S3_REGION", "auto"),
        config=Config(
            connect_timeout=10,
            read_timeout=60,
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
        ),
    )


def read_cloud(client, record):
    with client.get_object(Bucket="nhom4-data", Key=record["object_key"])["Body"] as body:
        return verified(body.read(), record)


def migrate_one(client, root, record):
    from botocore.exceptions import ClientError

    payload = verified(target_path(root, record["path"]).read_bytes(), record)
    try:
        client.head_object(Bucket="nhom4-data", Key=record["object_key"])
    except ClientError as error:
        if error.response["Error"]["Code"] not in {"404", "NoSuchKey", "NotFound"}:
            raise
        # Main shared_data.py lacks no-overwrite; conditional PUT closes the HEAD/PUT race.
        client.put_object(
            Bucket="nhom4-data", Key=record["object_key"], Body=payload, IfNoneMatch="*"
        )
    read_cloud(client, record)


def ids_sha(samples):
    return sha(json.dumps([s.sample_id for s in samples], separators=(",", ":")).encode())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + "\n")


def cohort(records):
    return tuple(p for p in records if p.forecast_at + timedelta(hours=1) < CUTOFF)


pilot = SimpleNamespace(sha=sha, write_json=write_json)


def load_events(archive, output):
    assert pilot.sha(archive.read_bytes()) == ZIP_SHA
    with zipfile.ZipFile(archive) as package:
        assert set(package.namelist()) == {
            "drift_events_beijing.json",
            "drift_event.schema.json",
            "run_metadata.json",
            "SHA256SUMS",
        }
        assert package.testzip() is None
        folder = output / "owner-zip"
        folder.mkdir()
        for name in package.namelist():
            (folder / name).write_bytes(package.read(name))
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        name = name.strip().lstrip("*")
        assert name in {"drift_events_beijing.json", "drift_event.schema.json", "run_metadata.json"}
        assert pilot.sha((folder / name).read_bytes()) == expected
    metadata = json.loads((folder / "run_metadata.json").read_text())
    assert (
        metadata["original_input_sha256"]
        == "8f8457efef51dea61dd3c38ebbccd9fa25f5a6ba2a23e90e5b500b25015f4f27"
    )
    assert metadata["q1_prefix_comparison"]["drift_decisions_equal"]
    assert not metadata["leading_backfilled_rows"]
    events = json.loads((folder / "drift_events_beijing.json").read_text())
    schema = json.loads((folder / "drift_event.schema.json").read_text())
    for event in events:
        jsonschema.validate(event, schema)
        for block, field in [
            (event["window"], "start_time"),
            (event["window"], "end_time"),
            (event["detected_at"], "time"),
        ]:
            block[field] = (
                pd.Timestamp(block[field])
                .tz_localize("Asia/Shanghai")
                .tz_convert("UTC")
                .isoformat()
            )
        jsonschema.validate(event, schema)
    assert len(events) == len({e["event_id"] for e in events}) == 5
    assert sum(e["retrain"]["trigger"] for e in events) == 1
    pilot.write_json(output / "events_utc.json", events)
    return events


full = SimpleNamespace(load_events=load_events)


def events_for_window(events, start, end):
    return [e for e in events if start <= pd.Timestamp(e["detected_at"]["time"]) < end]


class SupplementaryErrorThresholdPolicy(ErrorThresholdPolicy):
    """Reuse threshold/re-arm behavior and the existing simulation-clock guard."""

    def __init__(self, reference_error):
        super().__init__(reference_error, 100, 0.20, 720)
        self.cooldown = CooldownGuard(24)

    def should_update(self, context):
        decision = super().should_update(context)
        if decision.should_retrain and not self.cooldown.allows(
            context.timestamp, self.state.last_attempt_at
        ):
            return PolicyDecision(False, "supplementary_cooldown")
        return decision


def restore_historical(destination):
    """Restore verified historical runners/dependencies outside the official package; never train."""
    if destination.resolve().is_relative_to(ROOT):
        raise ValueError("Historical restoration must stay outside this repository")
    metadata = json.loads(Path(__file__).with_name("run_metadata.json").read_text())
    records = metadata["historical_recovery"]["files"]
    client = cloud_client()
    for record in records:
        payload = (
            target_path(ROOT, record["path"]).read_bytes()
            if record.get("recovery_source") == "git"
            else read_cloud(client, record)
        )
        restore_bytes(destination, record, payload)
    return {"historical_files_restored": len(records), "model_fits": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify", "metrics", "pull", "restore-historical"])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--prefix")
    parser.add_argument("--manifest-sha256")
    args = parser.parse_args()
    if args.action == "pull":
        if not all([args.destination, args.prefix, args.manifest_sha256]):
            parser.error("pull requires destination, prefix and manifest-sha256")
        result = pull(args)
    elif args.action == "restore-historical":
        if args.destination is None:
            parser.error("restore-historical requires destination")
        result = restore_historical(args.destination)
    else:
        result = {"verified_files": verify(args.root)}
        if args.action == "metrics":
            result.update(metrics(args.root))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
