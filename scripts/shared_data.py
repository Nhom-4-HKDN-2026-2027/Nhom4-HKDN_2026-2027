"""Push/pull files with the team's shared S3 storage (Cloudflare R2).

python scripts/shared_data.py push <file> <key>
python scripts/shared_data.py pull <key> <file>
python scripts/shared_data.py list [prefix]
"""

import os
import sys
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

NOT_FOUND_CODES = {"404", "NoSuchKey", "NotFound"}


def create_s3_client():
    """Create a Cloudflare R2-compatible boto3 S3 client from SHARED_S3_* env vars."""
    return boto3.client(
        "s3",
        endpoint_url=os.environ["SHARED_S3_ENDPOINT"],
        aws_access_key_id=os.environ["SHARED_S3_ACCESS_KEY"],
        aws_secret_access_key=os.environ["SHARED_S3_SECRET_KEY"],
        region_name=os.getenv("SHARED_S3_REGION", "auto"),
        # Some non-AWS S3 storage does not support boto3's newer default checksums.
        config=Config(
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
        ),
    )


def object_exists(s3_client, bucket: str, key: str) -> bool:
    """Return True if key already exists in bucket; raise on unexpected S3 errors."""
    try:
        s3_client.head_object(Bucket=bucket, Key=key)
        return True
    except ClientError as exc:
        code = str(exc.response.get("Error", {}).get("Code", ""))
        status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        if code in NOT_FOUND_CODES or status == 404:
            return False
        raise


def run_cli(argv: list[str], s3_client=None, bucket: str | None = None) -> None:
    """Execute push/pull/list CLI command against the shared S3 bucket."""
    if argv and argv[0] in {"push", "pull", "list"}:
        bucket = bucket or os.environ["SHARED_S3_BUCKET"]
        s3_client = s3_client or create_s3_client()

    match argv:
        case ["push", file, key]:
            if object_exists(s3_client, bucket, key):
                sys.exit(
                    f"Error: s3://{bucket}/{key} already exists; upload a new version instead."
                )
            s3_client.upload_file(file, bucket, key)
        case ["pull", key, file]:
            Path(file).parent.mkdir(parents=True, exist_ok=True)
            s3_client.download_file(bucket, key, file)
        case ["list", *prefix]:
            pages = s3_client.get_paginator("list_objects_v2").paginate(
                Bucket=bucket, Prefix=prefix[0] if prefix else ""
            )
            for page in pages:
                for obj in page.get("Contents", []):
                    print(obj["Size"], obj["Key"])
        case _:
            sys.exit(__doc__)


if __name__ == "__main__":
    run_cli(sys.argv[1:])
