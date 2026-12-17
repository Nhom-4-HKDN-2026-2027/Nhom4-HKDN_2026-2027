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

BUCKET = os.environ["SHARED_S3_BUCKET"]
s3 = boto3.client(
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

match sys.argv[1:]:
    case ["push", file, key]:
        s3.upload_file(file, BUCKET, key)
    case ["pull", key, file]:
        Path(file).parent.mkdir(parents=True, exist_ok=True)
        s3.download_file(BUCKET, key, file)
    case ["list", *prefix]:
        pages = s3.get_paginator("list_objects_v2").paginate(
            Bucket=BUCKET, Prefix=prefix[0] if prefix else ""
        )
        for page in pages:
            for obj in page.get("Contents", []):
                print(obj["Size"], obj["Key"])
    case _:
        sys.exit(__doc__)
