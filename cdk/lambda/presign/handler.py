"""Generate a presigned GET URL for an S3 object."""

import os
from datetime import datetime, timedelta, timezone

import boto3

BUCKET = os.environ["RESULTS_BUCKET"]
EXPIRATION = int(os.environ.get("PRESIGN_EXPIRATION_SECONDS", "604800"))
REGION = os.environ.get("AWS_REGION", "us-east-1")

# Create S3 client in the correct region for signature compatibility
s3 = boto3.client("s3", region_name=REGION)


def handler(event, context):
    key = event["key"]
    url = s3.generate_presigned_url(
        "get_object",
        Params={"Bucket": BUCKET, "Key": key},
        ExpiresIn=EXPIRATION,
    )
    expires_at = datetime.now(timezone.utc) + timedelta(seconds=EXPIRATION)
    return {
        "url": url,
        "s3Uri": f"s3://{BUCKET}/{key}",
        "expiresAtIso": expires_at.isoformat(),
    }
