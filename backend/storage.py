
import os
from functools import lru_cache

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError


@lru_cache(maxsize=1)
def get_s3_client():
    """Create a cached S3-compatible Backblaze client."""


    required = [
        "B2_KEY_ID",
        "B2_APPLICATION_KEY",
        "B2_BUCKET_NAME",
        "B2_ENDPOINT_URL",
        "B2_REGION",
    ]


    missing = [key for key in required if not os.getenv(key)]

    if missing:
        raise RuntimeError(
            f"Missing Backblaze environment variables: {missing}"
        )

    return boto3.client(
        "s3",
        endpoint_url=os.environ["B2_ENDPOINT_URL"],
        aws_access_key_id=os.environ["B2_KEY_ID"],
        aws_secret_access_key=os.environ["B2_APPLICATION_KEY"],
        region_name=os.environ["B2_REGION"],
        config=Config(
            signature_version="s3v4",
            retries={"max_attempts": 3, "mode": "standard"},
        ),
    )


def upload_file(local_path, object_key):
    """Upload a local file to the private B2 bucket."""

    client = get_s3_client()

    client.upload_file(
        str(local_path),
        os.environ["B2_BUCKET_NAME"],
        object_key,
    )

    return object_key


def download_file(object_key, local_path):
    """Download an MRI file or processing result from B2."""

    client = get_s3_client()

    os.makedirs(os.path.dirname(str(local_path)), exist_ok=True)

    client.download_file(
        os.environ["B2_BUCKET_NAME"],
        object_key,
        str(local_path),
    )

    return local_path


def object_exists(object_key):
    """Check whether an object exists in B2."""

    client = get_s3_client()

    try:
        client.head_object(
            Bucket=os.environ["B2_BUCKET_NAME"],
            Key=object_key,
        )
        return True

    except ClientError as exc:
        status = exc.response.get("ResponseMetadata", {}).get(
            "HTTPStatusCode"
        )

        if status == 404:
            return False

        raise
