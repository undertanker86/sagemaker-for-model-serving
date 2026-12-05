"""Create the project S3 bucket (private, encrypted by default).

Run from the project root:  python 00-setup/create_bucket.py
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.config import BUCKET, REGION, S3_ROOT  # noqa: E402
from common.utils import client  # noqa: E402


def main():
    s3 = client("s3")

    try:
        if REGION == "us-east-1":
            # us-east-1 is the default location and rejects a LocationConstraint.
            s3.create_bucket(Bucket=BUCKET)
        else:
            s3.create_bucket(
                Bucket=BUCKET, CreateBucketConfiguration={"LocationConstraint": REGION}
            )
        print(f"Created bucket {BUCKET} in {REGION}")
    except s3.exceptions.BucketAlreadyOwnedByYou:
        print(f"Bucket {BUCKET} already exists (owned by you), reusing it")

    # New buckets already block public access; set it explicitly so the intent is visible.
    s3.put_public_access_block(
        Bucket=BUCKET,
        PublicAccessBlockConfiguration={
            "BlockPublicAcls": True,
            "IgnorePublicAcls": True,
            "BlockPublicPolicy": True,
            "RestrictPublicBuckets": True,
        },
    )
    print(f"Project root: {S3_ROOT}/")


if __name__ == "__main__":
    main()
