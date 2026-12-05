"""Create the IAM execution role that SageMaker assumes when it runs our model.

Run from the project root:  python 00-setup/create_role.py
Safe to run again: existing role/policies are reused.
"""
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.config import BUCKET, ROLE_NAME  # noqa: E402
from common.utils import client  # noqa: E402

# Who may assume the role: the SageMaker service itself.
TRUST_POLICY = {
    "Version": "2012-10-17",
    "Statement": [
        {
            "Effect": "Allow",
            "Principal": {"Service": "sagemaker.amazonaws.com"},
            "Action": "sts:AssumeRole",
        }
    ],
}

# Managed policy: endpoints, models, CloudWatch logs/metrics, ECR pull, etc.
MANAGED_POLICY = "arn:aws:iam::aws:policy/AmazonSageMakerFullAccess"

# Explicit access to our project bucket (model.tar.gz, async in/out).
S3_POLICY_NAME = "vqa-s3-access"
S3_POLICY = {
    "Version": "2012-10-17",
    "Statement": [
        {
            "Effect": "Allow",
            "Action": ["s3:ListBucket"],
            "Resource": f"arn:aws:s3:::{BUCKET}",
        },
        {
            "Effect": "Allow",
            "Action": ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"],
            "Resource": f"arn:aws:s3:::{BUCKET}/*",
        },
    ],
}


def main():
    iam = client("iam")

    try:
        role = iam.create_role(
            RoleName=ROLE_NAME,
            AssumeRolePolicyDocument=json.dumps(TRUST_POLICY),
            Description="Execution role for the VQA SageMaker serving project",
        )["Role"]
        print(f"Created role {ROLE_NAME}")
    except iam.exceptions.EntityAlreadyExistsException:
        role = iam.get_role(RoleName=ROLE_NAME)["Role"]
        print(f"Role {ROLE_NAME} already exists, reusing it")

    iam.attach_role_policy(RoleName=ROLE_NAME, PolicyArn=MANAGED_POLICY)
    iam.put_role_policy(
        RoleName=ROLE_NAME, PolicyName=S3_POLICY_NAME, PolicyDocument=json.dumps(S3_POLICY)
    )
    iam.get_waiter("role_exists").wait(RoleName=ROLE_NAME)

    print("Attached policies:")
    for p in iam.list_attached_role_policies(RoleName=ROLE_NAME)["AttachedPolicies"]:
        print(f"  managed: {p['PolicyName']}")
    for name in iam.list_role_policies(RoleName=ROLE_NAME)["PolicyNames"]:
        print(f"  inline : {name}")
    print(f"\nROLE_ARN = {role['Arn']}")
    print("common/config.py builds this ARN automatically; nothing to paste.")


if __name__ == "__main__":
    main()
