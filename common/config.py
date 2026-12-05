"""Shared settings for every part. Change values here, not in each script.

Every name can be overridden with an environment variable, e.g. VQA_REGION=us-west-2.
"""
import os

import boto3

# We pin the SageMaker SDK to v2 on purpose (see requirements.txt); hide its "migrate to v3" notice.
os.environ.setdefault("SAGEMAKER_SUPPRESS_V2_WARNING", "1")

# Always set the region explicitly: the CLI default on this machine may differ.
REGION = os.environ.get("VQA_REGION", "us-east-1")
SESSION = boto3.Session(region_name=REGION)

# One STS call at import time: the account id is part of the role ARN and bucket name.
ACCOUNT_ID = SESSION.client("sts").get_caller_identity()["Account"]

# IAM execution role that SageMaker assumes to read S3, pull images and write logs.
ROLE_NAME = os.environ.get("VQA_ROLE_NAME", "vqa-sagemaker-execution-role")
ROLE_ARN = os.environ.get("VQA_ROLE_ARN", f"arn:aws:iam::{ACCOUNT_ID}:role/{ROLE_NAME}")

# S3 bucket for model.tar.gz, async inputs/outputs, and results.
# Keep "sagemaker" in the name: AmazonSageMakerFullAccess already grants access to such buckets.
BUCKET = os.environ.get("VQA_BUCKET", f"vqa-sagemaker-{ACCOUNT_ID}-{REGION}")
PREFIX = "vqa"  # S3 key prefix, and prefix of every SageMaker resource we create

# Models (same as the FastAPI repo)
VILT_HF_ID = "dandelin/vilt-b32-finetuned-vqa"
BLIP_HF_ID = "Salesforce/blip-vqa-capfilt-large"

# Hugging Face Deep Learning Container (DLC) used for inference.
# Newest combo known to sagemaker SDK 2.257; install the same transformers/torch locally.
HF_TRANSFORMERS_VERSION = "4.51.3"
HF_PYTORCH_VERSION = "2.6.0"
HF_PY_VERSION = "py312"

# Endpoint names
ENDPOINT_RT = f"{PREFIX}-vilt-rt"       # part 01, boto3 deploy
ENDPOINT_RT_SDK = f"{PREFIX}-vilt-sdk"  # part 01, SageMaker SDK deploy
ENDPOINT_PROD = f"{PREFIX}-prod"        # part 02, deployed from the Model Registry
ENDPOINT_ASYNC = f"{PREFIX}-blip-async" # part 03, asynchronous inference (BLIP)
ENDPOINT_SERVERLESS = f"{PREFIX}-vilt-serverless"  # part 03, serverless inference (ViLT)

# Model Registry
MODEL_PACKAGE_GROUP = f"{PREFIX}-models"

# Instance types (see quota check in 00-setup/check_quota.py)
CPU_INSTANCE = "ml.m5.xlarge"
GPU_INSTANCE = "ml.g5.xlarge"
GPU_INSTANCE_ALT = "ml.g6.xlarge"  # green fleet for GPU blue/green

# S3 locations
S3_ROOT = f"s3://{BUCKET}/{PREFIX}"
S3_MODELS = f"{S3_ROOT}/models"


def s3_model_uri(name: str, version: str) -> str:
    """e.g. s3_model_uri('vilt', 'v1') -> s3://.../vqa/models/vilt/v1/model.tar.gz"""
    return f"{S3_MODELS}/{name}/{version}/model.tar.gz"
