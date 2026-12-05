# 00 - Setup

One-time preparation before deploying anything: an IAM role for SageMaker, an S3 bucket for model artifacts,
and a quota check so we know which instance types we can actually use.

## Files

| File | What it does |
|---|---|
| `check_quota.py` | Prints the SageMaker quotas used in this project and checks that the SageMaker API answers |
| `create_role.py` | Creates `vqa-sagemaker-execution-role` (trusted by `sagemaker.amazonaws.com`) |
| `create_bucket.py` | Creates the private bucket `vqa-sagemaker-<account>-<region>` |
| `../common/config.py` | Region, role ARN, bucket, model ids, instance types: shared by every part |
| `../cleanup.py` | Deletes endpoints / endpoint configs / models starting with `vqa` |

## Why an execution role?

Our laptop calls the SageMaker API with the IAM user from `aws configure`. But the endpoint itself runs on
machines owned by SageMaker, and **those machines** need permissions too: download `model.tar.gz` from S3,
pull the inference container from ECR, write logs and metrics to CloudWatch. SageMaker gets these
permissions by assuming the execution role we pass in `create_model(ExecutionRoleArn=...)`.

```
aws configure (IAM user) ──create_model / create_endpoint──▶ SageMaker
                                                              │ assumes
                                                              ▼
                                           vqa-sagemaker-execution-role
                                           ├─ AmazonSageMakerFullAccess (ECR, CloudWatch, ...)
                                           └─ vqa-s3-access (our bucket)
```

## Run

From the project root (`sagemaker-vqa/`):

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt

python 00-setup/check_quota.py    # read-only
python 00-setup/create_role.py    # safe to run again
python 00-setup/create_bucket.py  # safe to run again
python cleanup.py --dry-run       # should list nothing yet
```

Expected quota output (us-east-1, checked on 2026-11-15):

```
ml.m5.xlarge for endpoint usage                                  16  real-time / async (CPU)
ml.g5.xlarge for endpoint usage                                   1  GPU, blue fleet
ml.g6.xlarge for endpoint usage                                   1  GPU, green fleet
ml.g4dn.xlarge for endpoint usage                                 0  not used if 0  <-- 0
Total concurrency, serverless endpoints                          10  serverless
ml.m5.xlarge for transform job usage                              0  batch transform (postponed)  <-- 0
```

## Notes

- Every setting can be overridden with an environment variable (`VQA_REGION`, `VQA_BUCKET`, `VQA_ROLE_ARN`, ...).
- The SageMaker Python SDK is pinned to v2 (`sagemaker<3`). v3 is a rewrite that drops classes such as
  `HuggingFaceModel` that the following parts use.
- `cleanup.py` keeps the bucket and the role: they cost nothing (or cents for S3 storage).
