# VQA Model Serving on Amazon SageMaker

This project takes a Visual Question Answering (VQA) model and serves it with Amazon SageMaker AI. The model
receives an image and a question and returns a short answer, for example "How many cats are there?" → "2".

It continues [vqa-deployment-in-production](../vqa-deployment-in-production/README.md). That repo serves the same
models ourselves with FastAPI and Docker. Here SageMaker runs the servers, and each part covers one task:

1. Deploy a model to a managed endpoint.
2. Manage versions and roll out new ones.
3. Pick an inference mode per workload.
4. Monitor the endpoint and scale it.

Every part was run on a real AWS account. Each part's README shows the commands and the measured results.

The code is kept close to the FastAPI repo's style: short, flat Python scripts that read top to bottom, one script
per step, and no framework of our own.

## Architecture

```
                         ┌──────────────── AWS (us-east-1) ─────────────────────────────┐
 laptop / app            │                                                              │
 ───────────             │  S3: model.tar.gz (weights + code/inference.py)              │
 boto3 invoke_endpoint ──┼─▶ SageMaker endpoint ──▶ instance(s) running the Hugging     │
 (signed with IAM keys)  │      │                    Face inference container (from ECR)│
                         │      │                                                       │
 FastAPI gateway ────────┼──────┘                   Model Registry: v1 ViLT, v2 BLIP    │
 (optional, part 01)     │  CloudWatch: metrics, logs, alarms, auto scaling             │
                         └──────────────────────────────────────────────────────────────┘
```

- **Model**: what to run, made of a container image, a model artifact on S3 and an IAM role.
- **EndpointConfig**: how to run it: instance type and count, serverless memory, or async settings.
- **Endpoint**: the HTTPS entry point. Requests must be signed with AWS credentials (SigV4); there is no public URL.

The model and its code stay the same in every part. What changes between parts is mostly the EndpointConfig and how
the client sends requests.

## Models

| Version | Model | Size | Role |
|---|---|---|---|
| v1 | [`dandelin/vilt-b32-finetuned-vqa`](https://huggingface.co/dandelin/vilt-b32-finetuned-vqa) | ~470 MB | fast on CPU (~0.4 s on `ml.m5.xlarge`); real-time, serverless, load tests |
| v2 | [`Salesforce/blip-vqa-capfilt-large`](https://huggingface.co/Salesforce/blip-vqa-capfilt-large) | ~1.5 GB | more accurate on yes/no questions, ~4× slower on CPU; registry, canary, async |

Both run in the Hugging Face PyTorch inference container (transformers 4.51.3, PyTorch 2.6.0, Python 3.12) with a
custom `inference.py`. The handler functions are `model_fn`, `input_fn`, `predict_fn` and `output_fn`.

Request body (JSON):

```json
{"image": "<base64 of a JPEG/PNG>", "question": "How many cats are there?"}
```

Response:

```json
{"answer": "2", "score": 0.94, "latency_ms": 412.3, "model": "v1-vilt"}
```

## Parts

| Part | Topic | Main result |
|---|---|---|
| [00-setup](00-setup/README.md) | IAM execution role, S3 bucket, quota check | which instance types the account can actually use |
| [01-deploy-endpoint](01-deploy-endpoint/README.md) | `inference.py`, `model.tar.gz`, real-time endpoint (boto3 and SDK), FastAPI gateway in front of it | ~0.45 s model time, ~1 s from Vietnam; the original FastAPI client works unchanged through the gateway |
| [02-versioning](02-versioning/README.md) | Model Registry, evaluation of v1 vs v2, approval, blue/green canary, manual and automatic rollback | v2 more accurate on yes/no (0.997 vs 0.940) but 4× slower; canary in 9.6 min, auto rollback on a latency alarm, 0 failed requests |
| [03-inference-workloads](03-inference-workloads/README.md) | real-time, serverless, asynchronous; how to choose | serverless: 0 USD when idle, but 7-25 s cold starts; async: client returns in 0.4 s, scales to 0 instances |
| [04-monitoring](04-monitoring/README.md) | Locust load tests, CloudWatch metrics and logs, auto scaling before/after | one `ml.m5.xlarge` saturates at ~5.2 req/s; with auto scaling P95 drops from 3.7 s to 1.6 s; scaling on concurrent requests reaches 4 instances in 4 min instead of 18 |

Not done yet:

- **Batch Transform**: the account quota for transform jobs is 0. `inference.py` already accepts a list of items,
  so a batch job could reuse the same artifact without code changes.
- **GPU deployment** (`ml.g5.xlarge`): planned as an optional comparison, not done yet.

## Prerequisites

- An AWS account with the AWS CLI configured (`aws configure`). The IAM user needs to create IAM roles, S3
  buckets, SageMaker resources, CloudWatch alarms and Application Auto Scaling policies.
- Python 3.12 or newer.
- SageMaker quotas in the region: at least 2 × `ml.m5.xlarge` for endpoint usage (part 02 uses 2 instances, part 04
  up to 4). Serverless endpoints use the default quotas. `00-setup/check_quota.py` prints what you have.
- About 3 GB of free disk space for the downloaded model weights.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt   # for the local handler test, CPU-only torch is enough (see the file)

python 00-setup/check_quota.py
python 00-setup/create_role.py
python 00-setup/create_bucket.py
```

Then follow the parts in order. Part 01 creates the v1 artifact on S3, and the later parts reuse it. Run every script from
this folder (`sagemaker-vqa/`).

Configuration lives in [common/config.py](common/config.py): region, role, bucket, model ids, endpoint names and
instance types. Every value can be overridden with an environment variable:

| Variable | Default |
|---|---|
| `VQA_REGION` | `us-east-1` |
| `VQA_ROLE_NAME` / `VQA_ROLE_ARN` | `vqa-sagemaker-execution-role` |
| `VQA_BUCKET` | `vqa-sagemaker-<account>-<region>` |

## Cost and cleanup

A real-time or async endpoint is **billed per hour while it exists, even with no traffic**. An `ml.m5.xlarge`
costs about 0.23 USD/hour. After every session:

```bash
python cleanup.py --dry-run   # list what would be deleted
python cleanup.py             # delete endpoints, endpoint configs, models, alarms and auto scaling with prefix "vqa"
```

`cleanup.py` does not touch S3 objects, the Model Registry or the IAM role. Those cost nothing, or close to
nothing, and later parts reuse them.

Approximate cost of each part as it was run: 01 and 03 less than 0.5 USD each, 02 about 1 USD (2 instances during
canary and rollback), 04 about 0.5-1 USD (up to 4 instances during load tests).

## Project structure

```
sagemaker-vqa/
├── common/
│   ├── config.py              # region, role, bucket, models, endpoint names, instance types
│   └── utils.py               # boto3 clients with timeouts, request payload, wait for endpoint
├── 00-setup/                  # create_role.py, create_bucket.py, check_quota.py
├── 01-deploy-endpoint/
│   ├── code/inference.py      # ViLT handlers (v1)
│   ├── download_model.py, test_handlers_local.py, package_model.py
│   ├── deploy_boto3.py, deploy_sdk.py, invoke.py
│   └── gateway/               # FastAPI app forwarding POST /v1/vqa/predict to the endpoint
├── 02-versioning/
│   ├── code_blip/inference.py # BLIP handlers (v2)
│   ├── prepare_eval_set.py, evaluate_versions.py
│   ├── register_models.py, approve.py, registry.py
│   └── deploy_from_registry.py, traffic.py
├── 03-inference-workloads/    # serverless.py, compare_modes.py, async_deploy.py, async_invoke.py, async_autoscale.py
├── 04-monitoring/             # locustfile_sagemaker.py, run_load_test.py, cloudwatch_metrics.py,
│                              # logs_errors.py, autoscaling.py, compare_scaling.py
├── samples/                   # test images
├── cleanup.py
└── requirements.txt
```

Model weights, `model.tar.gz` files and run outputs are written to `artifacts/` and `results/` folders. Git
ignores those folders (see `.gitignore`).

## Notes

- The SageMaker Python SDK is pinned to v2 (`sagemaker>=2.232,<3`). Most scripts call boto3 directly so every API
  call is visible; the SDK is used for image URIs and one alternative deploy script.
- The Hugging Face container turns every exception in `inference.py` into an HTTP 400 (`ModelError`), so
  `Invocation5XXErrors` stays at 0 even when the code crashes. Watch 4XX errors and latency instead.
- `output_fn` must return only the response body. A returned tuple is JSON-encoded as a list.
- Some account limits are not listed in Service Quotas. Example: serverless memory per endpoint is 3072 MB on
  this account, and that limit only appears in the `CreateEndpoint` error message.
