"""Register model versions in the SageMaker Model Registry, with their evaluation results attached.

Each version = container image + model.tar.gz on S3 + metadata + metrics (eval_<version>.json on S3).
New packages start as PendingManualApproval: nothing can be deployed from the registry until approve.py.

Run from the project root (after packaging both versions and evaluate_versions.py):
    python 02-versioning/register_models.py              # v1 and v2
    python 02-versioning/register_models.py --versions v2
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.config import (  # noqa: E402
    BUCKET, HF_PY_VERSION, HF_PYTORCH_VERSION, HF_TRANSFORMERS_VERSION, MODEL_PACKAGE_GROUP, REGION,
    S3_ROOT, s3_model_uri,
)
from common.utils import client  # noqa: E402

from sagemaker import image_uris  # noqa: E402

from registry import list_packages, print_table, sm  # noqa: E402

HERE = Path(__file__).resolve().parent

VERSIONS = {
    "v1": {"model": "vilt", "model_data": s3_model_uri("vilt", "v1"),
           "description": "ViLT (dandelin/vilt-b32-finetuned-vqa): classifies into 3,129 answers. Fast on CPU."},
    "v2": {"model": "blip", "model_data": s3_model_uri("blip", "v2"),
           "description": "BLIP (Salesforce/blip-vqa-capfilt-large): generates the answer. "
                          "Better on yes/no questions, ~3.7x slower on CPU."},
}
CPU_INSTANCE_TYPES = ["ml.m5.large", "ml.m5.xlarge", "ml.m5.2xlarge", "ml.c5.2xlarge"]


def ensure_group():
    try:
        sm.describe_model_package_group(ModelPackageGroupName=MODEL_PACKAGE_GROUP)
    except sm.exceptions.ClientError:
        sm.create_model_package_group(
            ModelPackageGroupName=MODEL_PACKAGE_GROUP,
            ModelPackageGroupDescription="Visual Question Answering models (image + question -> answer)",
        )
        print(f"Created Model Package Group {MODEL_PACKAGE_GROUP}")


def register(version: str, image_uri: str):
    cfg = VERSIONS[version]
    eval_path = HERE / "results" / f"eval_{version}.json"
    if not eval_path.exists():
        sys.exit(f"{eval_path} missing: run evaluate_versions.py first")
    result = json.loads(eval_path.read_text(encoding="utf-8"))

    # The full evaluation report lives on S3 and is linked from the package (ModelMetrics).
    eval_key = f"{S3_ROOT.replace(f's3://{BUCKET}/', '')}/eval/eval_{version}.json"
    client("s3").upload_file(str(eval_path), BUCKET, eval_key)

    resp = sm.create_model_package(
        ModelPackageGroupName=MODEL_PACKAGE_GROUP,
        ModelPackageDescription=cfg["description"],
        InferenceSpecification={
            "Containers": [{
                "Image": image_uri,
                "ModelDataUrl": cfg["model_data"],
                "Environment": {"SAGEMAKER_PROGRAM": "inference.py"},
            }],
            "SupportedContentTypes": ["application/json"],
            "SupportedResponseMIMETypes": ["application/json"],
            "SupportedRealtimeInferenceInstanceTypes": CPU_INSTANCE_TYPES,
        },
        ModelApprovalStatus="PendingManualApproval",
        ModelMetrics={"ModelQuality": {"Statistics": {
            "ContentType": "application/json", "S3Uri": f"s3://{BUCKET}/{eval_key}"}}},
        # Small key numbers, visible in the console and used by approve/deploy scripts.
        CustomerMetadataProperties={
            "version": version,
            "model": cfg["model"],
            "eval_set": result["eval_set"],
            "eval_n": str(result["n"]),
            "accuracy_yes_no": str(result["accuracy_by_type"].get("yes/no", "")),
            "latency_ms_mean": str(result["latency_ms_mean"]),
            "latency_ms_p95": str(result["latency_ms_p95"]),
        },
    )
    print(f"Registered {version} -> {resp['ModelPackageArn']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--versions", nargs="+", default=["v1", "v2"], choices=list(VERSIONS))
    args = parser.parse_args()

    ensure_group()
    already = {p.get("CustomerMetadataProperties", {}).get("version") for p in list_packages()}

    # Same CPU inference image for both versions: only model.tar.gz differs.
    image_uri = image_uris.retrieve(
        framework="huggingface", region=REGION, version=HF_TRANSFORMERS_VERSION,
        base_framework_version=f"pytorch{HF_PYTORCH_VERSION}", py_version=HF_PY_VERSION,
        instance_type="ml.m5.xlarge", image_scope="inference",
    )
    for version in args.versions:
        if version in already:
            print(f"{version} is already registered, skipping")
            continue
        register(version, image_uri)

    print_table()


if __name__ == "__main__":
    main()
