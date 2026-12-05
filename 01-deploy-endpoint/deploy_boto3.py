"""Deploy model.tar.gz as a real-time endpoint with plain boto3, one SageMaker object at a time:

    1. Model            = container image + model.tar.gz + execution role
    2. EndpointConfig   = which Model, on which instance type, how many instances
    3. Endpoint         = the running HTTPS service built from an EndpointConfig

Run from the project root (after package_model.py):  python 01-deploy-endpoint/deploy_boto3.py
Takes about 5-10 minutes. Delete with:  python cleanup.py
"""
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.config import (  # noqa: E402  (import first: it silences the SDK v2 notice)
    CPU_INSTANCE, ENDPOINT_RT, HF_PY_VERSION, HF_PYTORCH_VERSION, HF_TRANSFORMERS_VERSION,
    REGION, ROLE_ARN, s3_model_uri,
)

from sagemaker import image_uris  # noqa: E402
from common.utils import client, wait_endpoint  # noqa: E402

INSTANCE_TYPE = CPU_INSTANCE


def main():
    sm = client("sagemaker")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    model_name = f"vqa-vilt-v1-{stamp}"
    config_name = f"vqa-vilt-v1-cfg-{stamp}"

    if sm.list_endpoints(NameContains=ENDPOINT_RT)["Endpoints"]:
        sys.exit(f"Endpoint {ENDPOINT_RT} already exists. Run `python cleanup.py` first.")

    # Prebuilt Hugging Face inference container (CPU or GPU flavour from the instance type).
    image_uri = image_uris.retrieve(
        framework="huggingface",
        region=REGION,
        version=HF_TRANSFORMERS_VERSION,
        base_framework_version=f"pytorch{HF_PYTORCH_VERSION}",
        py_version=HF_PY_VERSION,
        instance_type=INSTANCE_TYPE,
        image_scope="inference",
    )
    print(f"Image : {image_uri}")

    # 1. Model
    sm.create_model(
        ModelName=model_name,
        ExecutionRoleArn=ROLE_ARN,
        PrimaryContainer={
            "Image": image_uri,
            "ModelDataUrl": s3_model_uri("vilt", "v1"),
            "Environment": {
                # The container loads /opt/ml/model/code/<SAGEMAKER_PROGRAM> (default inference.py).
                "SAGEMAKER_PROGRAM": "inference.py",
                "SAGEMAKER_CONTAINER_LOG_LEVEL": "20",
                "SAGEMAKER_REGION": REGION,
            },
        },
    )
    print(f"1. Model           : {model_name}")

    # 2. EndpointConfig
    sm.create_endpoint_config(
        EndpointConfigName=config_name,
        ProductionVariants=[
            {
                "VariantName": "AllTraffic",
                "ModelName": model_name,
                "InstanceType": INSTANCE_TYPE,
                "InitialInstanceCount": 1,
                "InitialVariantWeight": 1.0,
            }
        ],
    )
    print(f"2. EndpointConfig  : {config_name} ({INSTANCE_TYPE} x1)")

    # 3. Endpoint
    sm.create_endpoint(EndpointName=ENDPOINT_RT, EndpointConfigName=config_name)
    print(f"3. Endpoint        : {ENDPOINT_RT} (Creating)")

    t0 = time.time()
    try:
        wait_endpoint(ENDPOINT_RT)
    except Exception:
        desc = sm.describe_endpoint(EndpointName=ENDPOINT_RT)
        sys.exit(f"Endpoint failed: {desc.get('FailureReason')}\n"
                 f"Logs: CloudWatch log group /aws/sagemaker/Endpoints/{ENDPOINT_RT}")
    print(f"Ready after {(time.time() - t0) / 60:.1f} min. Try: python 01-deploy-endpoint/invoke.py")


if __name__ == "__main__":
    main()
