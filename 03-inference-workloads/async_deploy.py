"""Deploy BLIP (model v2) as an **asynchronous** inference endpoint.

Same container, same model.tar.gz, same inference.py as the real-time endpoint of part 02. The only difference
is `AsyncInferenceConfig` in the EndpointConfig:
    - requests are queued inside SageMaker instead of being answered while the client waits;
    - results are written to S3 (S3OutputPath), errors to S3FailurePath;
    - an async endpoint can scale down to 0 instances (async_autoscale.py).

Run from the project root:  python 03-inference-workloads/async_deploy.py
"""
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.config import (  # noqa: E402
    CPU_INSTANCE, ENDPOINT_ASYNC, HF_PY_VERSION, HF_PYTORCH_VERSION, HF_TRANSFORMERS_VERSION, REGION,
    ROLE_ARN, S3_ROOT, s3_model_uri,
)
from common.utils import client, wait_endpoint  # noqa: E402

from sagemaker import image_uris  # noqa: E402

S3_ASYNC_OUT = f"{S3_ROOT}/async-out"
S3_ASYNC_FAILED = f"{S3_ROOT}/async-failed"


def main():
    sm = client("sagemaker")
    if sm.list_endpoints(NameContains=ENDPOINT_ASYNC)["Endpoints"]:
        sys.exit(f"Endpoint {ENDPOINT_ASYNC} already exists. Run `python cleanup.py` first.")

    stamp = time.strftime("%Y%m%d-%H%M%S")
    model_name = f"vqa-blip-async-{stamp}"
    config_name = f"vqa-blip-async-cfg-{stamp}"
    image_uri = image_uris.retrieve(
        framework="huggingface", region=REGION, version=HF_TRANSFORMERS_VERSION,
        base_framework_version=f"pytorch{HF_PYTORCH_VERSION}", py_version=HF_PY_VERSION,
        instance_type=CPU_INSTANCE, image_scope="inference",
    )

    sm.create_model(
        ModelName=model_name,
        ExecutionRoleArn=ROLE_ARN,
        PrimaryContainer={"Image": image_uri, "ModelDataUrl": s3_model_uri("blip", "v2"),
                          "Environment": {"SAGEMAKER_PROGRAM": "inference.py"}},
    )
    print(f"1. Model          : {model_name} (BLIP v2)")

    sm.create_endpoint_config(
        EndpointConfigName=config_name,
        ProductionVariants=[{"VariantName": "AllTraffic", "ModelName": model_name,
                             "InstanceType": CPU_INSTANCE, "InitialInstanceCount": 1}],
        # The one block that makes the endpoint asynchronous.
        AsyncInferenceConfig={
            "OutputConfig": {
                "S3OutputPath": S3_ASYNC_OUT,       # <InferenceId>.out with the JSON response
                "S3FailurePath": S3_ASYNC_FAILED,   # <InferenceId>-error.out if inference.py raised
                # "NotificationConfig": {"SuccessTopic": sns_arn, "ErrorTopic": sns_arn},  # optional push
            },
            # How many queued requests one instance works on at the same time.
            "ClientConfig": {"MaxConcurrentInvocationsPerInstance": 2},
        },
    )
    print(f"2. EndpointConfig : {config_name} ({CPU_INSTANCE} x1, async -> {S3_ASYNC_OUT}/)")

    sm.create_endpoint(EndpointName=ENDPOINT_ASYNC, EndpointConfigName=config_name)
    print(f"3. Endpoint       : {ENDPOINT_ASYNC}")
    t0 = time.time()
    wait_endpoint(ENDPOINT_ASYNC)
    print(f"Ready after {(time.time() - t0) / 60:.1f} min. Try: python 03-inference-workloads/async_invoke.py")


if __name__ == "__main__":
    main()
