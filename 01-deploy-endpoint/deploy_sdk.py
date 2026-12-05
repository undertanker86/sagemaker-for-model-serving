"""Same deployment as deploy_boto3.py, with the SageMaker Python SDK.

HuggingFaceModel(...).deploy() picks the container image and creates the Model, EndpointConfig and
Endpoint for us: 3 boto3 calls become 1 line, but the steps are hidden.

Run from the project root:  python 01-deploy-endpoint/deploy_sdk.py
Creates a second endpoint (vqa-vilt-sdk): delete it with  python cleanup.py
"""
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.config import (  # noqa: E402  (import first: it silences the SDK v2 notice)
    CPU_INSTANCE, ENDPOINT_RT_SDK, HF_PY_VERSION, HF_PYTORCH_VERSION, HF_TRANSFORMERS_VERSION,
    ROLE_ARN, SESSION, s3_model_uri,
)

import sagemaker  # noqa: E402
from sagemaker.huggingface import HuggingFaceModel  # noqa: E402

if __name__ == "__main__":
    model = HuggingFaceModel(
        model_data=s3_model_uri("vilt", "v1"),
        role=ROLE_ARN,
        transformers_version=HF_TRANSFORMERS_VERSION,
        pytorch_version=HF_PYTORCH_VERSION,
        py_version=HF_PY_VERSION,
        # No entry_point: code/inference.py is already inside model.tar.gz.
        # Passing entry_point would make the SDK download, repack and re-upload the 500 MB archive.
        # But without it the SDK sets SAGEMAKER_PROGRAM="" and the container silently falls back to
        # its default pipeline, so name our script explicitly.
        env={"SAGEMAKER_PROGRAM": "inference.py"},
        sagemaker_session=sagemaker.Session(boto_session=SESSION),
        name=f"{ENDPOINT_RT_SDK}-{time.strftime('%Y%m%d-%H%M%S')}",
    )

    t0 = time.time()
    predictor = model.deploy(
        initial_instance_count=1,
        instance_type=CPU_INSTANCE,
        endpoint_name=ENDPOINT_RT_SDK,
        serializer=sagemaker.serializers.JSONSerializer(),
        deserializer=sagemaker.deserializers.JSONDeserializer(),
    )
    print(f"\nReady after {(time.time() - t0) / 60:.1f} min: {predictor.endpoint_name}")

    # The SDK Predictor serializes/deserializes JSON for us.
    from common.utils import SAMPLES, make_payload  # noqa: E402

    result = predictor.predict(make_payload(SAMPLES / "coco_000000039769.jpg", "How many cats are there?"))
    print("predict ->", result)
