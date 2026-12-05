"""Serverless inference: deploy ViLT (model v1) without choosing any instance, then measure it.

Same container, same model.tar.gz, same inference.py as the real-time endpoint of part 01. The only difference
is in the EndpointConfig: `ServerlessConfig` (memory + max concurrency) instead of InstanceType/InitialInstanceCount.
SageMaker starts compute when requests arrive and stops it when idle; you pay per second of processing.

    python 03-inference-workloads/serverless.py --deploy     # ~3 min
    python 03-inference-workloads/serverless.py --measure    # cold start, warm latency, burst above MaxConcurrency
    python 03-inference-workloads/serverless.py --cold       # one request (run again after ~20 min idle)
"""
import argparse
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.config import (  # noqa: E402
    ENDPOINT_SERVERLESS, HF_PY_VERSION, HF_PYTORCH_VERSION, HF_TRANSFORMERS_VERSION, REGION, ROLE_ARN,
    s3_model_uri,
)
from common.utils import SAMPLES, client, make_payload, to_json_bytes, wait_endpoint  # noqa: E402

from sagemaker import image_uris  # noqa: E402

# AWS allows 1024..6144 MB, but this account's quota "Memory size in MB per serverless endpoint" is 3072.
# CPU share grows with memory; 3 GB is plenty for a 470 MB model.
MEMORY_MB = 3072
MAX_CONCURRENCY = 5   # requests processed at the same time; account total is 10 (see check_quota.py)
PAYLOAD = to_json_bytes(make_payload(SAMPLES / "coco_000000039769.jpg", "How many cats are there?"))


def deploy():
    sm = client("sagemaker")
    if sm.list_endpoints(NameContains=ENDPOINT_SERVERLESS)["Endpoints"]:
        sys.exit(f"Endpoint {ENDPOINT_SERVERLESS} already exists. Run `python cleanup.py` first.")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    model_name, config_name = f"vqa-vilt-serverless-{stamp}", f"vqa-vilt-serverless-cfg-{stamp}"

    # Serverless runs on CPU: use the CPU flavour of the image.
    image_uri = image_uris.retrieve(
        framework="huggingface", region=REGION, version=HF_TRANSFORMERS_VERSION,
        base_framework_version=f"pytorch{HF_PYTORCH_VERSION}", py_version=HF_PY_VERSION,
        instance_type="ml.m5.xlarge", image_scope="inference",
    )
    sm.create_model(ModelName=model_name, ExecutionRoleArn=ROLE_ARN,
                    PrimaryContainer={"Image": image_uri, "ModelDataUrl": s3_model_uri("vilt", "v1"),
                                      "Environment": {"SAGEMAKER_PROGRAM": "inference.py"}})
    sm.create_endpoint_config(
        EndpointConfigName=config_name,
        ProductionVariants=[{
            "VariantName": "AllTraffic",
            "ModelName": model_name,
            # No InstanceType, no InitialInstanceCount:
            "ServerlessConfig": {"MemorySizeInMB": MEMORY_MB, "MaxConcurrency": MAX_CONCURRENCY},
        }],
    )
    sm.create_endpoint(EndpointName=ENDPOINT_SERVERLESS, EndpointConfigName=config_name)
    print(f"Model {model_name}\nEndpointConfig {config_name} (serverless, {MEMORY_MB} MB, "
          f"max concurrency {MAX_CONCURRENCY})")
    t0 = time.time()
    wait_endpoint(ENDPOINT_SERVERLESS)
    print(f"Ready after {(time.time() - t0) / 60:.1f} min")


def invoke(runtime):
    """One request; returns (client ms, model ms, error name)."""
    t0 = time.perf_counter()
    try:
        resp = runtime.invoke_endpoint(EndpointName=ENDPOINT_SERVERLESS, ContentType="application/json",
                                       Body=PAYLOAD)
        out = json.loads(resp["Body"].read())
        return (time.perf_counter() - t0) * 1000, out["latency_ms"], None
    except Exception as e:
        code = getattr(e, "response", {}).get("Error", {}).get("Code", type(e).__name__)
        return (time.perf_counter() - t0) * 1000, None, code


def measure():
    runtime = client("sagemaker-runtime")

    print("1) first request after deploy (cold start: SageMaker starts compute, pulls image, loads model)")
    client_ms, model_ms, err = invoke(runtime)
    print(f"   client {client_ms:8.0f} ms   model {model_ms or 0:6.0f} ms   {err or 'ok'}")

    print("2) 10 requests right after (warm)")
    warm = [invoke(runtime) for _ in range(10)]
    ok = [w for w in warm if not w[2]]
    if not ok:
        sys.exit(f"   all failed: {sorted({w[2] for w in warm})}")
    c = sorted(w[0] for w in ok)
    print(f"   client median {statistics.median(c):6.0f} ms, max {c[-1]:6.0f} ms; "
          f"model mean {statistics.mean(w[1] for w in ok):6.0f} ms")

    burst = MAX_CONCURRENCY * 2
    print(f"3) burst of {burst} parallel requests (MaxConcurrency={MAX_CONCURRENCY})")
    with ThreadPoolExecutor(burst) as pool:
        results = list(pool.map(lambda _: invoke(runtime), range(burst)))
    ok = [r for r in results if not r[2]]
    errors = [r[2] for r in results if r[2]]
    print(f"   ok {len(ok)}, errors {len(errors)} {sorted(set(errors)) if errors else ''}")
    if ok:
        c = sorted(r[0] for r in ok)
        print(f"   client median {statistics.median(c):6.0f} ms, max {c[-1]:6.0f} ms "
              f"(extra concurrency = new cold starts, or throttling above the limit)")


def cold():
    client_ms, model_ms, err = invoke(client("sagemaker-runtime"))
    print(f"single request: client {client_ms:8.0f} ms   model {model_ms or 0:6.0f} ms   {err or 'ok'}")


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--deploy", action="store_true")
    group.add_argument("--measure", action="store_true")
    group.add_argument("--cold", action="store_true")
    args = parser.parse_args()
    if args.deploy:
        deploy()
    elif args.measure:
        measure()
    else:
        cold()


if __name__ == "__main__":
    main()
