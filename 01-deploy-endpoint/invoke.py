"""Send requests to the endpoint with sagemaker-runtime.invoke_endpoint (no SDK needed, only boto3).

Run from the project root:  python 01-deploy-endpoint/invoke.py [--endpoint vqa-vilt-rt]
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.config import ENDPOINT_RT  # noqa: E402
from common.utils import SAMPLES, client, make_payload, to_json_bytes  # noqa: E402

REQUESTS = [
    ("coco_000000039769.jpg", "How many cats are there?"),
    ("coco_000000039769.jpg", "What is the cat lying on?"),
    ("coco_000000000139.jpg", "What room is this?"),
    ("coco_000000000632.jpg", "Is there a bed?"),
]


def invoke(runtime, endpoint, payload):
    t0 = time.perf_counter()
    resp = runtime.invoke_endpoint(
        EndpointName=endpoint,
        ContentType="application/json",
        Accept="application/json",
        Body=to_json_bytes(payload),
    )
    client_ms = (time.perf_counter() - t0) * 1000
    return json.loads(resp["Body"].read()), client_ms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default=ENDPOINT_RT)
    args = parser.parse_args()
    runtime = client("sagemaker-runtime")

    print(f"Endpoint: {args.endpoint}\n")
    print("1) one request per question")
    print(f"   {'image':<24} {'question':<28} {'answer':<14} {'score':>6} {'model ms':>9} {'client ms':>10}")
    for image, question in REQUESTS:
        out, client_ms = invoke(runtime, args.endpoint, make_payload(SAMPLES / image, question))
        print(f"   {image:<24} {question:<28} {out['answer']:<14} {out['score']:>6.2f} "
              f"{out['latency_ms']:>9.1f} {client_ms:>10.1f}")
    print("   client ms - model ms = network + SageMaker overhead + JSON/base64 decoding")

    print("\n2) the same 4 questions in one batch request")
    batch = [make_payload(SAMPLES / image, q) for image, q in REQUESTS]
    out, client_ms = invoke(runtime, args.endpoint, batch)
    print(f"   answers: {[p['answer'] for p in out['predictions']]}")
    print(f"   model ms {out['latency_ms']:.1f}, client ms {client_ms:.1f}")

    print("\n3) invalid input -> 4xx error")
    try:
        invoke(runtime, args.endpoint, make_payload(SAMPLES / "not_an_image.txt", "What is this?"))
    except runtime.exceptions.ModelError as e:
        err = e.response["Error"]
        print(f"   ModelError, OriginalStatusCode={e.response.get('OriginalStatusCode')}: "
              f"{err['Message'][:160]}")


if __name__ == "__main__":
    main()
