"""Send the same requests to the real-time and the serverless endpoint and compare latency and cost.

Both run ViLT v1 with the same inference.py. Async (BLIP) is measured separately by async_invoke.py: its
numbers are queue times, not request latencies, so they are reported in the README, not mixed in this table.

    python 01-deploy-endpoint/deploy_boto3.py             # real-time endpoint vqa-vilt-rt
    python 03-inference-workloads/serverless.py --deploy  # serverless endpoint
    python 03-inference-workloads/compare_modes.py
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.config import ENDPOINT_RT, ENDPOINT_SERVERLESS  # noqa: E402
from common.utils import client, make_payload, to_json_bytes  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ROWS = [json.loads(line) for line in open(ROOT / "02-versioning" / "eval" / "vqa_eval.jsonl", encoding="utf-8")]
IMG_DIR = ROOT / "02-versioning" / "artifacts" / "eval_images"

# On-demand prices, us-east-1, approximate: check https://aws.amazon.com/sagemaker/pricing/ before relying on them.
PRICE_RT_PER_HOUR = 0.23                 # ml.m5.xlarge real-time
PRICE_SERVERLESS_PER_GB_SECOND = 0.00002  # serverless compute, billed per ms of processing x memory
PRICE_SERVERLESS_PER_MILLION_REQ = 0.20
SERVERLESS_GB = 3                         # MEMORY_MB in serverless.py


def run(runtime, endpoint, payloads):
    client_ms, model_ms = [], []
    for body in payloads:
        t0 = time.perf_counter()
        out = json.loads(runtime.invoke_endpoint(EndpointName=endpoint, ContentType="application/json",
                                                 Body=body)["Body"].read())
        client_ms.append((time.perf_counter() - t0) * 1000)
        model_ms.append(out["latency_ms"])
    return client_ms, model_ms


def p(values, q):
    values = sorted(values)
    return values[int(q * (len(values) - 1))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=30)
    args = parser.parse_args()
    runtime = client("sagemaker-runtime")
    payloads = [to_json_bytes(make_payload(IMG_DIR / r["image_file"], r["question"])) for r in ROWS[: args.n]]

    results = {}
    for name, endpoint in [("real-time", ENDPOINT_RT), ("serverless", ENDPOINT_SERVERLESS)]:
        run(runtime, endpoint, payloads[:2])  # warm-up: cold start is measured by serverless.py, not here
        print(f"{name}: {len(payloads)} requests ...")
        results[name] = run(runtime, endpoint, payloads)

    print(f"\n{'mode':<11} {'client p50':>10} {'client p95':>10} {'model mean':>10}  (ms, warm, sequential)")
    for name, (c, m) in results.items():
        print(f"{name:<11} {p(c, 0.5):>10.0f} {p(c, 0.95):>10.0f} {statistics.mean(m):>10.0f}")

    # Monthly cost for different traffic levels, using the measured serverless processing time.
    sec_per_req = statistics.mean(results["serverless"][1]) / 1000
    print(f"\nEstimated cost per month (30 days), serverless billed {sec_per_req:.2f} s x {SERVERLESS_GB} GB per request")
    print(f"{'requests/day':>12} {'real-time 1 instance':>21} {'serverless':>11}")
    for per_day in [100, 1_000, 10_000, 100_000]:
        n = per_day * 30
        rt = PRICE_RT_PER_HOUR * 24 * 30  # always on, whatever the traffic
        sl = n * sec_per_req * SERVERLESS_GB * PRICE_SERVERLESS_PER_GB_SECOND + n / 1e6 * PRICE_SERVERLESS_PER_MILLION_REQ
        print(f"{per_day:>12,} {rt:>19.0f} $ {sl:>9.2f} $")
    print("(serverless also adds cold starts after idle periods; real-time has none)")


if __name__ == "__main__":
    main()
