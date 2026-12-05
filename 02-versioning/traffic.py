"""Send steady traffic to vqa-prod and show which model version answers (watch a deployment live).

Run in a second terminal while deploy_from_registry.py updates the endpoint:
    python 02-versioning/traffic.py --minutes 20

Every 15 s it prints: endpoint status, requests per version, mean latency per version, errors.
"""
import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.config import ENDPOINT_PROD  # noqa: E402
from common.utils import client, make_payload, to_json_bytes  # noqa: E402

HERE = Path(__file__).resolve().parent
ROWS = [json.loads(line) for line in open(HERE / "eval" / "vqa_eval.jsonl", encoding="utf-8")]
IMG_DIR = HERE / "artifacts" / "eval_images"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes", type=float, default=20)
    parser.add_argument("--every", type=float, default=15, help="seconds between summary lines")
    args = parser.parse_args()

    runtime, sm = client("sagemaker-runtime"), client("sagemaker")
    payloads = [to_json_bytes(make_payload(IMG_DIR / r["image_file"], r["question"])) for r in ROWS[:30]]

    t_start = time.time()
    t_report = t_start
    counts, latency, errors = defaultdict(int), defaultdict(list), defaultdict(int)
    print(f"Sending traffic to {ENDPOINT_PROD} for {args.minutes} min (Ctrl+C to stop)")
    print(f"{'time':>6}  {'endpoint':<10} per-version: requests (mean model ms)            errors")
    while time.time() - t_start < args.minutes * 60:
        try:
            resp = runtime.invoke_endpoint(EndpointName=ENDPOINT_PROD, ContentType="application/json",
                                           Body=random.choice(payloads))
            out = json.loads(resp["Body"].read())
            counts[out.get("model", "?")] += 1
            latency[out.get("model", "?")].append(out["latency_ms"])
        except Exception as e:  # keep going: errors are part of what we want to see
            errors[type(e).__name__] += 1
            time.sleep(1)

        if time.time() - t_report >= args.every:
            status = sm.describe_endpoint(EndpointName=ENDPOINT_PROD)["EndpointStatus"]
            parts = [f"{m}: {counts[m]:>3} ({sum(latency[m]) / len(latency[m]):6.0f} ms)" for m in sorted(counts)]
            err = ", ".join(f"{k}={v}" for k, v in errors.items()) or "0"
            print(f"{time.time() - t_start:5.0f}s  {status:<10} {'   '.join(parts):<48} {err}")
            counts, latency, errors = defaultdict(int), defaultdict(list), defaultdict(int)
            t_report = time.time()


if __name__ == "__main__":
    main()
