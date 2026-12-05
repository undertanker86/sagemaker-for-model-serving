"""Send requests to the async endpoint and collect the results from S3.

Flow for each request (compare with POST /v1/vqa/jobs + GET /v1/vqa/jobs/{id} in the FastAPI repo):
    1. upload the JSON request to S3                        (real-time: sent in the HTTP body)
    2. invoke_endpoint_async(InputLocation=...)               returns at once with OutputLocation
    3. poll OutputLocation / FailureLocation on S3           until the result file appears

Run from the project root:
    python 03-inference-workloads/async_invoke.py              # 8 questions
    python 03-inference-workloads/async_invoke.py --n 1 --max-wait 900   # e.g. while scaled to 0
"""
import argparse
import json
import sys
import time
import uuid
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.config import BUCKET, ENDPOINT_ASYNC, S3_ROOT  # noqa: E402
from common.utils import client, make_payload, to_json_bytes  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EVAL_FILE = ROOT / "02-versioning" / "eval" / "vqa_eval.jsonl"
IMG_DIR = ROOT / "02-versioning" / "artifacts" / "eval_images"
IN_PREFIX = f"{S3_ROOT.replace(f's3://{BUCKET}/', '')}/async-in"


def split(uri: str) -> tuple[str, str]:
    bucket, _, key = uri.replace("s3://", "").partition("/")
    return bucket, key


def exists(s3, uri: str) -> bool:
    bucket, key = split(uri)
    try:
        s3.head_object(Bucket=bucket, Key=key)
        return True
    except s3.exceptions.ClientError:
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--max-wait", type=int, default=300, help="seconds to wait for all results")
    args = parser.parse_args()

    s3, runtime = client("s3"), client("sagemaker-runtime")
    rows = [json.loads(line) for line in open(EVAL_FILE, encoding="utf-8")][: args.n]

    print(f"Submitting {len(rows)} requests to {ENDPOINT_ASYNC}")
    jobs = []
    for row in rows:
        # 1. Request body goes to S3 (async payloads can be up to 1 GB).
        key = f"{IN_PREFIX}/{uuid.uuid4()}.json"
        s3.put_object(Bucket=BUCKET, Key=key, ContentType="application/json",
                      Body=to_json_bytes(make_payload(IMG_DIR / row["image_file"], row["question"])))
        # 2. Only the S3 location is sent to SageMaker; the call returns immediately.
        t0 = time.perf_counter()
        resp = runtime.invoke_endpoint_async(
            EndpointName=ENDPOINT_ASYNC,
            InputLocation=f"s3://{BUCKET}/{key}",
            ContentType="application/json",
            Accept="application/json",
        )
        jobs.append({"row": row, "submitted": time.time(), "id": resp["InferenceId"],
                     "out": resp["OutputLocation"], "fail": resp.get("FailureLocation"),
                     "invoke_ms": (time.perf_counter() - t0) * 1000})
    print(f"  invoke_endpoint_async returned in {sum(j['invoke_ms'] for j in jobs) / len(jobs):.0f} ms on average"
          f" (no answer yet, only where it will be: {jobs[0]['out']})")

    # 3. Poll S3 until every result (or error) file exists.
    print("\nPolling S3 for results ...")
    pending, t_start = list(jobs), time.time()
    while pending and time.time() - t_start < args.max_wait:
        for job in list(pending):
            if exists(s3, job["out"]):
                bucket, key = split(job["out"])
                job["result"] = json.loads(s3.get_object(Bucket=bucket, Key=key)["Body"].read())
            elif job["fail"] and exists(s3, job["fail"]):
                bucket, key = split(job["fail"])
                job["error"] = s3.get_object(Bucket=bucket, Key=key)["Body"].read().decode()[:200]
            else:
                continue
            job["waited_s"] = time.time() - job["submitted"]
            pending.remove(job)
        if pending:
            print(f"  {time.time() - t_start:5.0f}s  done {len(jobs) - len(pending)}/{len(jobs)}")
            time.sleep(5)

    print(f"\n{'question':<46} {'answer':<8} {'truth':<6} {'model ms':>9} {'waited s':>9}")
    for job in jobs:
        q = job["row"]["question"][:45]
        if "result" in job:
            r = job["result"]
            print(f"{q:<46} {r['answer']:<8} {job['row']['multiple_choice_answer']:<6} "
                  f"{r['latency_ms']:>9.0f} {job['waited_s']:>9.1f}")
        elif "error" in job:
            print(f"{q:<46} ERROR {job['error']}")
        else:
            print(f"{q:<46} still pending after {args.max_wait}s (id {job['id']})")
    print("\nwaited s = submit -> result on S3 (queue + model + S3 write), not a blocked HTTP call.")


if __name__ == "__main__":
    main()
