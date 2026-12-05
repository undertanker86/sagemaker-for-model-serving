"""Locust users that call the SageMaker endpoint directly (boto3 invoke_endpoint, signed with your AWS keys).

Ported from 04-load-testing/locustfile_sync.py of the FastAPI repo: same image, same question. The difference is
the transport: instead of an HTTP POST to our own server, each user calls the SageMaker runtime API.

Do not run this file directly; run_load_test.py starts Locust with it and passes:
    VQA_ENDPOINT  endpoint name
    VQA_STAGES    load shape, "users:seconds,users:seconds,..." e.g. "1:120,5:120,10:120"
    VQA_OUT       CSV file where every request is written (time, latency, ok/error, users)
"""
import csv
import json
import os
import sys
import time
from pathlib import Path

from botocore.config import Config
from locust import LoadTestShape, User, between, events, task

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.config import SESSION  # noqa: E402
from common.utils import SAMPLES, make_payload, to_json_bytes  # noqa: E402

ENDPOINT = os.environ["VQA_ENDPOINT"]
STAGES = [tuple(int(x) for x in s.split(":")) for s in os.environ["VQA_STAGES"].split(",")]
OUT = os.environ["VQA_OUT"]
BODY = to_json_bytes(make_payload(SAMPLES / "coco_000000039769.jpg", "How many cats are there?"))

# One client shared by all users. No retries: a failed request must show up as a failure, not be hidden.
RUNTIME = SESSION.client("sagemaker-runtime", config=Config(
    max_pool_connections=200, connect_timeout=10, read_timeout=70, retries={"total_max_attempts": 1}))

ROWS = []  # (unix time, client ms, model ms, error code or "", users at that moment)


class SageMakerUser(User):
    wait_time = between(0.1, 0.5)  # same think time as the FastAPI repo

    @task
    def predict(self):
        t0, start = time.perf_counter(), time.time()
        model_ms, error = 0.0, ""
        try:
            resp = RUNTIME.invoke_endpoint(EndpointName=ENDPOINT, ContentType="application/json", Body=BODY)
            model_ms = json.loads(resp["Body"].read())["latency_ms"]
        except Exception as e:  # noqa: BLE001  (any error counts as a failed request)
            error = getattr(e, "response", {}).get("Error", {}).get("Code", type(e).__name__)
        client_ms = (time.perf_counter() - t0) * 1000
        ROWS.append((start, client_ms, model_ms, error, self.environment.runner.user_count))
        # Also report to Locust, so its own console stats stay meaningful.
        events.request.fire(request_type="invoke", name=ENDPOINT, response_time=client_ms, response_length=0,
                            exception=Exception(error) if error else None, context={})


class Stages(LoadTestShape):
    """Hold each (users, seconds) stage, then stop."""

    def tick(self):
        t = self.get_run_time()
        for users, seconds in STAGES:
            if t < seconds:
                return users, users  # spawn rate = users per second, i.e. reach the level at once
            t -= seconds
        return None


@events.test_stop.add_listener
def save(**_):
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time", "client_ms", "model_ms", "error", "users"])
        w.writerows(ROWS)
    print(f"saved {len(ROWS)} requests to {OUT}")
