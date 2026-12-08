"""Run a Locust load test against a SageMaker endpoint and summarize it.

    python 04-monitoring/run_load_test.py --scenario ramp  --label ramp_1instance
    python 04-monitoring/run_load_test.py --scenario spike --label before    # 1 instance, no auto scaling
    python 04-monitoring/run_load_test.py --scenario spike --label after     # after autoscaling.py

Scenarios (users:seconds per stage):
    ramp   1 -> 5 -> 10 -> 20 -> 40 users, 2 min each: find where one instance saturates
    spike  steady 5 users, a long burst, back to 5: the same run before and after auto scaling
    scalein 10 min burst, then 20 min at 5 users: long enough for the scale-in alarm to fire

While Locust runs, the endpoint's instance count is sampled every 15 s (describe_endpoint).
Files in 04-monitoring/results/:
    <label>_requests.csv   one row per request (written by locustfile_sagemaker.py)
    <label>_instances.csv  time, instance count
    <label>_meta.json      endpoint, stages, start and end time (used by cloudwatch_metrics.py)
"""
import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.config import ENDPOINT_RT  # noqa: E402
from common.utils import client  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
SCENARIOS = {
    "ramp": "1:120,5:120,10:120,20:120,40:120",
    "spike": "5:180,20:1200,5:300",
    "scalein": "5:180,20:600,5:1200",   # shorter burst, long tail: watch the scale-in
}


def sample_instances(endpoint, path, stop):
    sm = client("sagemaker")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time", "instances", "status"])
        while not stop.is_set():
            d = sm.describe_endpoint(EndpointName=endpoint)
            w.writerow([time.time(), d["ProductionVariants"][0]["CurrentInstanceCount"], d["EndpointStatus"]])
            f.flush()
            stop.wait(15)


def load(label):
    """Rows of a finished run: requests, instance samples, meta."""
    meta = json.loads((RESULTS / f"{label}_meta.json").read_text())
    with open(RESULTS / f"{label}_requests.csv", encoding="utf-8") as f:
        reqs = [{"t": float(r["time"]) - meta["start"], "client_ms": float(r["client_ms"]),
                 "model_ms": float(r["model_ms"]), "error": r["error"]} for r in csv.DictReader(f)]
    with open(RESULTS / f"{label}_instances.csv", encoding="utf-8") as f:
        inst = [(float(r["time"]) - meta["start"], int(r["instances"])) for r in csv.DictReader(f)]
    return reqs, inst, meta


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))] if values else float("nan")


def stats(reqs, seconds):
    ok = [r for r in reqs if not r["error"]]
    errors = {}
    for r in reqs:
        if r["error"]:
            errors[r["error"]] = errors.get(r["error"], 0) + 1
    return {
        "rps": len(ok) / seconds if seconds else 0,
        "p50": pct([r["client_ms"] for r in ok], 0.50),
        "p95": pct([r["client_ms"] for r in ok], 0.95),
        "model": statistics.mean(r["model_ms"] for r in ok) if ok else float("nan"),
        "err_rate": 100 * (len(reqs) - len(ok)) / len(reqs) if reqs else 0,
        "errors": errors,
    }


def instances_at(inst, t):
    before = [n for s, n in inst if s <= t]
    return before[-1] if before else (inst[0][1] if inst else 0)


def stage_bounds(stages):
    """[(users, start s, end s), ...] from "5:180,30:1200"."""
    out, t = [], 0
    for s in stages.split(","):
        users, sec = (int(x) for x in s.split(":"))
        out.append((users, t, t + sec))
        t += sec
    return out


def print_stages(label):
    reqs, inst, meta = load(label)
    print(f"\n{label}: per stage (client latency in ms, warm-up of 10 s skipped in each stage)")
    print(f"{'users':>5} {'req/s':>6} {'p50':>6} {'p95':>6} {'model':>6} {'err %':>6} {'inst':>4}  errors")
    for users, a, b in stage_bounds(meta["stages"]):
        s = stats([r for r in reqs if a + 10 <= r["t"] < b], b - a - 10)
        print(f"{users:>5} {s['rps']:>6.1f} {s['p50']:>6.0f} {s['p95']:>6.0f} {s['model']:>6.0f} "
              f"{s['err_rate']:>6.1f} {instances_at(inst, b):>4}  {s['errors'] or ''}")


def print_minutes(label):
    reqs, inst, meta = load(label)
    bounds = stage_bounds(meta["stages"])
    print(f"\n{label}: per minute")
    print(f"{'min':>3} {'users':>5} {'req/s':>6} {'p50':>6} {'p95':>6} {'err %':>6} {'inst':>4}")
    for m in range(int(bounds[-1][2] // 60)):
        a, b = m * 60, (m + 1) * 60
        users = next(u for u, s, e in bounds if s <= a < e)
        s = stats([r for r in reqs if a <= r["t"] < b], 60)
        print(f"{m:>3} {users:>5} {s['rps']:>6.1f} {s['p50']:>6.0f} {s['p95']:>6.0f} {s['err_rate']:>6.1f} "
              f"{instances_at(inst, b):>4}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=SCENARIOS, default="ramp")
    parser.add_argument("--stages", help="override, e.g. 1:60,5:60")
    parser.add_argument("--label", required=True)
    parser.add_argument("--endpoint", default=ENDPOINT_RT)
    parser.add_argument("--summary-only", action="store_true", help="re-print the tables of a finished run")
    args = parser.parse_args()
    stages = args.stages or SCENARIOS[args.scenario]

    if not args.summary_only:
        RESULTS.mkdir(exist_ok=True)
        total = sum(int(s.split(":")[1]) for s in stages.split(","))
        print(f"Load test '{args.label}' on {args.endpoint}: stages {stages} ({total / 60:.0f} min)")
        env = dict(os.environ, VQA_ENDPOINT=args.endpoint, VQA_STAGES=stages,
                   VQA_OUT=str(RESULTS / f"{args.label}_requests.csv"))
        stop = threading.Event()
        sampler = threading.Thread(target=sample_instances,
                                   args=(args.endpoint, RESULTS / f"{args.label}_instances.csv", stop))
        start = time.time()
        sampler.start()
        subprocess.run([sys.executable, "-m", "locust", "-f", str(HERE / "locustfile_sagemaker.py"),
                        "--headless", "--only-summary", "--loglevel", "WARNING"], env=env, check=True)
        stop.set()
        sampler.join()
        (RESULTS / f"{args.label}_meta.json").write_text(json.dumps(
            {"endpoint": args.endpoint, "stages": stages, "start": start, "end": time.time()}, indent=2))

    print_stages(args.label)
    print_minutes(args.label)


if __name__ == "__main__":
    main()
