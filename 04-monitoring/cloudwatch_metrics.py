"""Read the endpoint metrics that SageMaker sends to CloudWatch, print them per minute and plot them.

    python 04-monitoring/cloudwatch_metrics.py --label before     # time window of a run_load_test.py run
    python 04-monitoring/cloudwatch_metrics.py --minutes 30       # last 30 minutes

SageMaker publishes, per endpoint and variant, without any code on our side:
    AWS/SageMaker               Invocations, InvocationsPerInstance, ModelLatency, OverheadLatency (microseconds),
                                Invocation4XXErrors, Invocation5XXErrors
    /aws/sagemaker/Endpoints    CPUUtilization, MemoryUtilization (percent; 100% = one vCPU, so up to 400% on 4 vCPU)
Metrics arrive with 1-3 min delay: wait a little after a test before running this.
"""
import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.config import ENDPOINT_RT  # noqa: E402
from common.utils import client  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

# (column, namespace, metric, statistic, scale)
METRICS = [
    ("invocations", "AWS/SageMaker", "Invocations", "Sum", 1),
    ("per_instance", "AWS/SageMaker", "InvocationsPerInstance", "Sum", 1),
    ("concurrent", "AWS/SageMaker", "ConcurrentRequestsPerModel", "Average", 1),  # high resolution (10 s)
    ("model_ms", "AWS/SageMaker", "ModelLatency", "Average", 1 / 1000),
    ("model_p95_ms", "AWS/SageMaker", "ModelLatency", "p95", 1 / 1000),
    ("overhead_ms", "AWS/SageMaker", "OverheadLatency", "Average", 1 / 1000),
    ("err_4xx", "AWS/SageMaker", "Invocation4XXErrors", "Sum", 1),
    ("err_5xx", "AWS/SageMaker", "Invocation5XXErrors", "Sum", 1),
    ("cpu_pct", "/aws/sagemaker/Endpoints", "CPUUtilization", "Average", 1),
    ("mem_pct", "/aws/sagemaker/Endpoints", "MemoryUtilization", "Average", 1),
]


def fetch(endpoint, start, end):
    """{column: {minute datetime: value}}"""
    queries = [{
        "Id": f"m{i}",
        "MetricStat": {"Metric": {"Namespace": ns, "MetricName": name,
                                  "Dimensions": [{"Name": "EndpointName", "Value": endpoint},
                                                 {"Name": "VariantName", "Value": "AllTraffic"}]},
                       "Period": 60, "Stat": stat},
    } for i, (_, ns, name, stat, _) in enumerate(METRICS)]
    resp = client("cloudwatch").get_metric_data(MetricDataQueries=queries, StartTime=start, EndTime=end)
    out = {}
    for r in resp["MetricDataResults"]:
        col, *_, scale = METRICS[int(r["Id"][1:])]
        out[col] = {t: v * scale for t, v in zip(r["Timestamps"], r["Values"])}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", help="use the time window of results/<label>_meta.json")
    parser.add_argument("--minutes", type=int, default=30)
    parser.add_argument("--endpoint", default=ENDPOINT_RT)
    args = parser.parse_args()

    if args.label:
        meta = json.loads((RESULTS / f"{args.label}_meta.json").read_text())
        endpoint = meta["endpoint"]
        start = datetime.fromtimestamp(meta["start"], timezone.utc) - timedelta(minutes=1)
        end = datetime.fromtimestamp(meta["end"], timezone.utc) + timedelta(minutes=1)
        name = args.label
    else:
        endpoint = args.endpoint
        end = datetime.now(timezone.utc)
        start = end - timedelta(minutes=args.minutes)
        name = "last"

    data = fetch(endpoint, start, end)
    minutes = sorted({t for col in data.values() for t in col})
    if not minutes:
        sys.exit("No datapoints yet (metrics arrive 1-3 min late, and only when there is traffic).")

    cols = [m[0] for m in METRICS]
    print(f"{endpoint}, per minute (latency in ms, CPU/memory in %)")
    print(f"{'UTC':>5} " + " ".join(f"{c:>12}" for c in cols))
    for t in minutes:
        print(f"{t:%H:%M} " + " ".join(
            f"{data[c][t]:>12.0f}" if t in data[c] else f"{'-':>12}" for c in cols))

    # Plot: traffic, latency, errors, CPU.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(5, 1, figsize=(10, 12), sharex=True)
    panels = [("Invocations / min", ["invocations"]), ("Concurrent requests", ["concurrent"]), ("Latency (ms)", ["model_ms", "model_p95_ms", "overhead_ms"]),
              ("Errors / min", ["err_4xx", "err_5xx"]), ("Utilization (%)", ["cpu_pct", "mem_pct"])]
    for ax, (title, series) in zip(axes, panels):
        for c in series:
            pts = sorted(data[c].items())
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=".", label=c)
        ax.set_title(title)
        ax.legend(loc="upper left")
        ax.grid(alpha=0.3)
    fig.suptitle(f"{endpoint} ({name})")
    fig.tight_layout()
    RESULTS.mkdir(exist_ok=True)
    png = RESULTS / f"{name}_cloudwatch.png"
    fig.savefig(png, dpi=110)
    print(f"\nplot: {png}")


if __name__ == "__main__":
    main()
