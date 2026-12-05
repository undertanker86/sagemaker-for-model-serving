"""Find errors in the endpoint logs with CloudWatch Logs Insights.

    python 04-monitoring/logs_errors.py --send-bad 3     # send 3 invalid requests first (no "question")
    python 04-monitoring/logs_errors.py --minutes 30     # search the last 30 minutes

Everything the container prints (model server, inference.py, Python tracebacks) goes to the log group
/aws/sagemaker/Endpoints/<endpoint>, one log stream per instance. Nothing to configure.
Logs Insights runs a query over all streams at once, like a small SQL engine for logs.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.config import ENDPOINT_RT  # noqa: E402
from common.utils import SAMPLES, client, encode_image, to_json_bytes  # noqa: E402

COUNT_QUERY = """
fields @timestamp, @logStream, @message
| filter @message like /(?i)(error|exception|traceback)/
| stats count(*) as errors by bin(1m) as minute
| sort minute desc
| limit 20
"""
SAMPLE_QUERY = """
fields @timestamp, @logStream, @message
| filter @message like /(?i)(error|exception|traceback)/
| sort @timestamp desc
| limit 10
"""


def send_bad(endpoint, n):
    runtime = client("sagemaker-runtime")
    body = to_json_bytes({"image": encode_image(SAMPLES / "coco_000000039769.jpg")})  # no "question"
    for _ in range(n):
        try:
            runtime.invoke_endpoint(EndpointName=endpoint, ContentType="application/json", Body=body)
        except Exception as e:  # noqa: BLE001
            print(f"bad request -> {getattr(e, 'response', {}).get('Error', {}).get('Code', type(e).__name__)}: "
                  f"{str(e)[:150]}")
    print("Logs take ~30-60 s to become searchable; waiting 60 s ...")
    time.sleep(60)


def run_query(group, query, minutes):
    logs = client("logs")
    now = int(time.time())
    qid = logs.start_query(logGroupName=group, startTime=now - minutes * 60, endTime=now,
                           queryString=query)["queryId"]
    while True:
        resp = logs.get_query_results(queryId=qid)
        if resp["status"] in ("Complete", "Failed", "Cancelled", "Timeout"):
            return [{f["field"]: f["value"] for f in row} for row in resp["results"]]
        time.sleep(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default=ENDPOINT_RT)
    parser.add_argument("--minutes", type=int, default=30)
    parser.add_argument("--send-bad", type=int, default=0, metavar="N")
    args = parser.parse_args()
    group = f"/aws/sagemaker/Endpoints/{args.endpoint}"

    if args.send_bad:
        send_bad(args.endpoint, args.send_bad)

    print(f"\nLog group {group}, last {args.minutes} min")
    print("\nError lines per minute:")
    rows = run_query(group, COUNT_QUERY, args.minutes)
    for r in rows:
        print(f"  {r['minute']}  {r['errors']}")
    if not rows:
        print("  none")

    print("\nLatest error lines:")
    for r in run_query(group, SAMPLE_QUERY, args.minutes):
        stream = r["@logStream"].split("/")[-1][:20]
        print(f"  {r['@timestamp']}  [{stream}]  {r['@message'].strip()[:160]}")


if __name__ == "__main__":
    main()
