"""Print the SageMaker quotas this project needs, and check that the SageMaker API answers.

Run from the project root:  python 00-setup/check_quota.py [--region us-west-2]
"""
import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import boto3  # noqa: E402
from botocore.config import Config  # noqa: E402

from common.config import REGION  # noqa: E402

# (quota name, what we use it for)
WANTED = [
    ("ml.m5.xlarge for endpoint usage", "real-time / async (CPU)"),
    ("ml.c5.2xlarge for endpoint usage", "CPU benchmark"),
    ("ml.t2.large for endpoint usage", "cheap test"),
    ("ml.g5.xlarge for endpoint usage", "GPU, blue fleet"),
    ("ml.g6.xlarge for endpoint usage", "GPU, green fleet"),
    ("ml.g4dn.xlarge for endpoint usage", "not used if 0"),
    ("Maximum number of serverless endpoints", "serverless"),
    ("Maximum total concurrency that can be allocated across all serverless endpoints", "serverless"),
    # "Memory size in MB per serverless endpoint" (3072 here) is not listed by Service Quotas;
    # it only shows up in the ResourceLimitExceeded error of CreateEndpoint.
    ("ml.m5.xlarge for transform job usage", "batch transform (postponed)"),
    ("ml.t3.xlarge for processing job usage", "batch fallback (postponed)"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", default=REGION)
    args = parser.parse_args()

    cfg = Config(connect_timeout=10, read_timeout=60, retries={"max_attempts": 3})
    session = boto3.Session(region_name=args.region)

    # All SageMaker quotas, with pagination (there are a few hundred).
    sq = session.client("service-quotas", config=cfg)
    quotas = {}
    for page in sq.get_paginator("list_service_quotas").paginate(ServiceCode="sagemaker"):
        for q in page["Quotas"]:
            quotas[q["QuotaName"]] = q["Value"]

    print(f"SageMaker quotas in {args.region}\n")
    print(f"{'quota':<60} {'value':>6}  used for")
    print("-" * 100)
    for name, use in WANTED:
        value = quotas.get(name)
        shown = "n/a" if value is None else f"{value:g}"
        flag = "  <-- 0" if value == 0 else ""
        short = name.replace("Maximum total concurrency that can be allocated across all", "Total concurrency,")
        print(f"{short:<60} {shown:>6}  {use}{flag}")

    # Connectivity check: earlier, this call timed out while other services worked.
    sm = session.client("sagemaker", config=cfg)
    endpoints = sm.list_endpoints(MaxResults=50)["Endpoints"]
    print(f"\nSageMaker API OK. Endpoints in {args.region}: {len(endpoints)}")
    for e in endpoints:
        print(f"  {e['EndpointName']:<40} {e['EndpointStatus']}")


if __name__ == "__main__":
    main()
