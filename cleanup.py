"""Delete SageMaker endpoints, endpoint configs and models whose name starts with the project prefix.

Endpoints are billed per hour even with zero traffic: run this after every session.

    python cleanup.py --dry-run      # only list what would be deleted
    python cleanup.py                # delete (asks for confirmation)
    python cleanup.py --yes          # delete without asking

CloudWatch alarms with the prefix are deleted too. The S3 bucket, IAM role and Model Registry entries are kept (they cost nothing or almost nothing).
"""
import argparse

from common.config import PREFIX, REGION
from common.utils import client


def list_names(sm, method: str, key: str, name_key: str, prefix: str) -> list[str]:
    names = []
    for page in sm.get_paginator(method).paginate(NameContains=prefix):
        names += [item[name_key] for item in page[key] if item[name_key].startswith(prefix)]
    return names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default=PREFIX)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()

    sm = client("sagemaker")
    endpoints = list_names(sm, "list_endpoints", "Endpoints", "EndpointName", args.prefix)
    configs = list_names(sm, "list_endpoint_configs", "EndpointConfigs", "EndpointConfigName", args.prefix)
    models = list_names(sm, "list_models", "Models", "ModelName", args.prefix)
    cw = client("cloudwatch")
    alarms = [a["AlarmName"] for page in cw.get_paginator("describe_alarms").paginate(AlarmNamePrefix=args.prefix)
              for a in page["MetricAlarms"]]

    print(f"Region {REGION}, prefix '{args.prefix}'")
    print(f"  endpoints       : {endpoints or '-'}")
    print(f"  endpoint configs: {configs or '-'}")
    print(f"  models          : {models or '-'}")
    print(f"  cloudwatch alarms: {alarms or '-'}")

    if args.dry_run or not (endpoints or configs or models or alarms):
        return
    if not args.yes and input("Delete all of the above? [y/N] ").strip().lower() != "y":
        print("Aborted.")
        return

    # Auto scaling registrations would outlive the endpoint: remove them first.
    aas = client("application-autoscaling")
    for name in endpoints:
        rid = f"endpoint/{name}/variant/AllTraffic"
        for p in aas.describe_scaling_policies(ServiceNamespace="sagemaker", ResourceId=rid)["ScalingPolicies"]:
            aas.delete_scaling_policy(PolicyName=p["PolicyName"], ServiceNamespace="sagemaker",
                                      ResourceId=rid, ScalableDimension=p["ScalableDimension"])
        for t in aas.describe_scalable_targets(ServiceNamespace="sagemaker", ResourceIds=[rid])["ScalableTargets"]:
            aas.deregister_scalable_target(ServiceNamespace="sagemaker", ResourceId=rid,
                                           ScalableDimension=t["ScalableDimension"])
            print(f"removed auto scaling of {name}")

    # Endpoints first (they are what costs money), then configs, then models.
    for name in endpoints:
        sm.delete_endpoint(EndpointName=name)
        print(f"deleted endpoint {name}")
    for name in configs:
        sm.delete_endpoint_config(EndpointConfigName=name)
        print(f"deleted endpoint config {name}")
    for name in models:
        sm.delete_model(ModelName=name)
        print(f"deleted model {name}")
    if alarms:
        cw.delete_alarms(AlarmNames=alarms)
        print(f"deleted alarms {alarms}")

    # Deletion is asynchronous; wait so the same endpoint name can be reused right away.
    for name in endpoints:
        sm.get_waiter("endpoint_deleted").wait(
            EndpointName=name, WaiterConfig={"Delay": 10, "MaxAttempts": 60}
        )
    if endpoints:
        print("All endpoints are gone.")


if __name__ == "__main__":
    main()
