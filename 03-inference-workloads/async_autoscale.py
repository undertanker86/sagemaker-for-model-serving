"""Auto scaling for the async endpoint, down to 0 instances when the queue is empty.

Two policies are needed:
  1. Target tracking on ApproximateBacklogSizePerInstance (queued requests / instance), target 2:
     adds instances when the queue grows, removes them when it is empty, down to MinCapacity=0.
  2. Step scaling "from zero", triggered by an alarm on HasBacklogWithoutCapacity:
     with 0 instances, "backlog per instance" cannot be computed, so policy 1 cannot scale out by itself.
     When a request arrives while there are 0 instances, this alarm adds 1 instance.

    python 03-inference-workloads/async_autoscale.py            # register both policies
    python 03-inference-workloads/async_autoscale.py --watch 30 # print instances + backlog for 30 min
    python 03-inference-workloads/async_autoscale.py --remove   # back to a fixed instance count
"""
import argparse
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.config import ENDPOINT_ASYNC  # noqa: E402
from common.utils import client  # noqa: E402

RESOURCE_ID = f"endpoint/{ENDPOINT_ASYNC}/variant/AllTraffic"
DIMENSION = "sagemaker:variant:DesiredInstanceCount"
MAX_INSTANCES = 2
FROM_ZERO_ALARM = f"{ENDPOINT_ASYNC}-has-backlog-without-capacity"

aas = client("application-autoscaling")
cw = client("cloudwatch")


def register():
    aas.register_scalable_target(ServiceNamespace="sagemaker", ResourceId=RESOURCE_ID,
                                 ScalableDimension=DIMENSION, MinCapacity=0, MaxCapacity=MAX_INSTANCES)

    # Policy 1: keep ~2 queued requests per instance; scale in to 0 when the queue stays empty.
    aas.put_scaling_policy(
        PolicyName=f"{ENDPOINT_ASYNC}-backlog-target", ServiceNamespace="sagemaker",
        ResourceId=RESOURCE_ID, ScalableDimension=DIMENSION, PolicyType="TargetTrackingScaling",
        TargetTrackingScalingPolicyConfiguration={
            "TargetValue": 2.0,
            "CustomizedMetricSpecification": {
                "MetricName": "ApproximateBacklogSizePerInstance", "Namespace": "AWS/SageMaker",
                "Dimensions": [{"Name": "EndpointName", "Value": ENDPOINT_ASYNC}], "Statistic": "Average",
            },
            "ScaleOutCooldown": 60,
            "ScaleInCooldown": 120,
        },
    )

    # Policy 2: step scaling 0 -> 1 when requests wait and no instance is running.
    policy_arn = aas.put_scaling_policy(
        PolicyName=f"{ENDPOINT_ASYNC}-scale-from-zero", ServiceNamespace="sagemaker",
        ResourceId=RESOURCE_ID, ScalableDimension=DIMENSION, PolicyType="StepScaling",
        StepScalingPolicyConfiguration={
            "AdjustmentType": "ChangeInCapacity", "Cooldown": 300, "MetricAggregationType": "Average",
            "StepAdjustments": [{"MetricIntervalLowerBound": 0, "ScalingAdjustment": 1}],
        },
    )["PolicyARN"]
    cw.put_metric_alarm(
        AlarmName=FROM_ZERO_ALARM,
        AlarmDescription=f"Requests are queued on {ENDPOINT_ASYNC} but it has 0 instances",
        Namespace="AWS/SageMaker", MetricName="HasBacklogWithoutCapacity",
        Dimensions=[{"Name": "EndpointName", "Value": ENDPOINT_ASYNC}],
        Statistic="Average", Period=60, EvaluationPeriods=1, Threshold=1,
        ComparisonOperator="GreaterThanOrEqualToThreshold", TreatMissingData="missing",
        AlarmActions=[policy_arn],
    )
    print(f"Scalable target {RESOURCE_ID}: min 0, max {MAX_INSTANCES}")
    print("  policy 1: target tracking ApproximateBacklogSizePerInstance = 2 (scale out / in, down to 0)")
    print(f"  policy 2: step scaling +1 when alarm {FROM_ZERO_ALARM} fires (scale from 0)")


def remove():
    for p in aas.describe_scaling_policies(ServiceNamespace="sagemaker", ResourceId=RESOURCE_ID)["ScalingPolicies"]:
        aas.delete_scaling_policy(PolicyName=p["PolicyName"], ServiceNamespace="sagemaker",
                                  ResourceId=RESOURCE_ID, ScalableDimension=DIMENSION)
    aas.deregister_scalable_target(ServiceNamespace="sagemaker", ResourceId=RESOURCE_ID,
                                   ScalableDimension=DIMENSION)
    cw.delete_alarms(AlarmNames=[FROM_ZERO_ALARM])
    print("Auto scaling removed")


def latest(metric: str):
    now = datetime.now(timezone.utc)
    points = cw.get_metric_statistics(
        Namespace="AWS/SageMaker", MetricName=metric,
        Dimensions=[{"Name": "EndpointName", "Value": ENDPOINT_ASYNC}],
        StartTime=now - timedelta(minutes=5), EndTime=now, Period=60, Statistics=["Average"],
    )["Datapoints"]
    return max(points, key=lambda p: p["Timestamp"])["Average"] if points else None


def watch(minutes: float):
    sm = client("sagemaker")
    print(f"{'time':>6}  {'status':<10} {'instances':>9} {'backlog':>8}  scaling activity")
    def activities():
        return aas.describe_scaling_activities(ServiceNamespace="sagemaker", ResourceId=RESOURCE_ID,
                                               MaxResults=5)["ScalingActivities"]

    seen = {a["ActivityId"] for a in activities()}  # only print activities that happen from now on
    t0 = time.time()
    while time.time() - t0 < minutes * 60:
        desc = sm.describe_endpoint(EndpointName=ENDPOINT_ASYNC)
        variant = desc["ProductionVariants"][0]
        backlog = latest("ApproximateBacklogSize")
        new = [a for a in reversed(activities()) if a["ActivityId"] not in seen]
        seen.update(a["ActivityId"] for a in new)
        note = "; ".join(a["Description"] for a in new)
        print(f"{time.time() - t0:5.0f}s  {desc['EndpointStatus']:<10} "
              f"{variant.get('CurrentInstanceCount', 0):>4}/{variant.get('DesiredInstanceCount', 0):<4} "
              f"{'-' if backlog is None else f'{backlog:.0f}':>8}  {note}")
        time.sleep(30)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--remove", action="store_true")
    parser.add_argument("--watch", type=float, metavar="MINUTES")
    args = parser.parse_args()
    if args.remove:
        remove()
    elif args.watch:
        watch(args.watch)
    else:
        register()


if __name__ == "__main__":
    main()
