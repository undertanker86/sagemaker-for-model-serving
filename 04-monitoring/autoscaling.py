"""Auto scaling for the real-time endpoint: 1..4 instances, target tracking on requests per instance.

    python 04-monitoring/autoscaling.py --target 250       # metric 1: invocations per instance per minute
    python 04-monitoring/autoscaling.py --concurrency 4    # metric 2: concurrent requests per instance, 10 s data
    python 04-monitoring/autoscaling.py --status         # policy, its CloudWatch alarms, recent scaling activity
    python 04-monitoring/autoscaling.py --remove         # back to a fixed instance count

How target tracking works:
    - Application Auto Scaling watches SageMakerVariantInvocationsPerInstance (requests per minute per instance).
    - It creates two CloudWatch alarms for us:
        AlarmHigh: metric > target for 3 consecutive minutes   -> add instances
        AlarmLow : metric < 90% of target for 15 minutes       -> remove instances (slowly, to avoid flapping)
    - New instances need a few minutes (start, pull image, load model) before they take traffic.
The target comes from the ramp load test: the rate one instance sustains with an acceptable P95, with a margin.

Two metrics (README, section "A better metric"):
    SageMakerVariantInvocationsPerInstance                    requests COMPLETED per minute. A saturated instance
                                                              cannot complete more, so the queue behind it is invisible.
    SageMakerVariantConcurrentRequestsPerModelHighResolution  requests INSIDE the endpoint right now (running or
                                                              queued), every 10 s: sees the real demand, reacts sooner.
"""
import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.config import ENDPOINT_RT  # noqa: E402
from common.utils import client  # noqa: E402

MIN_INSTANCES, MAX_INSTANCES = 1, 4  # account quota for ml.m5.xlarge endpoints is 16
POLICY = "vqa-rt-target-tracking"
METRICS = {
    "invocations": "SageMakerVariantInvocationsPerInstance",
    "concurrency": "SageMakerVariantConcurrentRequestsPerModelHighResolution",
}


def resource_id(endpoint):
    return f"endpoint/{endpoint}/variant/AllTraffic"


DIMENSION = "sagemaker:variant:DesiredInstanceCount"


def register(endpoint, target, metric, scale_in_cooldown=300):
    aas = client("application-autoscaling")
    aas.register_scalable_target(ServiceNamespace="sagemaker", ResourceId=resource_id(endpoint),
                                 ScalableDimension=DIMENSION, MinCapacity=MIN_INSTANCES, MaxCapacity=MAX_INSTANCES)
    aas.put_scaling_policy(
        PolicyName=POLICY, ServiceNamespace="sagemaker", ResourceId=resource_id(endpoint),
        ScalableDimension=DIMENSION, PolicyType="TargetTrackingScaling",
        TargetTrackingScalingPolicyConfiguration={
            "TargetValue": float(target),
            "PredefinedMetricSpecification": {"PredefinedMetricType": METRICS[metric]},
            "ScaleOutCooldown": 60,    # s to wait after adding capacity before adding more
            "ScaleInCooldown": scale_in_cooldown,  # s to wait after removing capacity before removing more
        },
    )
    print(f"Registered {endpoint}: {MIN_INSTANCES}..{MAX_INSTANCES} instances, target {target} on {METRICS[metric]}, "
          f"scale-in cooldown {scale_in_cooldown} s")
    status(endpoint)


def status(endpoint):
    aas = client("application-autoscaling")
    rid = resource_id(endpoint)
    targets = aas.describe_scalable_targets(ServiceNamespace="sagemaker", ResourceIds=[rid])["ScalableTargets"]
    if not targets:
        print("No auto scaling registered.")
        return
    t = targets[0]
    print(f"scalable target: min {t['MinCapacity']}, max {t['MaxCapacity']}")
    for p in aas.describe_scaling_policies(ServiceNamespace="sagemaker", ResourceId=rid)["ScalingPolicies"]:
        cfg = p["TargetTrackingScalingPolicyConfiguration"]
        print(f"policy {p['PolicyName']}: target {cfg['TargetValue']:g} on "
              f"{cfg['PredefinedMetricSpecification']['PredefinedMetricType']}, "
              f"cooldown out {cfg.get('ScaleOutCooldown')} s / in {cfg.get('ScaleInCooldown')} s")
        # The alarms Application Auto Scaling created: how long the metric must stay above/below the threshold.
        names = [a["AlarmName"] for a in p.get("Alarms", [])]
        for a in client("cloudwatch").describe_alarms(AlarmNames=names)["MetricAlarms"] if names else []:
            kind = "AlarmHigh (scale out)" if "AlarmHigh" in a["AlarmName"] else "AlarmLow  (scale in) "
            stat = a.get("Statistic") or a.get("ExtendedStatistic") or "metric math"
            period = a.get("Period") or a.get("Metrics", [{}])[0].get("MetricStat", {}).get("Period")
            need = a.get("DatapointsToAlarm", a["EvaluationPeriods"])
            print(f"  {kind}: {a['ComparisonOperator']} {a['Threshold']:g}, {need} of {a['EvaluationPeriods']} "
                  f"datapoints x {period} s ({stat}), state {a['StateValue']}")
    print("recent scaling activity:")
    for a in aas.describe_scaling_activities(ServiceNamespace="sagemaker", ResourceId=rid,
                                             MaxResults=10)["ScalingActivities"]:
        print(f"  {a['StartTime']:%H:%M:%S}  {a['StatusCode']:<11} {a['Description']}")


def remove(endpoint, quiet=False):
    aas = client("application-autoscaling")
    rid = resource_id(endpoint)
    try:
        aas.delete_scaling_policy(PolicyName=POLICY, ServiceNamespace="sagemaker", ResourceId=rid,
                                  ScalableDimension=DIMENSION)
    except aas.exceptions.ObjectNotFoundException:
        pass
    try:
        aas.deregister_scalable_target(ServiceNamespace="sagemaker", ResourceId=rid, ScalableDimension=DIMENSION)
    except aas.exceptions.ObjectNotFoundException:
        pass
    if not quiet:
        print(f"Auto scaling removed from {endpoint}; the instance count stays where it is now.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default=ENDPOINT_RT)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--target", type=int, help="invocations per instance per minute")
    group.add_argument("--concurrency", type=int, help="concurrent requests per instance (high resolution)")
    group.add_argument("--status", action="store_true")
    group.add_argument("--remove", action="store_true")
    parser.add_argument("--scale-in-cooldown", type=int, default=300, help="seconds between two scale-in actions")
    args = parser.parse_args()
    if args.target:
        register(args.endpoint, args.target, "invocations", args.scale_in_cooldown)
    elif args.concurrency:
        remove(args.endpoint, quiet=True)  # one policy at a time
        register(args.endpoint, args.concurrency, "concurrency", args.scale_in_cooldown)
    elif args.status:
        status(args.endpoint)
    else:
        remove(args.endpoint)


if __name__ == "__main__":
    main()
