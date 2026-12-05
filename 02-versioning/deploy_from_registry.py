"""Deploy a version from the Model Registry to the endpoint vqa-prod.

- First run: creates the endpoint.
- Next runs: updates it with a **blue/green deployment**, so the endpoint never goes down:
      blue  = fleet running the current version
      green = new fleet with the new version, created next to it
  Traffic moves blue -> green either all at once, or with a **canary** step first (part of the traffic for
  `--bake-seconds`, then the rest). Blue is deleted only at the end.
- With `--latency-slo-ms`, a CloudWatch alarm watches ModelLatency during the update; if it fires, SageMaker
  **rolls back automatically** to blue.

    python 02-versioning/deploy_from_registry.py --version v1                    # create vqa-prod with v1
    python 02-versioning/deploy_from_registry.py --strategy canary               # latest Approved (v2)
    python 02-versioning/deploy_from_registry.py --strategy canary --latency-slo-ms 1000
    python 02-versioning/deploy_from_registry.py --strategy all-at-once          # e.g. manual rollback

Run `python 02-versioning/traffic.py` in another terminal to watch which version answers.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.config import CPU_INSTANCE, ENDPOINT_PROD, ROLE_ARN  # noqa: E402
from common.utils import client  # noqa: E402

from registry import find_package, label, sm  # noqa: E402

VARIANT = "AllTraffic"
INSTANCE_COUNT = 2  # a canary may use at most 50% of the instances: with 2, the canary is 1 instance
ALARM_NAME = f"{ENDPOINT_PROD}-model-latency-slo"


def create_latency_alarm(slo_ms: int):
    """Alarm if any request in a 1-minute window took longer than the SLO (ModelLatency is in microseconds)."""
    client("cloudwatch").put_metric_alarm(
        AlarmName=ALARM_NAME,
        AlarmDescription=f"Max ModelLatency of {ENDPOINT_PROD} above {slo_ms} ms",
        Namespace="AWS/SageMaker",
        MetricName="ModelLatency",
        Dimensions=[{"Name": "EndpointName", "Value": ENDPOINT_PROD}, {"Name": "VariantName", "Value": VARIANT}],
        Statistic="Maximum",
        Period=60,
        EvaluationPeriods=1,
        Threshold=slo_ms * 1000,
        ComparisonOperator="GreaterThanThreshold",
        TreatMissingData="notBreaching",
    )
    print(f"Alarm {ALARM_NAME}: Max ModelLatency > {slo_ms} ms over 1 min -> automatic rollback")


def deployment_config(strategy: str, bake_seconds: int, with_alarm: bool) -> dict:
    if strategy == "canary":
        routing = {
            "Type": "CANARY",
            "CanarySize": {"Type": "INSTANCE_COUNT", "Value": 1},  # 1 of 2 instances = 50% of traffic
            "WaitIntervalInSeconds": bake_seconds,                  # "baking": watch the canary
        }
    else:
        routing = {"Type": "ALL_AT_ONCE", "WaitIntervalInSeconds": 0}
    config = {"BlueGreenUpdatePolicy": {
        "TrafficRoutingConfiguration": routing,
        "TerminationWaitInSeconds": 60,          # keep blue 1 more minute after the switch, just in case
        "MaximumExecutionTimeoutInSeconds": 3600,
    }}
    if with_alarm:
        config["AutoRollbackConfiguration"] = {"Alarms": [{"AlarmName": ALARM_NAME}]}
    return config


def watch(config_name: str):
    """Print status changes until the update finishes, then say whether the new config is live."""
    last, t0 = None, time.time()
    while True:
        desc = sm.describe_endpoint(EndpointName=ENDPOINT_PROD)
        status = desc["EndpointStatus"]
        if status != last:
            print(f"  [{(time.time() - t0) / 60:4.1f} min] {status}")
            last = status
        if status in ("InService", "Failed"):
            break
        time.sleep(15)
    if desc["EndpointConfigName"] == config_name:
        print(f"Live: {desc['EndpointConfigName']}")
    else:
        print(f"ROLLED BACK: endpoint still runs {desc['EndpointConfigName']}")
        if desc.get("FailureReason"):
            print(f"Reason: {desc['FailureReason']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", help="v1/v2; default: newest Approved package")
    parser.add_argument("--strategy", choices=["canary", "all-at-once"], default="canary")
    parser.add_argument("--bake-seconds", type=int, default=300)
    parser.add_argument("--latency-slo-ms", type=int, help="create a latency alarm and roll back if it fires")
    args = parser.parse_args()

    package = find_package(args.version)
    if package["ModelApprovalStatus"] != "Approved":
        sys.exit(f"{label(package)} is {package['ModelApprovalStatus']}: only Approved packages can be deployed")
    version = label(package)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    print(f"Deploying {version} (package #{package['ModelPackageVersion']}) to {ENDPOINT_PROD}")

    # A SageMaker Model can point to a Model Package instead of an image + S3 path.
    model_name = f"vqa-{version}-{stamp}"
    sm.create_model(ModelName=model_name, ExecutionRoleArn=ROLE_ARN,
                    PrimaryContainer={"ModelPackageName": package["ModelPackageArn"]})
    config_name = f"vqa-prod-{version}-{stamp}"
    sm.create_endpoint_config(
        EndpointConfigName=config_name,
        ProductionVariants=[{"VariantName": VARIANT, "ModelName": model_name, "InstanceType": CPU_INSTANCE,
                             "InitialInstanceCount": INSTANCE_COUNT}],
    )
    print(f"  Model {model_name}\n  EndpointConfig {config_name} ({CPU_INSTANCE} x{INSTANCE_COUNT})")

    exists = bool(sm.list_endpoints(NameContains=ENDPOINT_PROD)["Endpoints"])
    if not exists:
        sm.create_endpoint(EndpointName=ENDPOINT_PROD, EndpointConfigName=config_name)
        print("Creating endpoint (no blue/green on the first deployment)")
    else:
        current = sm.describe_endpoint(EndpointName=ENDPOINT_PROD)["EndpointConfigName"]
        print(f"Blue/green update: {current} -> {config_name}, strategy={args.strategy}"
              + (f", canary bake {args.bake_seconds}s" if args.strategy == "canary" else ""))
        if args.latency_slo_ms:
            create_latency_alarm(args.latency_slo_ms)
        sm.update_endpoint(
            EndpointName=ENDPOINT_PROD,
            EndpointConfigName=config_name,
            DeploymentConfig=deployment_config(args.strategy, args.bake_seconds, bool(args.latency_slo_ms)),
        )
    watch(config_name)


if __name__ == "__main__":
    main()
