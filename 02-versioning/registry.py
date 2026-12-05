"""Small helpers around the SageMaker Model Registry, shared by register/approve/deploy scripts.

Vocabulary:
    Model Package Group  = one model "family" (vqa-models), holds every version
    Model Package        = one registered version: container image + model.tar.gz + metadata + metrics
                           + approval status (PendingManualApproval / Approved / Rejected)
Each package gets an auto-incremented ModelPackageVersion (1, 2, 3...). We also store our own label
("v1", "v2") in CustomerMetadataProperties so scripts can say `--version v2`.
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.config import MODEL_PACKAGE_GROUP  # noqa: E402
from common.utils import client  # noqa: E402

sm = client("sagemaker")


def list_packages(status: str | None = None) -> list[dict]:
    """All packages of the group, newest first, with their metadata (one describe call each)."""
    kwargs = {"ModelPackageGroupName": MODEL_PACKAGE_GROUP, "SortBy": "CreationTime", "SortOrder": "Descending"}
    if status:
        kwargs["ModelApprovalStatus"] = status
    summaries = []
    for page in sm.get_paginator("list_model_packages").paginate(**kwargs):
        summaries += page["ModelPackageSummaryList"]
    return [sm.describe_model_package(ModelPackageName=s["ModelPackageArn"]) for s in summaries]


def find_package(version: str | None = None) -> dict:
    """Package with our label `version` (e.g. 'v2'), or the newest Approved one if version is None."""
    if version is None:
        approved = list_packages("Approved")
        if not approved:
            sys.exit(f"No Approved package in {MODEL_PACKAGE_GROUP}: run approve.py first")
        return approved[0]
    for p in list_packages():
        if p.get("CustomerMetadataProperties", {}).get("version") == version:
            return p
    sys.exit(f"No package with version={version} in {MODEL_PACKAGE_GROUP}: run register_models.py first")


def label(package: dict) -> str:
    return package.get("CustomerMetadataProperties", {}).get("version", "?")


def print_table():
    packages = list_packages()
    print(f"\nModel Package Group: {MODEL_PACKAGE_GROUP}")
    print(f"  {'#':<3} {'label':<6} {'model':<6} {'status':<22} {'acc yes/no':>10} {'mean ms':>8}  description")
    for p in reversed(packages):  # oldest first, like a version history
        meta = p.get("CustomerMetadataProperties", {})
        print(f"  {p['ModelPackageVersion']:<3} {meta.get('version', '?'):<6} {meta.get('model', '?'):<6} "
              f"{p['ModelApprovalStatus']:<22} {meta.get('accuracy_yes_no', '-'):>10} "
              f"{meta.get('latency_ms_mean', '-'):>8}  {p.get('ApprovalDescription', '')}")
