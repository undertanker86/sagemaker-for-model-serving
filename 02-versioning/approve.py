"""Change the approval status of a registered version (the "gate" before deployment).

    python 02-versioning/approve.py v1 --reason "baseline in production"
    python 02-versioning/approve.py v2 --reason "better on yes/no questions"
    python 02-versioning/approve.py v2 --reject --reason "too slow in production"

deploy_from_registry.py only deploys Approved packages; rejecting the newest one makes the previous
Approved version the "latest Approved" again (this is how a manual rollback works).
"""
import argparse

from registry import find_package, label, print_table, sm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("version", help="our label, e.g. v1 or v2")
    parser.add_argument("--reject", action="store_true")
    parser.add_argument("--reason", default="")
    args = parser.parse_args()

    package = find_package(args.version)
    status = "Rejected" if args.reject else "Approved"
    sm.update_model_package(
        ModelPackageArn=package["ModelPackageArn"],
        ModelApprovalStatus=status,
        ApprovalDescription=args.reason or status,
    )
    print(f"{label(package)} (package #{package['ModelPackageVersion']}): "
          f"{package['ModelApprovalStatus']} -> {status}")
    print_table()


if __name__ == "__main__":
    main()
