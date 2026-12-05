"""Small helpers shared by the client scripts."""
import base64
import json
import time
from contextlib import contextmanager
from pathlib import Path

from botocore.config import Config

from common.config import SESSION

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"

# Fail fast instead of hanging when the network is slow.
_CLIENT_CONFIG = Config(connect_timeout=10, read_timeout=70, retries={"max_attempts": 3})


def client(service: str):
    """boto3 client in the project region, e.g. client('sagemaker')."""
    return SESSION.client(service, config=_CLIENT_CONFIG)


def encode_image(path) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode("utf-8")


def make_payload(image_path, question: str) -> dict:
    """Request body accepted by our inference.py: {"image": <base64>, "question": "..."}."""
    return {"image": encode_image(image_path), "question": question}


def to_json_bytes(obj) -> bytes:
    return json.dumps(obj).encode("utf-8")


def wait_endpoint(endpoint_name: str):
    """Block until the endpoint is InService (or raise if it fails)."""
    sm = client("sagemaker")
    print(f"Waiting for endpoint {endpoint_name} ...")
    sm.get_waiter("endpoint_in_service").wait(
        EndpointName=endpoint_name, WaiterConfig={"Delay": 30, "MaxAttempts": 60}
    )
    print("InService.")


@contextmanager
def timer(label: str = ""):
    """with timer('invoke'): ...  -> prints elapsed ms."""
    t0 = time.perf_counter()
    yield
    print(f"{label} {(time.perf_counter() - t0) * 1000:.1f} ms")
