"""FastAPI gateway in front of the SageMaker endpoint.

Same API as 01-basic-vqa-api/app.py in the FastAPI repo (POST /v1/vqa/predict, multipart image + question),
but the model no longer lives in this process: each request is forwarded to the SageMaker real-time
endpoint with boto3. FastAPI keeps the HTTP contract and validation; SageMaker does the model serving.

    Client ──multipart──▶ FastAPI gateway ──JSON (base64)──▶ SageMaker endpoint (ViLT)

Run (from this folder):
    uvicorn app:app --host 0.0.0.0 --port 8000
Env: SAGEMAKER_ENDPOINT (default vqa-vilt-rt), AWS_REGION (default us-east-1).
"""
import base64
import json
import os
import time
from contextlib import asynccontextmanager

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError, ConnectTimeoutError, ReadTimeoutError
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from schemas import VQAResponse

ENDPOINT_NAME = os.environ.get("SAGEMAKER_ENDPOINT", "vqa-vilt-rt")
REGION = os.environ.get("AWS_REGION", "us-east-1")
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # base64 adds ~33%; real-time payload limit is 25 MB


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Before: load ViLT here (~470 MB, needs torch). Now: only create boto3 clients.
    cfg = Config(connect_timeout=5, read_timeout=60, retries={"max_attempts": 2, "mode": "standard"})
    app.state.runtime = boto3.client("sagemaker-runtime", region_name=REGION, config=cfg)
    app.state.sm = boto3.client("sagemaker", region_name=REGION, config=cfg)
    print(f"Gateway ready: forwarding to endpoint {ENDPOINT_NAME} in {REGION}")
    yield


app = FastAPI(title="VQA Gateway (SageMaker)", lifespan=lifespan)


@app.get("/health")
def health():
    """Healthy only if the SageMaker endpoint behind us is InService."""
    try:
        status = app.state.sm.describe_endpoint(EndpointName=ENDPOINT_NAME)["EndpointStatus"]
    except ClientError:
        status = "NotFound"
    body = {"status": "ok" if status == "InService" else "unavailable",
            "endpoint": ENDPOINT_NAME, "endpoint_status": status}
    return JSONResponse(body, status_code=200 if status == "InService" else 503)


# Plain `def` (not async): boto3 is blocking, so FastAPI runs this in its thread pool
# and the event loop stays free for other requests.
@app.post("/v1/vqa/predict", response_model=VQAResponse)
def predict(image: UploadFile = File(...), question: str = Form(...)):
    # Same validation as the FastAPI repo: fail fast, before paying for an endpoint call.
    if not question.strip():
        raise HTTPException(400, "question must not be empty")
    if not (image.content_type or "").startswith("image/"):
        raise HTTPException(400, "file must be an image")
    raw = image.file.read()
    if not raw:
        raise HTTPException(400, "image file is empty")
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(413, f"image larger than {MAX_IMAGE_BYTES // (1024 * 1024)} MB")

    payload = {"image": base64.b64encode(raw).decode("utf-8"), "question": question}

    t0 = time.perf_counter()
    try:
        resp = app.state.runtime.invoke_endpoint(
            EndpointName=ENDPOINT_NAME,
            ContentType="application/json",
            Accept="application/json",
            Body=json.dumps(payload).encode("utf-8"),
        )
    except ClientError as e:
        raise _to_http_error(e)
    except (ConnectTimeoutError, ReadTimeoutError):
        raise HTTPException(504, "SageMaker endpoint timed out")
    endpoint_ms = (time.perf_counter() - t0) * 1000

    out = json.loads(resp["Body"].read())
    return VQAResponse(
        answer=out["answer"],
        score=out["score"],
        latency_ms=out["latency_ms"],
        endpoint=ENDPOINT_NAME,
        endpoint_latency_ms=round(endpoint_ms, 1),
    )


def _to_http_error(e: ClientError) -> HTTPException:
    """Translate SageMaker errors into HTTP errors the client understands."""
    code = e.response["Error"]["Code"]
    message = e.response["Error"].get("Message", "")

    if code == "ModelError":
        # The error came from our inference.py. 4xx = bad input (e.g. image cannot be decoded).
        status = e.response.get("OriginalStatusCode", 500)
        try:
            detail = json.loads(e.response.get("OriginalMessage", "{}")).get("message", message)
        except json.JSONDecodeError:
            detail = message
        return HTTPException(400 if 400 <= status < 500 else 502, detail)
    if code == "ValidationError" and "not found" in message.lower():
        return HTTPException(503, f"SageMaker endpoint {ENDPOINT_NAME} not found (deleted or not deployed)")
    if code in ("ThrottlingException", "ServiceUnavailable", "ModelNotReadyException"):
        return HTTPException(503, f"SageMaker endpoint busy: {code}")
    return HTTPException(502, f"SageMaker error {code}: {message}")
