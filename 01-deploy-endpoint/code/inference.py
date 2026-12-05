"""SageMaker inference script for ViLT VQA.

The Hugging Face inference container imports this file and calls, for every request:

    model_fn(model_dir)                     once per worker, at startup
    input_fn(request_body, content_type)    bytes  -> python objects
    predict_fn(data, model)                 python -> predictions
    output_fn(prediction, accept)           predictions -> bytes

Same logic as 01-basic-vqa-api/app.py in the FastAPI repo, split into these 4 hooks.

Request (application/json), one item or a list of items (batch):
    {"image": "<base64 jpg/png>", "question": "How many cats are there?"}
Response:
    {"answer": "2", "score": 0.95, "latency_ms": 85.1}                       for one item
    {"predictions": [{"answer": ..., "score": ...}, ...], "latency_ms": ...}  for a list
"""
import base64
import binascii
import io
import json
import logging
import time

import torch
from PIL import Image
from transformers import ViltForQuestionAnswering, ViltProcessor

logger = logging.getLogger(__name__)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_BATCH = 32
MAX_QUESTION_CHARS = 200
MODEL_VERSION = "v1-vilt"  # returned in every response: shows which version answered (part 02)


def model_fn(model_dir, context=None):
    # model_dir is where SageMaker extracted model.tar.gz (/opt/ml/model).
    # Weights come from the archive, not from the Hugging Face Hub: no internet needed.
    logger.info("Loading ViLT from %s on %s", model_dir, DEVICE)
    processor = ViltProcessor.from_pretrained(model_dir)
    model = ViltForQuestionAnswering.from_pretrained(model_dir).to(DEVICE)
    model.eval()
    return {"processor": processor, "model": model}


def _decode_image(b64: str) -> Image.Image:
    try:
        raw = base64.b64decode(b64, validate=True)
        return Image.open(io.BytesIO(raw)).convert("RGB")
    except (binascii.Error, ValueError, OSError):
        raise ValueError("could not decode image (expected base64 of a jpg/png file)")


def input_fn(request_body, request_content_type="application/json", context=None):
    # Any exception raised here becomes a 4xx error for the client.
    if request_content_type != "application/json":
        raise ValueError(f"unsupported content type {request_content_type}, use application/json")
    if isinstance(request_body, (bytes, bytearray)):
        request_body = request_body.decode("utf-8")

    data = json.loads(request_body)
    is_batch = isinstance(data, list)
    items = data if is_batch else [data]
    if not items or len(items) > MAX_BATCH:
        raise ValueError(f"send between 1 and {MAX_BATCH} items")

    images, questions = [], []
    for i, item in enumerate(items):
        question = str(item.get("question", "")).strip()
        if not question:
            raise ValueError(f"item {i}: question must not be empty")
        if len(question) > MAX_QUESTION_CHARS:
            raise ValueError(f"item {i}: question longer than {MAX_QUESTION_CHARS} characters")
        if "image" not in item:
            raise ValueError(f"item {i}: missing 'image' (base64)")
        images.append(_decode_image(item["image"]))
        questions.append(question)

    return {"images": images, "questions": questions, "is_batch": is_batch}


def predict_fn(data, model, context=None):
    processor, vilt = model["processor"], model["model"]

    t0 = time.perf_counter()
    # One forward pass for the whole list: images are resized/padded, questions padded.
    inputs = processor(
        data["images"], data["questions"], return_tensors="pt", padding=True, truncation=True
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    with torch.no_grad():
        logits = vilt(**inputs).logits
    probs = torch.softmax(logits, dim=-1)
    scores, idxs = probs.max(dim=-1)
    latency_ms = (time.perf_counter() - t0) * 1000

    predictions = [
        {"answer": vilt.config.id2label[i.item()], "score": round(s.item(), 4)}
        for s, i in zip(scores, idxs)
    ]
    logger.info("batch=%d latency_ms=%.1f", len(predictions), latency_ms)
    return {"predictions": predictions, "latency_ms": round(latency_ms, 1), "is_batch": data["is_batch"]}


def output_fn(prediction, accept="application/json", context=None):
    # Return only the body. The Hugging Face container sends it as-is; returning a
    # (body, content_type) tuple, as in the generic SageMaker toolkit, would be JSON-encoded as a list.
    if prediction["is_batch"]:
        body = {"predictions": prediction["predictions"], "latency_ms": prediction["latency_ms"]}
    else:
        body = {**prediction["predictions"][0], "latency_ms": prediction["latency_ms"]}
    body["model"] = MODEL_VERSION
    return json.dumps(body)
