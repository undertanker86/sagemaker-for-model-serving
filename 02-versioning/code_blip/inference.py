"""SageMaker inference script for BLIP VQA (model v2).

Same request/response format as v1 (ViLT, 01-deploy-endpoint/code/inference.py), so clients do not change
when the endpoint switches version:

    {"image": "<base64>", "question": "..."}  -> {"answer": "...", "score": 0.9, "latency_ms": ..., "model": "v2-blip"}
    [{"image": ..., "question": ...}, ...]      -> {"predictions": [...], "latency_ms": ..., "model": "v2-blip"}

Difference with ViLT: ViLT *classifies* into a fixed list of 3,129 answers; BLIP *generates* the answer text
token by token (logic from 02-async-jobs/app.py of the FastAPI repo). Slower, but not limited to a fixed list.
score = probability of the generated sequence (product of its token probabilities).
"""
import base64
import binascii
import io
import json
import logging
import time

import torch
from PIL import Image
from transformers import BlipForQuestionAnswering, BlipProcessor

logger = logging.getLogger(__name__)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_BATCH = 32
MAX_QUESTION_CHARS = 200
MAX_NEW_TOKENS = 10  # VQA answers are short ("2", "dining room", "yes")
MODEL_VERSION = "v2-blip"


def model_fn(model_dir, context=None):
    logger.info("Loading BLIP from %s on %s", model_dir, DEVICE)
    processor = BlipProcessor.from_pretrained(model_dir)
    model = BlipForQuestionAnswering.from_pretrained(model_dir).to(DEVICE)
    model.eval()
    return {"processor": processor, "model": model}


def _decode_image(b64: str) -> Image.Image:
    try:
        raw = base64.b64decode(b64, validate=True)
        return Image.open(io.BytesIO(raw)).convert("RGB")
    except (binascii.Error, ValueError, OSError):
        raise ValueError("could not decode image (expected base64 of a jpg/png file)")


def input_fn(request_body, request_content_type="application/json", context=None):
    # Identical to v1: same contract, same validation.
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
    processor, blip = model["processor"], model["model"]

    t0 = time.perf_counter()
    inputs = processor(data["images"], data["questions"], return_tensors="pt", padding=True)
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    with torch.no_grad():
        out = blip.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            output_scores=True,
            return_dict_in_generate=True,
        )
    answers = processor.batch_decode(out.sequences, skip_special_tokens=True)
    # Log-probability of each generated token -> probability of the whole answer.
    token_logprobs = blip.text_decoder.compute_transition_scores(
        out.sequences, out.scores, normalize_logits=True
    )
    # In a batch, short answers are padded after their EOS token: ignore those positions.
    generated = out.sequences[:, -token_logprobs.shape[1]:]
    keep = generated != processor.tokenizer.pad_token_id
    token_logprobs = torch.where(keep, torch.nan_to_num(token_logprobs, neginf=0.0), 0.0)
    scores = token_logprobs.sum(dim=-1).exp()
    latency_ms = (time.perf_counter() - t0) * 1000

    predictions = [
        {"answer": a.strip(), "score": round(s.item(), 4)} for a, s in zip(answers, scores)
    ]
    logger.info("model=%s batch=%d latency_ms=%.1f", MODEL_VERSION, len(predictions), latency_ms)
    return {"predictions": predictions, "latency_ms": round(latency_ms, 1), "is_batch": data["is_batch"]}


def output_fn(prediction, accept="application/json", context=None):
    # Body only (Hugging Face container), same shape as v1.
    if prediction["is_batch"]:
        body = {"predictions": prediction["predictions"], "latency_ms": prediction["latency_ms"]}
    else:
        body = {**prediction["predictions"][0], "latency_ms": prediction["latency_ms"]}
    body["model"] = MODEL_VERSION  # "v2-blip": shows which version answered during a canary
    return json.dumps(body)
