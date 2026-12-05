"""Call model_fn -> input_fn -> predict_fn -> output_fn on your laptop, exactly as the container would.

Debugging here takes seconds; debugging on an endpoint takes ~10 minutes per try and costs money.

Run from the project root (after download_model.py):  python 01-deploy-endpoint/test_handlers_local.py
"""
import importlib.util
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.utils import SAMPLES, make_payload  # noqa: E402

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "artifacts" / "vilt"

# Load code/inference.py by path ("code" is also a stdlib module name, so no plain import).
spec = importlib.util.spec_from_file_location("inference", HERE / "code" / "inference.py")
inference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inference)


def run(body, content_type="application/json"):
    """One request through the 4 hooks; returns the response string or the error message."""
    try:
        data = inference.input_fn(body, content_type)
        prediction = inference.predict_fn(data, model)
        response = inference.output_fn(prediction, "application/json")
        assert isinstance(response, str), "output_fn must return the JSON string only"
        json.loads(response)  # must be valid JSON, as the client will parse it
        return response
    except ValueError as e:
        return f"ERROR (would be 4xx): {e}"


if __name__ == "__main__":
    model = inference.model_fn(str(MODEL_DIR))

    cats = SAMPLES / "coco_000000039769.jpg"
    room = SAMPLES / "coco_000000000139.jpg"

    print("1) single request")
    print("  ", run(json.dumps(make_payload(cats, "How many cats are there?"))))

    print("2) batch request (list of 3)")
    batch = [
        make_payload(cats, "What animal is this?"),
        make_payload(room, "What room is this?"),
        make_payload(SAMPLES / "coco_000000000632.jpg", "Is there a bed?"),
    ]
    print("  ", run(json.dumps(batch).encode("utf-8")))  # bytes, like the real container

    print("3) invalid inputs")
    print("  ", run(json.dumps(make_payload(cats, "   "))))
    print("  ", run(json.dumps(make_payload(SAMPLES / "not_an_image.txt", "What is this?"))))
    print("  ", run("not json at all", "text/plain"))
