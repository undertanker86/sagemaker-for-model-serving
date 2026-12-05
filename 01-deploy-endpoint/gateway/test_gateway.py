"""Send normal and invalid requests to the gateway and print the responses.

Start the gateway first (uvicorn app:app --port 8000), then:  python test_gateway.py
"""
from pathlib import Path

import requests

URL = "http://localhost:8000"
SAMPLES = Path(__file__).resolve().parents[2] / "samples"


def post(image_path, question, content_type="image/jpeg"):
    with open(image_path, "rb") as f:
        r = requests.post(f"{URL}/v1/vqa/predict",
                          files={"image": (Path(image_path).name, f, content_type)},
                          data={"question": question}, timeout=90)
    return r.status_code, r.json()


if __name__ == "__main__":
    r = requests.get(f"{URL}/health", timeout=30)
    print("GET /health ->", r.status_code, r.json())

    print("\nValid requests")
    for image, q in [("coco_000000039769.jpg", "How many cats are there?"),
                     ("coco_000000000139.jpg", "What room is this?"),
                     ("coco_000000000632.jpg", "Is there a bed?")]:
        print(f"  {q:<28} ->", *post(SAMPLES / image, q))

    print("\nInvalid requests")
    print("  blank question              ->", *post(SAMPLES / "coco_000000039769.jpg", "   "))
    print("  text file as text/plain     ->", *post(SAMPLES / "not_an_image.txt", "What?", "text/plain"))
    # Passes the gateway check (content type says image) but the endpoint cannot decode it:
    print("  text file sent as image/png ->", *post(SAMPLES / "not_an_image.txt", "What?", "image/png"))
