"""Build a small, fixed evaluation set from the VQA v2 validation split (COCO val2014 images).

Output: 02-versioning/eval/vqa_eval.jsonl  (one question per line, with its 10 human answers)
        02-versioning/artifacts/eval_images/  (the ~100 COCO images, downloaded once)

Data: VQA v2 (https://visualqa.org), annotations under CC BY 4.0; images from COCO (https://cocodataset.org),
Flickr photos under Creative Commons licenses. Used here for teaching.
Note: ViLT and BLIP were both fine-tuned on VQA v2 train+val, so accuracies on this set are optimistic.
The point is to compare v1 and v2 with the same data and the same metric, not to report a benchmark.

Run from the project root:  python 02-versioning/prepare_eval_set.py [--n 100] [--types yes/no number other]
"""
import argparse
import json
import random
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW_DIR = HERE / "artifacts" / "vqav2"
IMG_DIR = HERE / "artifacts" / "eval_images"
OUT_FILE = HERE / "eval" / "vqa_eval.jsonl"

VQA_URL = "https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/{}"
QUESTIONS_ZIP = "v2_Questions_Val_mscoco.zip"
ANSWERS_ZIP = "v2_Annotations_Val_mscoco.zip"
COCO_URL = "http://images.cocodataset.org/val2014/COCO_val2014_{:012d}.jpg"

# Scenario: our app mostly receives yes/no questions ("Is there a dog?", "Is the light red?"),
# so the evaluation set only keeps that answer type. Use --types to add "number" / "other".
DEFAULT_TYPES = ["yes/no"]
SEED = 42


def download(url: str, path: Path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"  downloading {url}")
        urllib.request.urlretrieve(url, path)


def read_json_from_zip(path: Path) -> dict:
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.endswith(".json"))
        return json.loads(z.read(name))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--types", nargs="+", default=DEFAULT_TYPES, choices=["yes/no", "number", "other"])
    args = parser.parse_args()

    print("1) VQA v2 val annotations")
    for name in (QUESTIONS_ZIP, ANSWERS_ZIP):
        download(VQA_URL.format(name), RAW_DIR / name)
    questions = {q["question_id"]: q for q in read_json_from_zip(RAW_DIR / QUESTIONS_ZIP)["questions"]}
    annotations = read_json_from_zip(RAW_DIR / ANSWERS_ZIP)["annotations"]
    print(f"  {len(questions):,} questions on {len({a['image_id'] for a in annotations}):,} images")

    print("2) Sample (fixed seed, one question per image)")
    by_type = defaultdict(list)
    for a in annotations:
        by_type[a["answer_type"]].append(a)
    rng = random.Random(SEED)
    picked, used_images = [], set()
    mix = {t: 1 / len(args.types) for t in args.types}
    for answer_type, share in mix.items():
        pool = sorted(by_type[answer_type], key=lambda a: a["question_id"])
        rng.shuffle(pool)
        want = round(args.n * share)
        for a in pool:
            if len([p for p in picked if p["answer_type"] == answer_type]) == want:
                break
            if a["image_id"] not in used_images:
                picked.append(a)
                used_images.add(a["image_id"])

    print(f"3) Download {len(picked)} COCO images")
    rows = []
    for a in picked:
        url = COCO_URL.format(a["image_id"])
        image_path = IMG_DIR / Path(url).name
        download(url, image_path)
        rows.append({
            "question_id": a["question_id"],
            "image_id": a["image_id"],
            "image_url": url,
            "image_file": image_path.name,
            "question": questions[a["question_id"]]["question"],
            "answer_type": a["answer_type"],
            "answers": [x["answer"] for x in a["answers"]],  # 10 human answers
            "multiple_choice_answer": a["multiple_choice_answer"],
        })

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    counts = defaultdict(int)
    for r in rows:
        counts[r["answer_type"]] += 1
    print(f"Saved {len(rows)} questions to {OUT_FILE}: {dict(counts)}")


if __name__ == "__main__":
    main()
