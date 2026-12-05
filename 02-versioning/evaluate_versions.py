"""Evaluate model versions on the same evaluation set, locally (no endpoint, no cost).

Each version is run through its own inference.py (input_fn -> predict_fn -> output_fn), one request at a time,
exactly as the endpoint would. Results go to 02-versioning/results/eval_<version>.json and are attached to the
model package in the Model Registry (register_models.py), so approval is based on numbers.

Metric: VQA accuracy = min(#humans who gave that answer / 3, 1), after the usual answer normalization.

Run from the project root (after prepare_eval_set.py and the downloads):
    python 02-versioning/evaluate_versions.py               # v1 and v2
    python 02-versioning/evaluate_versions.py --versions v2 --limit 20
"""
import argparse
import importlib.util
import json
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from common.utils import make_payload  # noqa: E402

HERE = Path(__file__).resolve().parent
EVAL_FILE = HERE / "eval" / "vqa_eval.jsonl"
IMG_DIR = HERE / "artifacts" / "eval_images"
RESULTS_DIR = HERE / "results"

VERSIONS = {
    "v1": {"name": "vilt", "code": ROOT / "01-deploy-endpoint" / "code" / "inference.py",
           "model_dir": ROOT / "01-deploy-endpoint" / "artifacts" / "vilt"},
    "v2": {"name": "blip", "code": HERE / "code_blip" / "inference.py",
           "model_dir": HERE / "artifacts" / "blip"},
}

# --- VQA answer normalization (simplified from the official VQA evaluation script) ---
_NUMBERS = {"none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
            "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
_ARTICLES = {"a", "an", "the"}


def normalize(answer: str) -> str:
    answer = answer.lower().replace("\n", " ").replace("\t", " ").strip()
    answer = re.sub(r"(?<!\d)\.(?!\d)", "", answer)       # drop periods, keep decimals
    answer = re.sub(r"[;/\[\]\"{}()=+\\_\-><@`,?!*#%^&$|~']", " ", answer)
    words = [_NUMBERS.get(w, w) for w in answer.split() if w not in _ARTICLES]
    return " ".join(words)


def vqa_accuracy(prediction: str, human_answers: list[str]) -> float:
    pred = normalize(prediction)
    matches = sum(normalize(a) == pred for a in human_answers)
    return min(matches / 3, 1.0)


def load_inference(path: Path):
    spec = importlib.util.spec_from_file_location(f"inference_{path.parent.name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluate(version: str, rows: list[dict]) -> dict:
    cfg = VERSIONS[version]
    inference = load_inference(cfg["code"])
    print(f"\n[{version}] loading {cfg['name']} from {cfg['model_dir']}")
    model = inference.model_fn(str(cfg["model_dir"]))

    per_type, latencies, samples = defaultdict(list), [], []
    for i, row in enumerate(rows, 1):
        body = json.dumps(make_payload(IMG_DIR / row["image_file"], row["question"]))
        t0 = time.perf_counter()
        out = json.loads(inference.output_fn(inference.predict_fn(inference.input_fn(body), model)))
        latencies.append((time.perf_counter() - t0) * 1000)  # includes image decoding, like the endpoint
        acc = vqa_accuracy(out["answer"], row["answers"])
        per_type[row["answer_type"]].append(acc)
        samples.append({"question_id": row["question_id"], "question": row["question"],
                        "prediction": out["answer"], "score": out["score"],
                        "ground_truth": row["multiple_choice_answer"], "accuracy": round(acc, 3)})
        if i % 20 == 0 or i == len(rows):
            print(f"  {i}/{len(rows)}")

    all_acc = [a for accs in per_type.values() for a in accs]
    latencies.sort()
    return {
        "version": version,
        "model": cfg["name"],
        "n": len(rows),
        "accuracy": round(statistics.mean(all_acc), 4),
        "accuracy_by_type": {t: round(statistics.mean(a), 4) for t, a in sorted(per_type.items())},
        "latency_ms_mean": round(statistics.mean(latencies), 1),
        "latency_ms_p95": round(latencies[int(0.95 * (len(latencies) - 1))], 1),
        "device": "local-cpu",
        "eval_set": EVAL_FILE.name,
        "samples": samples,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--versions", nargs="+", default=["v1", "v2"], choices=list(VERSIONS))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    rows = [json.loads(line) for line in open(EVAL_FILE, encoding="utf-8")][: args.limit]
    RESULTS_DIR.mkdir(exist_ok=True)

    results = []
    for version in args.versions:
        res = evaluate(version, rows)
        (RESULTS_DIR / f"eval_{version}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        results.append(res)

    types = sorted({t for r in results for t in r["accuracy_by_type"]})  # only the types in the eval set
    print(f"\n{'version':<8} {'model':<6} {'accuracy':>9} " + " ".join(f"{t:>8}" for t in types)
          + f" {'mean ms':>9} {'p95 ms':>8}")
    for r in results:
        by_type = " ".join(f"{r['accuracy_by_type'].get(t, 0):>8.3f}" for t in types)
        print(f"{r['version']:<8} {r['model']:<6} {r['accuracy']:>9.3f} {by_type} "
              f"{r['latency_ms_mean']:>9.1f} {r['latency_ms_p95']:>8.1f}")
    print(f"\nSaved to {RESULTS_DIR}/eval_<version>.json (n={len(rows)}, same questions for every version)")

    if len(results) == 2:
        disagree = [(a, b) for a, b in zip(results[0]["samples"], results[1]["samples"])
                    if normalize(a["prediction"]) != normalize(b["prediction"])]
        print(f"\nv1 and v2 disagree on {len(disagree)}/{len(rows)} questions, e.g.:")
        for a, b in disagree[:5]:
            print(f"  {a['question']:<45} v1={a['prediction']!r:<14} v2={b['prediction']!r:<14} "
                  f"truth={a['ground_truth']!r}")


if __name__ == "__main__":
    main()
