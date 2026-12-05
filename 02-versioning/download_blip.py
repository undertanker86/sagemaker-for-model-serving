"""Download BLIP VQA (model v2) and save it with save_pretrained, like 01-deploy-endpoint/download_model.py.

Run from the project root:  python 02-versioning/download_blip.py
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from transformers import BlipForQuestionAnswering, BlipProcessor  # noqa: E402

from common.config import BLIP_HF_ID  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "artifacts" / "blip"


def main():
    print(f"Downloading {BLIP_HF_ID} (~1.5 GB) ...")
    # token=False: public model; an expired cached token would cause a 401.
    BlipProcessor.from_pretrained(BLIP_HF_ID, token=False).save_pretrained(OUT_DIR)
    BlipForQuestionAnswering.from_pretrained(BLIP_HF_ID, token=False).save_pretrained(OUT_DIR)

    print(f"Saved to {OUT_DIR}:")
    for f in sorted(OUT_DIR.iterdir()):
        print(f"  {f.name:<30} {f.stat().st_size / 1e6:8.1f} MB")


if __name__ == "__main__":
    main()
