"""Download ViLT from the Hugging Face Hub and save it locally with save_pretrained.

The saved folder becomes the content of model.tar.gz, so the endpoint never downloads from the Hub.

Run from the project root:  python 01-deploy-endpoint/download_model.py
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from transformers import ViltForQuestionAnswering, ViltProcessor  # noqa: E402

from common.config import VILT_HF_ID  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "artifacts" / "vilt"


def main():
    print(f"Downloading {VILT_HF_ID} ...")
    # token=False: the model is public; an old token cached on the machine would cause a 401.
    ViltProcessor.from_pretrained(VILT_HF_ID, token=False).save_pretrained(OUT_DIR)
    ViltForQuestionAnswering.from_pretrained(VILT_HF_ID, token=False).save_pretrained(OUT_DIR)

    print(f"Saved to {OUT_DIR}:")
    for f in sorted(OUT_DIR.iterdir()):
        print(f"  {f.name:<30} {f.stat().st_size / 1e6:8.1f} MB")


if __name__ == "__main__":
    main()
