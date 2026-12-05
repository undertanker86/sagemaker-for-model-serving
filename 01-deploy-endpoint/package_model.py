"""Pack artifacts/vilt + code/ into model.tar.gz and upload it to S3.

Layout expected by the Hugging Face inference container:

    model.tar.gz
    ├── config.json, model.safetensors, preprocessor_config.json, tokenizer files ...
    └── code/
        └── inference.py        <- our model_fn / input_fn / predict_fn / output_fn

Run from the project root:  python 01-deploy-endpoint/package_model.py
"""
import sys
import tarfile
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.config import BUCKET, s3_model_uri  # noqa: E402
from common.utils import client  # noqa: E402

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "artifacts" / "vilt"
CODE_DIR = HERE / "code"
TAR_PATH = HERE / "artifacts" / "vilt-v1.model.tar.gz"


def main():
    if not (MODEL_DIR / "config.json").exists():
        sys.exit("artifacts/vilt is missing: run 01-deploy-endpoint/download_model.py first")

    with tarfile.open(TAR_PATH, "w:gz") as tar:
        for f in sorted(MODEL_DIR.iterdir()):
            tar.add(f, arcname=f.name)  # model files at the archive root
        for f in sorted(CODE_DIR.glob("*.py")) + sorted(CODE_DIR.glob("requirements.txt")):
            tar.add(f, arcname=f"code/{f.name}")

    with tarfile.open(TAR_PATH) as tar:
        print("model.tar.gz content:")
        for m in tar.getmembers():
            print(f"  {m.name:<35} {m.size / 1e6:8.1f} MB")

    uri = s3_model_uri("vilt", "v1")
    key = uri.replace(f"s3://{BUCKET}/", "")
    print(f"Uploading {TAR_PATH.stat().st_size / 1e6:.0f} MB to {uri} ...")
    client("s3").upload_file(str(TAR_PATH), BUCKET, key)
    print("Done.")


if __name__ == "__main__":
    main()
