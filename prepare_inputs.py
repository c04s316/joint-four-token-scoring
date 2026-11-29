"""Prepare local inputs for the FlexTok experiments in
Joint Four-Token Scoring for Low-Rate Visual Token Transmission.

Set up Python 3.11, a CUDA-capable PyTorch build, and requirements.txt first.
Clone the public FlexTok source, then fetch its pinned model and CLIP:

  git clone https://github.com/apple-aiml-research/ml-flextok runtime/ml-flextok
  git -C runtime/ml-flextok checkout --detach 742f53d7135391069a94d65b897705fa1252c97c
  python prepare_inputs.py models
  python runtime/check_public_models.py

Extract the original CLIC Professional validation PNGs to a local images/
directory. The commands below expect images/ and manifest.csv under inputs/.
Use a separate warm-up image for both sessions. Generated runs stay local.

  python prepare_inputs.py manifest inputs/images inputs/manifest.csv
  python evaluate_flextok.py inputs/manifest.csv runs/base --cuda-graph --trace-steps --warm-image WARMUP.png
  python audit_endpoints.py inputs/manifest.csv runs/base/endpoints.csv runs/base/summary.json --packet-root runs/base --strict
  python evaluate_prefix_local9.py inputs/manifest.csv runs/base runs/local --warm-image WARMUP.png
  python audit_prefix_local9.py inputs/manifest.csv runs/base runs/local runs/local/summary.json
  python render_external_table.py runs/base/summary.json runs/table.tex --followup runs/local/summary.json
"""

import argparse
import csv
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parent


def build_manifest(images, output):
    images = images.resolve(strict=True)
    if not images.is_dir():
        raise NotADirectoryError(images)
    paths = sorted(p for p in images.iterdir() if p.is_file() and p.suffix.lower() == ".png")
    if not paths:
        raise ValueError(f"No PNG images in {images}")
    if output.suffix.lower() != ".csv":
        raise ValueError("Choose a .csv path for the manifest")
    output.parent.mkdir(parents=True, exist_ok=True)
    output = output.resolve()
    seen = set()
    rows = []
    for path in paths:
        if path.stem in seen or path.stem in (".", ".."):
            raise ValueError(f"Invalid or duplicate image ID: {path.stem!r}")
        seen.add(path.stem)
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        location = (Path(os.path.relpath(path, output.parent))
                    if path.drive.casefold() == output.drive.casefold() else path)
        rows.append((path.stem, location.as_posix(), digest))
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=output.parent,
                            delete=False) as handle:
        temporary = Path(handle.name)
        try:
            writer = csv.writer(handle)
            writer.writerow(("image_id", "relative_path", "sha256"))
            writer.writerows(rows)
        except BaseException:
            handle.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def prepare_models():
    from huggingface_hub import hf_hub_download
    from torchvision.models import AlexNet_Weights, alexnet
    from runtime.fetch_weights import SOURCES, fetch

    for key, (repo, revision, _, _, _) in SOURCES.items():
        names = ["config.json"]
        if key == "clip-vit-base-patch32":
            names.append("preprocessor_config.json")
        for name in names:
            hf_hub_download(repo, name, revision=revision, local_dir=ROOT / "runtime" / key)
        fetch(key)
    alexnet(weights=AlexNet_Weights.IMAGENET1K_V1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    manifest = commands.add_parser("manifest", help="Index local PNG files for the evaluator")
    manifest.add_argument("images", type=Path)
    manifest.add_argument("output", type=Path)
    commands.add_parser("models", help="Retrieve pinned, third-party models to the local machine")
    args = parser.parse_args()
    if args.command == "manifest":
        build_manifest(args.images, args.output)
    else:
        prepare_models()


if __name__ == "__main__":
    main()
