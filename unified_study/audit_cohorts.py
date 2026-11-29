"""Audit exact overlap in the new DIV2K official-validation and CLIC samples."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import struct

from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF


def rgb_hash(image):
    digest = hashlib.sha256()
    digest.update(struct.pack(">II", *image.size))
    digest.update(image.tobytes())
    return digest.hexdigest()


def audit(div_dir, clic_dir):
    records = []
    div = sorted(div_dir.glob("*.png"))
    clic = sorted(clic_dir.glob("*.png"))
    if [p.stem for p in div] != [f"{i:04d}" for i in range(801, 901)] or len(clic) != 41:
        raise ValueError("Expected DIV2K official validation IDs 0801–0900 and 41 CLIC images")
    for dataset, files in (("DIV2K", div), ("CLIC", clic)):
        for path in files:
            with Image.open(path) as source:
                rgb = source.convert("RGB")
            view = TF.center_crop(TF.resize(rgb, 256, interpolation=InterpolationMode.BICUBIC), [256, 256])
            records.append(dict(dataset=dataset, image_id=path.stem, bytes=hashlib.sha256(path.read_bytes()).hexdigest(),
                                rgb=rgb_hash(rgb), crop_rgb=rgb_hash(view)))
    collisions = {}
    for key in ("bytes", "rgb", "crop_rgb"):
        pairs = defaultdict(list)
        for r in records:
            pairs[r[key]].append([r["dataset"], r["image_id"]])
        collisions[key] = [ids for ids in pairs.values() if len(ids) > 1]
    return dict(image_counts={"DIV2K": len(div), "CLIC": len(clic)}, duplicates=collisions, records=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("div", "clic", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    data = audit(args.div, args.clic)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    print(data["image_counts"], data["duplicates"])
