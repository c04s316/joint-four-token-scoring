"""Draw the prespecified CLIC reconstruction plate from measured endpoints.

Requires Pillow and ReportLab. Pass --pdf with the destination path after placing
the official images and the complete experiment under this directory.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from PIL import Image
from reportlab import __file__ as reportlab_location
from reportlab.lib.colors import HexColor
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas


HERE = Path(__file__).resolve().parent
RATE = 1088
RANKS = (5, 21, 37)
POLICIES = ("Joint8", "Additive8", "Prefix")
FONTS = Path(reportlab_location).resolve().parent / "fonts"
DARK = HexColor("#212833")
MUTED = HexColor("#444E5A")
RULE = HexColor("#CDD3D6")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def center_crop(source):
    """Match torchvision's PIL Resize(256, bicubic) and CenterCrop((256, 256))."""
    image = source.convert("RGB")
    w, h = image.size
    size = (256, int(256 * h / w)) if w < h else (int(256 * w / h), 256)
    resized = image.resize(size, Image.Resampling.BICUBIC)
    left, top = round((size[0] - 256) / 2), round((size[1] - 256) / 2)
    return resized.crop((left, top, left + 256, top + 256))


def select(run, manifest):
    table = run / "endpoints.csv"
    summary = json.loads((run / "summary.json").read_text())
    if (digest(table) != summary["measurements_sha256"]
            or digest(manifest) != summary["manifest_sha256"]
            or not summary["strict_wire_trajectory_and_objective_checks"]
            or summary["serialized_packet_files_checked"] != 369):
        raise ValueError("Strict audit and input files do not match")
    sources = {r["image_id"]: r for r in csv_rows(manifest)}
    by_image = {image: {} for image in sources}
    for row in csv_rows(table):
        if int(row["target_bits"]) != RATE:
            continue
        method = row["policy"]
        image = row["image_id"]
        if method not in POLICIES or method in by_image[image]:
            raise ValueError(f"Unexpected row: {image}/{method}")
        if (int(row["packet_bytes"]) * 8 != RATE
                or int(row["selected_registers"]) != (56 if method == "Prefix" else 52)):
            raise ValueError(f"Bit or register count mismatch: {image}/{method}")
        by_image[image][method] = row
    if len(by_image) != 41 or any(set(group) != set(POLICIES) for group in by_image.values()):
        raise ValueError("Incomplete external set")
    def gain(image):
        return float(by_image[image]["Additive8"]["loss"]) - float(by_image[image]["Joint8"]["loss"])
    ordered = sorted(by_image, key=lambda image: (gain(image), image))
    selected = []
    for rank in RANKS:
        image = ordered[rank - 1]
        src = sources[image]
        original = manifest.parent / src["relative_path"]
        if digest(original) != src["sha256"]:
            raise ValueError(f"Original mismatch: {original}")
        with Image.open(original) as source:
            ref = center_crop(source)
        record = dict(rank=rank, total_images=len(ordered), image_id=image,
                      original_filename=original.name, creator_slug=image.rsplit("-", 1)[0],
                      collection="CLIC 2020 Professional validation (Unsplash)",
                      target_bits=RATE, gain_additive_minus_joint=gain(image),
                      source_sha256=src["sha256"], reference_crop_rgb_sha256=hashlib.sha256(ref.tobytes()).hexdigest())
        images = [ref]
        for method in POLICIES:
            row = by_image[image][method]
            original_row = next(r for r in json.loads((run / image / method / "results.json").read_text())
                                if r["target_bits"] == RATE)
            if (original_row["packet_sha256"] != row["packet_sha256"]
                    or original_row["loss"] != float(row["loss"])):
                raise ValueError(f"CSV and source endpoint disagree: {image}/{method}")
            local = Path(row["packet_path"]).with_suffix(".png")
            path = run / local
            with Image.open(path) as recon:
                if recon.size != (256, 256) or recon.mode != "RGB":
                    raise ValueError(f"Unexpected reconstruction format: {path}")
                images.append(recon.copy())
            record.update({method + "_loss": row["loss"], method + "_registers": row["selected_registers"],
                           method + "_reconstruction": local.as_posix(), method + "_png_sha256": digest(path)})
        selected.append((record, images))
    return selected


def draw(selected, output):
    pdfmetrics.registerFont(TTFont("PlateSans", FONTS / "Vera.ttf"))
    pdfmetrics.registerFont(TTFont("PlateSansBold", FONTS / "VeraBd.ttf"))
    width = 135 * mm  # elsevier elsarticle 1p text width, rounded
    left, gap = 1.6, 4
    side = (width - 2 * left - 3 * gap) / 4
    row_height = side + 27
    height = 24 + 3 * row_height
    canvas = Canvas(str(output), pagesize=(width, height), pageCompression=1)
    canvas.setTitle("CLIC reconstruction examples at 1088 bits per image")
    canvas.setAuthor("Joint Four-Token Scoring")

    def label(x, y, value, size=7.5, bold=False, centered=False, color=DARK):
        canvas.setFillColor(color)
        canvas.setFont("PlateSansBold" if bold else "PlateSans", size)
        if centered:
            canvas.drawCentredString(x, y, value)
        else:
            canvas.drawString(x, y, value)

    columns = [("Original", "256 × 256 crop"), ("Joint8", "52 tokens · 1088 bits"),
               ("Additive8", "52 tokens · 1088 bits"), ("Official prefix", "56 tokens · 1088 bits")]
    for i, (name, detail) in enumerate(columns):
        x = left + i * (side + gap) + side / 2
        label(x, height - 8.5, name, 8.4, bold=True, centered=True)
        label(x, height - 18.5, detail, 6.7, centered=True, color=MUTED)

    for row, (record, images) in enumerate(selected):
        ytop = height - 24 - row * row_height
        canvas.setStrokeColor(RULE)
        canvas.setLineWidth(0.4)
        canvas.line(left, ytop, width - left, ytop)
        label(left, ytop - 9.7, f"Rank {record['rank']} of 41", 7.2, bold=True)
        label(left + 62.5, ytop - 9.7, record["original_filename"], 7.2)
        formatted = f"{record['gain_additive_minus_joint']:+.4f}".replace("-", "−")
        gain_text = "Loss gain  " + formatted
        label(width - left - pdfmetrics.stringWidth(gain_text, "PlateSans", 7.2),
              ytop - 9.7, gain_text, 7.2)
        y_image = ytop - 13.3 - side
        for i, image in enumerate(images):
            x = left + i * (side + gap)
            # Preserve native 256-pixel samples, using PDF's lossless Flate image stream.
            canvas.drawImage(ImageReader(image), x, y_image, width=side, height=side)
            if i:
                value = float(record[POLICIES[i - 1] + "_loss"])
                label(x + side / 2, y_image - 8.5, f"Loss {value:.4f}", 7.15, centered=True)
    canvas.showPage()
    canvas.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=HERE / "runs/clic")
    parser.add_argument("--manifest", type=Path,
                        default=HERE / "datasets/clic2020_professional_valid/manifest.csv")
    parser.add_argument("--selection", type=Path, default=HERE / "clic_equal_rate_selection.csv")
    parser.add_argument("--pdf", type=Path, required=True)
    args = parser.parse_args()
    selected = select(args.run, args.manifest)
    records = [row for row, _ in selected]
    draw(selected, args.pdf)
    with args.selection.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
