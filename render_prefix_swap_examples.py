"""Extend the three prespecified CLIC examples with the measured prefix-swap result."""

import argparse
import csv
import json
from pathlib import Path

from PIL import Image
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from render_examples import DARK, FONTS, HERE, MUTED, POLICIES, RATE, RULE, csv_rows, digest, select


def load_examples(run, local, manifest):
    selected = select(run, manifest)
    endpoints = csv_rows(local / "endpoints.csv")
    if len(endpoints) != 123:
        raise ValueError("The prefix-swap evaluation is incomplete")
    local_rows = {row["image_id"]: row for row in endpoints if int(row["target_bits"]) == RATE}
    if len(local_rows) != 41:
        raise ValueError("The 1088-bit endpoints must cover the full CLIC subset")
    for record, images in selected:
        image_id = record["image_id"]
        row = local_rows[image_id]
        folder = local / image_id
        original = json.loads((folder / f"{RATE}.endpoint.json").read_text())
        if (int(row["packet_bytes"]) * 8 != RATE or row["source_sha256"] != record["source_sha256"]
                or row["packet_sha256"] != digest(folder / f"{RATE}.bin")
                or int(row["scoring_calls"]) != 9 or float(row["loss"]) != original["loss"]):
            raise ValueError(f"Prefix-swap record and files differ for {image_id}")
        path = folder / f"{RATE}.png"
        with Image.open(path) as reconstruction:
            if reconstruction.mode != "RGB" or reconstruction.size != (256, 256):
                raise ValueError(f"Unexpected reconstruction format for {image_id}")
            images.append(reconstruction.copy())
        record.update(PrefixLocal9_loss=row["loss"], PrefixLocal9_registers=row["selected_registers"],
                      PrefixLocal9_winner=row["selected_id"],
                      PrefixLocal9_reconstruction=path.relative_to(local).as_posix(),
                      PrefixLocal9_png_sha256=digest(path))
    return selected


def draw(examples, output):
    pdfmetrics.registerFont(TTFont("PlateSans", FONTS / "Vera.ttf"))
    pdfmetrics.registerFont(TTFont("PlateSansBold", FONTS / "VeraBd.ttf"))
    width, margin, gap = 394, 1.5, 3
    side = (width - 2 * margin - 4 * gap) / 5
    row_height = side + 26
    height = 22 + len(examples) * row_height
    pdf = Canvas(str(output), pagesize=(width, height), pageCompression=1, invariant=True)
    pdf.setTitle("Four FlexTok policies on CLIC images at 1088 bits")
    def label(x, y, value, size=7, bold=False, align="left", color=DARK):
        pdf.setFillColor(color)
        pdf.setFont("PlateSansBold" if bold else "PlateSans", size)
        {"center": pdf.drawCentredString, "left": pdf.drawString, "right": pdf.drawRightString}[align](x, y, value)

    columns = [("Source", "256 × 256 crop"), ("Joint8", "52 tokens"), ("Additive8", "52 tokens"),
               ("Official prefix", "56 tokens"), ("Prefix swaps", "52 or 56 tokens")]
    for i, (title, subtitle) in enumerate(columns):
        x = margin + i * (side + gap) + side / 2
        label(x, height - 8, title, size=8, bold=True, align="center")
        label(x, height - 17, subtitle, align="center", color=MUTED)
    methods = list(POLICIES) + ["PrefixLocal9"]
    for r, (record, images) in enumerate(examples):
        top = height - 21 - r * row_height
        pdf.setStrokeColor(RULE)
        pdf.setLineWidth(0.4)
        pdf.line(margin, top, width - margin, top)
        label(margin, top - 9, f"Rank {record['rank']} of 41", bold=True)
        label(margin + 57, top - 9, record["original_filename"])
        y = top - 12 - side
        for i, img in enumerate(images):
            x = margin + i * (side + gap)
            pdf.drawImage(ImageReader(img), x, y, width=side, height=side)
            if i:
                loss = float(record[methods[i - 1] + "_loss"])
                label(x + side / 2, y - 8.5, f"Loss {loss:.4f}", align="center")
    pdf.showPage()
    pdf.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=HERE / "runs/clic")
    parser.add_argument("--local", type=Path, default=HERE / "runs/prefix_local9")
    parser.add_argument("--manifest", type=Path,
                        default=HERE / "datasets/clic2020_professional_valid/manifest.csv")
    parser.add_argument("--selection", type=Path, default=HERE / "clic_four_policy_selection.csv")
    parser.add_argument("--pdf", type=Path, required=True)
    args = parser.parse_args()
    examples = load_examples(args.run, args.local, args.manifest)
    draw(examples, args.pdf)
    records = [row for row, _ in examples]
    with args.selection.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
