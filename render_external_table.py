"""Render the manuscript table from the audited external endpoint summary."""

import argparse
import json
from pathlib import Path


def table(summary, followup=None):
    rates = (896, 1088, 1280)
    methods = ("Joint8", "Additive8", "Prefix")
    labels = dict(Joint8="Joint scoring", Additive8="Additive scoring", Prefix="Official prefix")
    cells = {(r["target_bits"], r["policy"]): r for r in summary["endpoints"]}
    images = summary["image_count"]
    if len(cells) != 9 or summary["row_count"] != 9 * images:
        raise ValueError("The table requires three paired policies at three rates.")
    if summary["serialized_packet_files_checked"] != 9 * images:
        raise ValueError("The external table requires verification of every packet on disk.")
    contrasts = {
        (r["target_bits"], r["contrast"]): r
        for r in summary["paired_contrasts"] if r["metric"] == "loss"
    }
    timing_note = ""
    if followup is not None:
        if (followup["old_csv_sha256"] != summary["measurements_sha256"]
                or followup["manifest_sha256"] != summary["manifest_sha256"]
                or followup["images"] != images or followup["local_packets_verified"] != 3 * images
                or followup["candidate_packets_verified"] != 27 * images):
            raise ValueError("The follow-up must cover the same images and original run.")
        methods = ("Joint8", "Additive8", "PrefixLocal9", "Prefix")
        labels["PrefixLocal9"] = "Prefix swaps"
        for row in followup["endpoints"]:
            if row["policy"] == "PrefixLocal9":
                cells[row["target_bits"], "PrefixLocal9"] = dict(row, images=row["n_images"])
        for row in followup["paired_contrasts"]:
            if (row["left"], row["right"], row["metric"]) == ("Joint8", "PrefixLocal9", "loss"):
                contrasts[row["target_bits"], "Joint8 - PrefixLocal9"] = row
        for row in followup["contemporaneous_prefix_timing"]:
            key = (row["target_bits"], "Prefix")
            cells[key] = {**cells[key], row["metric"] + "_median": row["calibrated_prefix_median"]}
        timing_note = ("Joint and additive scoring times come from the initial session. "
                       "Prefix swaps and the official prefix were timed together in the follow-up. ")
    lines = [
        r"\begin{table}[!htbp]\centering\small",
        r"\caption{External FlexTok evaluation on " + str(images)
        + r" CLIC Professional validation images. Each row uses exactly the indicated "
        + r"number of serialized bits per image. Loss and RGB PSNR are image means. "
        + r"Sender and receiver times are medians in seconds per image. " + timing_note + r"The final column "
        + r"gives joint minus comparator mean loss with a paired-image 95\% interval.}",
        r"\label{tab:external_flextok}",
        r"\begin{tabular}{rlrrrrl}\toprule",
        r"Bits & Policy & Loss & PSNR (dB) & Sender (s) & Receiver (s) & Paired loss difference \\",
        r"\midrule",
    ]
    for i, rate in enumerate(rates):
        if i:
            lines.append(r"\addlinespace")
        for method in methods:
            row = cells[rate, method]
            if row["images"] != images:
                raise ValueError("Inconsistent image count in endpoint summary.")
            difference = "---"
            if method != "Joint8":
                delta = contrasts[rate, "Joint8 - " + method]
                difference = (
                    f"$ {delta['mean_difference']:+.4f}"
                    f"\\,[{delta['ci95_low']:+.4f},{delta['ci95_high']:+.4f}] $"
                )
            lines.append(
                f"{rate if method == 'Joint8' else ''} & {labels[method]} & "
                f"{row['loss_mean']:.4f} & {row['psnr_db_mean']:.2f} & "
                f"{row['sender_s_median']:.3f} & {row['receiver_s_median']:.3f} & "
                + difference + r" \\"
            )
    lines += [r"\bottomrule\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("summary", type=Path)
    args.add_argument("output", type=Path)
    args.add_argument("--followup", type=Path, help="Four-policy summary from audit_prefix_local9.py")
    opts = args.parse_args()
    contents = json.loads(opts.summary.read_text(encoding="utf-8"))
    followup = json.loads(opts.followup.read_text(encoding="utf-8")) if opts.followup else None
    opts.output.write_text(table(contents, followup), encoding="utf-8")
