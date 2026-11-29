"""Verify the nine-candidate prefix-local comparator and summarize paired CLIC results."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import struct

import numpy as np
from PIL import Image

from audit_endpoints import (
    COMPONENTS, POLICIES, RATES, SUBSET_REGISTERS, composite, decode_external_packet,
    load_manifest, read_measurements,
)


LOCAL = "PrefixLocal9"
QUALITY = ("loss", "psnr_db", *COMPONENTS)
METRICS = (*QUALITY, "sender_s", "receiver_s")
PAIRS = (("Joint8", LOCAL), (LOCAL, "Prefix"), ("Additive8", LOCAL))


def expected_candidates(rate):
    q = SUBSET_REGISTERS[rate] // 4
    prefix = set(range(q))
    choices = [("native", "prefix", list(range(q + 1))), ("short", "subset", sorted(prefix))]
    for drop in (q - 2, q - 1):
        for add in (q, q + 1, q + 2):
            choices.append((f"swap_{drop}_{add}", "subset", sorted((prefix - {drop}) | {add})))
    choices.append(("double", "subset", sorted((prefix - {q - 2, q - 1}) | {q + 1, q + 2})))
    return choices


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked(condition, msg):
    if not condition:
        raise ValueError(msg)


def equal_quality(a, b, label):
    """The same graph, reference, source codes and decoder seed define both replays."""
    for metric in QUALITY:
        if not math.isclose(float(a[metric]), float(b[metric]), rel_tol=1e-6, abs_tol=1e-7):
            raise ValueError(f"{label}: {metric} {a[metric]} != {b[metric]}")


def quality(values, label):
    selected = {metric: float(values[metric]) for metric in QUALITY}
    checked(all(math.isfinite(v) for v in selected.values()), f"{label}: nonfinite quality")
    checked(math.isclose(composite(selected), selected["loss"], rel_tol=1e-6, abs_tol=1e-7),
            f"{label}: composite loss disagrees with four components")
    return selected


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def check_run_records(manifest, old_run, new_run, old_csv):
    old = json.loads((old_run / "frozen_run.json").read_text())
    new = json.loads((new_run / "frozen_run.json").read_text())
    checked(all(new.get(k) == v for k, v in old.items()), "Shared evaluator/environment fingerprint changed")
    checked(new["prior_measurements_sha256"] == sha(old_csv.read_bytes())
            and new["manifest_sha256"] == sha(manifest.read_bytes())
            and new["policy"] == LOCAL, "Run records identify a different experiment")
    for rate in RATES:
        expected = [[name, mode == "prefix", groups] for name, mode, groups in expected_candidates(rate)]
        checked(new["rate_candidates"][str(rate)] == expected, f"{rate}: recorded candidate protocol mismatch")


def verify_packet(blob, rate, mode, groups, codes, label):
    positions = [4 * g + offset for g in groups for offset in range(4)]
    slots = decode_external_packet(blob, rate, "Prefix" if mode == "prefix" else "subset")
    checked(list(slots) == positions and all(code == codes[i] for i, code in slots.items()),
            f"{label}: decoded positions or FSQ indices disagree with declared candidate")


def original_rgb(path):
    with Image.open(path) as source:
        image = source.convert("RGB")
    w, h = image.size
    size = (256, int(256 * h / w)) if w < h else (int(256 * w / h), 256)
    image = image.resize(size, Image.Resampling.BICUBIC)
    x, y = round((size[0] - 256) / 2), round((size[1] - 256) / 2)
    return np.asarray(image.crop((x, y, x + 256, y + 256)), dtype=np.float64) / 255


def verify_local(rows, manifest, source_paths, old_run, new_run, old):
    seen = set()
    ordinal = {image: i for i, image in enumerate(manifest)}
    records = {}
    calibrated = {}
    prior_codes = {}
    references = {}
    picks = {}
    replay_abs_error = {metric: 0.0 for metric in QUALITY}
    for image in manifest:
        old_bytes = (old_run / image / "source_codes.u16be").read_bytes()
        new_bytes = (new_run / image / "source_codes.u16be").read_bytes()
        checked(len(new_bytes) == 512 and new_bytes == old_bytes, f"{image}: encoder output drift")
        prior_codes[image] = (sha(new_bytes), struct.unpack(">256H", new_bytes))
        references[image] = original_rgb(source_paths[image])
    for row in rows:
        image, rate = row["image_id"], int(row["target_bits"])
        key = (image, rate)
        checked(image in manifest and rate in RATES and key not in seen, f"Unexpected endpoint: {key}")
        seen.add(key)
        checked(row["policy"] == LOCAL and int(row["scoring_calls"]) == 9, f"{key}: wrong comparator/work")
        checked(row["source_sha256"] == manifest[image] and row["codes_sha256"] == prior_codes[image][0],
                f"{key}: source hash mismatch")
        folder = new_run / image
        original_row = json.loads((folder / f"{rate}.endpoint.json").read_text())
        checked(set(row) == set(original_row) and all(str(original_row[name]) == row[name] for name in row),
                f"{key}: exported endpoint is inconsistent with original per-image record")
        expected_order = "before" if (ordinal[image] + RATES.index(rate)) % 2 == 0 else "after"
        checked(row["calibration_order"] == expected_order, f"{key}: incorrect calibration order")
        entries = json.loads((folder / f"{rate}.candidates.json").read_text(encoding="utf-8"))
        checked(len(entries) == 9, f"{key}: expected nine candidates")
        payloads = (folder / f"{rate}.candidate_packets.bin").read_bytes()
        n_bytes = rate // 8
        checked(len(payloads) == 9 * n_bytes, f"{key}: wrong length of candidate packet bundle")
        candidates = expected_candidates(rate)
        losses = []
        for index, ((cand_id, mode, groups), entry) in enumerate(zip(candidates, entries)):
            label = f"{image}/{rate}/{cand_id}"
            checked((entry["id"], entry["mode"], entry["groups"]) == (cand_id, mode, groups),
                    f"{label}: candidate set/order mismatch")
            blob = payloads[index * n_bytes:(index + 1) * n_bytes]
            checked(sha(blob) == entry["packet_sha256"] and entry["packet_bytes"] == n_bytes
                    and entry["index"] == index, f"{label}: candidate index, size or checksum mismatch")
            verify_packet(blob, rate, mode, groups, prior_codes[image][1], label)
            losses.append(quality(entry, label)["loss"])
        previous = old[image, rate, "Prefix"]
        for metric in QUALITY:
            discrepancy = abs(previous[metric] - float(entries[0][metric]))
            replay_abs_error[metric] = max(replay_abs_error[metric], discrepancy)
        equal_quality(entries[0], previous, f"{key}: new native candidate vs archived native prefix")
        old_prefix = (old_run / image / "Prefix" / f"{rate}.bin").read_bytes()
        checked(old_prefix == payloads[:n_bytes], f"{key}: native candidate bytes changed")
        checked(row["calibration_prefix_packet_sha256"] == sha(old_prefix)
                and math.isclose(float(row["calibration_prefix_loss"]), losses[0], rel_tol=1e-6, abs_tol=1e-7)
                and math.isclose(float(row["previous_prefix_loss"]), previous["loss"], rel_tol=1e-6, abs_tol=1e-7),
                f"{key}: timed raw-prefix repeat disagrees with original")
        calibration = {m: float(row["calibration_prefix_" + m]) for m in ("sender_s", "receiver_s")}
        checked(all(math.isfinite(x) and x > 0 for x in calibration.values()), f"{key}: invalid calibration time")
        calibrated[key] = calibration
        best = min(range(9), key=losses.__getitem__)  # Python min returns first exact tie.
        picked_id, mode, groups = candidates[best]
        picks[key] = picked_id
        checked(row["selected_id"] == picked_id and row["selected_mode"] == mode
                and int(row["selected_registers"]) == 4 * len(groups), f"{key}: invalid winner")
        blob = (new_run / row["packet_path"]).read_bytes()
        checked(int(row["packet_bytes"]) == n_bytes and sha(blob) == row["packet_sha256"]
                and blob == payloads[best * n_bytes:(best + 1) * n_bytes], f"{key}: selected payload mismatch")
        equal_quality(row, entries[best], f"{key}: selected score vs independent receiver")
        with Image.open((new_run / row["packet_path"]).with_suffix(".png")) as png:
            checked(png.size == (256, 256) and png.mode == "RGB", f"{key}: missing native RGB endpoint")
            pixels = np.asarray(png, dtype=np.float64) / 255
        png_rmse = float(np.sqrt(np.mean((pixels - references[image]) ** 2)))
        float_rmse = 10 ** (-float(row["psnr_db"]) / 20)
        # PNG stores rounded 8-bit values. The L2 triangle inequality bounds
        # the change in per-pixel RMS distortion by a half-quantization step.
        checked(abs(png_rmse - float_rmse) <= 0.5 / 255 + 1e-6,
                f"{key}: retained RGB reconstruction disagrees with recorded PSNR")
        checked(math.isclose(float(row["scored_selected_loss"]), losses[best], rel_tol=1e-6, abs_tol=1e-7)
                and math.isclose(float(row["prefix_replay_loss"]), losses[0], rel_tol=1e-6, abs_tol=1e-7),
                f"{key}: row loss provenance mismatch")
        values = {m: float(row[m]) for m in METRICS}
        checked(all(math.isfinite(values[m]) and values[m] > 0 for m in ("sender_s", "receiver_s")),
                f"{key}: invalid timing")
        records[image, rate, LOCAL] = values
    expected = {(image, rate) for image in manifest for rate in RATES}
    checked(seen == expected, f"Incomplete experiment, missing {len(expected - seen)} endpoints")
    return records, picks, calibrated, replay_abs_error


def describe_paired(left, right, indices):
    diff = left - right
    lo, hi = np.quantile(diff[indices].mean(axis=1), [0.025, 0.975])
    checked(math.isclose(float(diff.mean()), float(left.mean() - right.mean()), rel_tol=1e-10, abs_tol=1e-10),
            "Paired contrast differs from difference of endpoint means")
    return {"mean_difference": float(diff.mean()), "ci95_low": float(lo), "ci95_high": float(hi),
            "left_smaller": int((diff < 0).sum()), "ties": int((diff == 0).sum()),
            "left_larger": int((diff > 0).sum())}


def summarize(records, picks, images, indices):
    endpoints, contrasts, selections = [], [], []
    for rate in RATES:
        policy_values = {}
        for policy in (*POLICIES, LOCAL):
            values = {metric: np.array([records[image, rate, policy][metric] for image in images])
                      for metric in METRICS}
            policy_values[policy] = values
            absolute = {"target_bits": rate, "policy": policy, "n_images": len(images)}
            absolute.update({metric + "_mean": float(array.mean()) for metric, array in values.items()})
            for metric in ("sender_s", "receiver_s"):
                absolute[metric + "_median"] = float(np.median(values[metric]))
                absolute[metric + "_p95"] = float(np.quantile(values[metric], .95))
            endpoints.append(absolute)
        counts = {name: sum(picks[image, rate] == name for image in images)
                  for name, _, _ in expected_candidates(rate)}
        checked(sum(counts.values()) == len(images), f"{rate}: incomplete selection accounting")
        selections.append({"target_bits": rate, "n_images": len(images), "counts": counts,
                           "fractions": {k: v / len(images) for k, v in counts.items()}})
        for lhs, rhs in PAIRS:
            for metric in METRICS:
                pair = describe_paired(policy_values[lhs][metric], policy_values[rhs][metric], indices)
                contrasts.append({"target_bits": rate, "left": lhs, "right": rhs, "metric": metric, **pair})
    return endpoints, contrasts, selections


def timing_controls(records, calibrated, images, indices):
    controls = []
    for rate in RATES:
        for metric in ("sender_s", "receiver_s"):
            prefix = np.array([calibrated[image, rate][metric] for image in images])
            local = np.array([records[image, rate, LOCAL][metric] for image in images])
            old_prefix = np.array([records[image, rate, "Prefix"][metric] for image in images])
            ratios = prefix / old_prefix
            median_bounds = np.quantile(np.median(ratios[indices], axis=1), [0.025, 0.975])
            controls.append({"target_bits": rate, "metric": metric,
                             "calibrated_prefix_mean": float(prefix.mean()),
                             "calibrated_prefix_median": float(np.median(prefix)),
                             "archived_prefix_median": float(np.median(old_prefix)),
                             "calibrated_to_archived_mean_time_ratio": float(prefix.mean() / old_prefix.mean()),
                             "median_paired_calibrated_to_archived_ratio": float(np.median(ratios)),
                             "paired_median_ratio_ci95": [float(x) for x in median_bounds],
                             "local_minus_calibrated_prefix": describe_paired(local, prefix, indices),
                             "calibrated_prefix_minus_old_prefix": describe_paired(prefix, old_prefix, indices)})
    return controls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("old_run", type=Path)
    parser.add_argument("new_run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = load_manifest(args.manifest, strict=True)
    source_paths = {r["image_id"]: args.manifest.parent / r["relative_path"] for r in read_csv(args.manifest)}
    checked(len(manifest) == 41, "Expected all 41 CLIC images")
    original_csv = args.old_run / "endpoints.csv"
    local_csv = args.new_run / "endpoints.csv"
    for path in (args.manifest, original_csv, local_csv):
        checked(path.resolve() != args.output.resolve(), "Output cannot replace an input")
    check_run_records(args.manifest, args.old_run, args.new_run, original_csv)
    old, _, archived_packets, archived_codes = read_measurements(original_csv, manifest, args.old_run, strict=True)
    local, picks, calibrated, errors = verify_local(
        read_csv(local_csv), manifest, source_paths, args.old_run, args.new_run, old)
    seed, draws = 20261128, 20000
    images = sorted(manifest)
    indices = np.random.default_rng(seed).integers(len(images), size=(draws, len(images)))
    records = old | local
    endpoints, contrasts, selection = summarize(records, picks, images, indices)
    result = {"manifest_sha256": sha(args.manifest.read_bytes()), "old_csv_sha256": sha(original_csv.read_bytes()),
              "new_csv_sha256": sha(local_csv.read_bytes()), "images": len(images), "local_endpoints": len(local),
              "previous_packets_verified": archived_packets, "full_source_codes_verified": archived_codes,
              "candidate_packets_verified": len(local) * 9, "local_packets_verified": len(local),
              "max_abs_native_metric_drift": errors, "seed": seed, "bootstrap_draws": draws,
              "interval": "Pointwise 95% paired source-image percentile bootstrap",
              "endpoints": endpoints, "paired_contrasts": contrasts, "selection_by_rate": selection,
              "contemporaneous_prefix_timing": timing_controls(records, calibrated, images, indices)}
    outcome = json.dumps(result, indent=2, allow_nan=False) + "\n"
    args.output.write_text(outcome, encoding="utf-8")


if __name__ == "__main__":
    main()
