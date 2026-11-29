"""Audit and aggregate exact-rate FlexTok endpoints. Requires Python 3.10+ and NumPy."""

import argparse
import binascii
import csv
import hashlib
import json
from pathlib import Path
import struct

import numpy as np


RATES = (896, 1088, 1280)
POLICIES = ("Joint8", "Additive8", "Prefix")
REQUIRED_METRICS = ("loss", "psnr_db", "sender_s", "receiver_s")
OPTIONAL_METRICS = (
    "lpips", "ms_ssim", "delta_e00", "clip_cosine",
    "sender_peak_mib", "receiver_peak_mib",
)
COMPONENTS = ("lpips", "ms_ssim", "delta_e00", "clip_cosine")
SUBSET_REGISTERS = {896: 40, 1088: 52, 1280: 64}
STRICT_COLUMNS = ("packet_path", "source_sha256", "codes_sha256", "packet_sha256",
                  "selected_registers", "scoring_calls", *COMPONENTS)


def composite(metrics):
    return (0.35 * metrics["lpips"] + 0.20 * (1 - metrics["ms_ssim"])
            + 0.20 * metrics["delta_e00"] / 25 + 0.25 * (1 - metrics["clip_cosine"]))


def decode_external_packet(data, rate, policy):
    """Independently read the study's FT26 wire format without importing its writer."""
    if len(data) != rate // 8:
        raise ValueError("Packet rate mismatch")
    if binascii.crc32(data[:-4]) != int.from_bytes(data[-4:], "big"):
        raise ValueError("Packet CRC mismatch")
    magic, version, mode, size, flags, count, width, height = struct.unpack(">4sBBBBIII", data[:20])
    if (magic, version, flags, width, height) != (b"FT26", 1, 0, 256, 256):
        raise ValueError("Invalid packet header")
    is_prefix = policy == "Prefix"
    if count != SUBSET_REGISTERS[rate] + (4 if is_prefix else 0):
        raise ValueError("Unexpected number of registers in the packet")
    if len(data) != 24 + size + 2 * count:
        raise ValueError("Descriptor or payload length mismatch")
    if is_prefix:
        if (mode, size) != (0, 0):
            raise ValueError("Prefix positions must be implicit")
        slots = list(range(count))
    else:
        groups = count // 4
        if 6 * groups <= 64:  # In the present three budgets only the first uses a list.
            expected_size = (6 * groups + 7) // 8
            if (mode, size) != (1, expected_size):
                raise ValueError("Unexpected group-ID list representation")
            bits = "".join(f"{b:08b}" for b in data[20:20 + size])
            if "1" in bits[6 * groups:]:
                raise ValueError("Nonzero padding in group-ID list")
            ids = [int(bits[i:i + 6], 2) for i in range(0, 6 * groups, 6)]
        else:
            if (mode, size) != (2, 8):
                raise ValueError("Unexpected group bitmap representation")
            bitmap = int.from_bytes(data[20:28], "big")
            ids = [group for group in range(64) if bitmap & (1 << group)]
        if len(ids) != groups or ids != sorted(set(ids)) or ids[:2] != [0, 1]:
            raise ValueError("Invalid quartet IDs or missing anchor groups")
        slots = [4 * group + offset for group in ids for offset in range(4)]
    values = struct.unpack(f">{count}H", data[20 + size:-4])
    return dict(zip(slots, values))


def load_csv(path, required):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        headings = reader.fieldnames or []
        missing = set(required).difference(headings)
        if missing or len(headings) != len(set(headings)):
            raise ValueError(f"{path.name}: missing columns {sorted(missing)} or duplicated heading")
        rows = list(reader)
    if not rows or any(None in row or None in row.values() for row in rows):
        raise ValueError(f"{path.name}: empty or malformed CSV")
    return headings, rows


def load_manifest(path, strict=False):
    required = ("image_id", "sha256", "relative_path") if strict else ("image_id", "sha256")
    headings, rows = load_csv(path, required)
    expected = {}
    for row in rows:
        image = row["image_id"].strip()
        digest = row["sha256"].strip().lower()
        if (not image or image in expected or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)):
            raise ValueError(f"Invalid or duplicate manifest entry: {image!r}")
        if digest in expected.values():
            raise ValueError(f"Identical image files in the manifest: {image}")
        if "relative_path" in headings:
            file_path = path.parent / row["relative_path"]
            actual = hashlib.sha256(file_path.read_bytes()).hexdigest()
            if actual != digest:
                raise ValueError(f"Input image checksum mismatch: {image}")
        expected[image] = digest
    if len(expected) < 2:
        raise ValueError("Image-level bootstrap requires at least two images")
    return expected


def read_measurements(path, manifest, packet_root, strict):
    required = ("image_id", "policy", "target_bits", "packet_bytes", *REQUIRED_METRICS)
    if strict:
        required += STRICT_COLUMNS
    headings, rows = load_csv(path, required)
    metrics = (*REQUIRED_METRICS, *(m for m in OPTIONAL_METRICS if m in headings))
    expected = {(image, rate, method) for image in manifest for rate in RATES for method in POLICIES}
    observed = {}
    payload_paths = set()
    code_hashes = {}
    decoded = {}
    for row in rows:
        image = row["image_id"]
        rate = int(row["target_bits"])
        method = row["policy"]
        key = (image, rate, method)
        if key not in expected or key in observed:
            raise ValueError(f"Unexpected or duplicate result: {key}")
        if "source_sha256" in headings and row["source_sha256"].lower() != manifest[image]:
            raise ValueError(f"{key}: source image checksum disagrees with manifest")
        if "codes_sha256" in headings:
            digest = row["codes_sha256"].lower()
            if (len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
                    or code_hashes.setdefault(image, digest) != digest):
                raise ValueError(f"{key}: invalid or inconsistent source-token hash")
        count = SUBSET_REGISTERS[rate] + (4 if method == "Prefix" else 0)
        steps = (SUBSET_REGISTERS[rate] - 8) // 4
        calls = steps * {"Joint8": 9, "Additive8": 33, "Prefix": 0}[method]
        if "selected_registers" in headings and int(row["selected_registers"]) != count:
            raise ValueError(f"{key}: wrong register count")
        if "scoring_calls" in headings and int(row["scoring_calls"]) != calls:
            raise ValueError(f"{key}: wrong number of scoring calls")
        byte_count = int(row["packet_bytes"])
        if byte_count * 8 != rate:
            raise ValueError(f"{key}: expected {rate} bits, recorded {byte_count} bytes")
        if packet_root is not None or "packet_path" in headings:
            if not row.get("packet_path"):
                raise ValueError(f"{key}: packet_path required for packet-file verification")
            packet = ((packet_root or path.parent) / row["packet_path"]).resolve()
            if packet in payload_paths or packet.stat().st_size != byte_count:
                raise ValueError(f"{key}: repeated packet path or file length mismatch")
            payload_paths.add(packet)
            data = packet.read_bytes()
            if "packet_sha256" in headings and hashlib.sha256(data).hexdigest() != row["packet_sha256"].lower():
                raise ValueError(f"{key}: packet digest mismatch")
            if strict:
                try:
                    decoded[key] = decode_external_packet(data, rate, method)
                except ValueError as e:
                    raise ValueError(f"{key}: {e}") from e
        values = {m: float(row[m]) for m in metrics}
        if not np.isfinite(list(values.values())).all():
            raise ValueError(f"{key}: non-finite metric")
        if values["loss"] < 0 or min(values["sender_s"], values["receiver_s"]) <= 0:
            raise ValueError(f"{key}: invalid loss or timing")
        if set(COMPONENTS) <= values.keys():
            if not np.isclose(values["loss"], composite(values), rtol=1e-6, atol=1e-7):
                raise ValueError(f"{key}: composite loss disagrees with its four terms")
        for metric in ("sender_peak_mib", "receiver_peak_mib"):
            if metric in values and values[metric] <= 0:
                raise ValueError(f"{key}: invalid memory measurement {metric}")
        observed[key] = values
    missing = sorted(expected.difference(observed))
    if missing:
        raise ValueError(f"{len(missing)} missing image/rate/policy records, first five: {missing[:5]}")
    full_codes_checked = 0
    if strict:
        for image in manifest:
            retained = (packet_root or path.parent) / image / "source_codes.u16be"
            data = retained.read_bytes()
            if len(data) != 512 or hashlib.sha256(data).hexdigest() != code_hashes[image]:
                raise ValueError(f"{image}: original token array or hash mismatch")
            original = struct.unpack(">256H", data)
            full_codes_checked += 1
            for method in POLICIES:
                trajectory = json.loads(((packet_root or path.parent) / image / method / "trace.json").read_text())
                if len(trajectory) != (0 if method == "Prefix" else (max(SUBSET_REGISTERS.values()) - 8) // 4):
                    raise ValueError(f"{image}/{method}: incorrect number of selection steps")
                active = {0, 1}
                snapshots = {0: active.copy()}
                for step, item in enumerate(trajectory, 1):
                    pool, scores, chosen = item["pool"], item["scores"], item["selected"]
                    if (len(pool) != 8 or len(set(pool)) != 8 or set(pool) & active
                            or not set(pool).issubset(range(64)) or len(scores) != 8
                            or not np.isfinite(scores).all() or pool[int(np.argmax(scores))] != chosen
                            or pool[0] != min(set(range(64)) - active)):
                        raise ValueError(f"{image}/{method}: inconsistent candidate data at step {step}")
                    active.add(chosen)
                    snapshots[step] = active.copy()
                for rate in RATES:
                    values = decoded[image, rate, method]
                    if method != "Prefix":
                        steps = (SUBSET_REGISTERS[rate] - 8) // 4
                        if {slot // 4 for slot in values} != snapshots[steps]:
                            raise ValueError(f"{image}/{method}/{rate}: packet quartet IDs disagree with trace")
                    for slot, code in values.items():
                        if original[slot] != code:
                            raise ValueError(f"{image}/{method}/{rate}: wrong source code in slot {slot}")
    return observed, metrics, len(payload_paths), full_codes_checked


def summarize(measurements, metrics, images, seed, draws):
    # Use identical resampling indices for all methods and endpoints. Each
    # bootstrap observation represents an original source image.
    n = len(images)
    indices = np.random.default_rng(seed).integers(n, size=(draws, n))
    endpoints = []
    contrasts = []
    for rate in RATES:
        series = {}
        for method in POLICIES:
            series[method] = {
                metric: np.array([measurements[image, rate, method][metric] for image in images])
                for metric in metrics
            }
            row = {"target_bits": rate, "policy": method, "images": n}
            for metric, values in series[method].items():
                row[metric + "_mean"] = float(values.mean())
                if metric.endswith("_s"):
                    row[metric + "_median"] = float(np.median(values))
                    row[metric + "_p95"] = float(np.quantile(values, 0.95))
                if metric.endswith("_mib"):
                    row[metric + "_max"] = float(values.max())
            endpoints.append(row)
        for comparator in POLICIES[1:]:
            for metric in metrics:
                difference = series["Joint8"][metric] - series[comparator][metric]
                lo, hi = np.quantile(difference[indices].mean(axis=1), (0.025, 0.975))
                contrasts.append({
                    "target_bits": rate, "contrast": f"Joint8 - {comparator}", "metric": metric,
                    "mean_difference": float(difference.mean()), "ci95_low": float(lo),
                    "ci95_high": float(hi), "joint_smaller": int((difference < 0).sum()),
                    "joint_larger": int((difference > 0).sum()), "ties": int((difference == 0).sum()),
                })
    means = {(row["target_bits"], row["policy"]): row for row in endpoints}
    if set(COMPONENTS).issubset(metrics):
        for row in endpoints:
            raw = {metric: row[metric + "_mean"] for metric in COMPONENTS}
            if not np.isclose(composite(raw), row["loss_mean"], rtol=1e-6, atol=1e-7):
                raise ValueError("Endpoint loss disagrees with the aggregated loss components")
    for row in contrasts:
        rate = row["target_bits"]
        left, right = row["contrast"].split(" - ")
        column = row["metric"] + "_mean"
        difference = means[rate, left][column] - means[rate, right][column]
        if (not np.isclose(row["mean_difference"], difference, rtol=1e-10, atol=1e-10)
                or row["joint_smaller"] + row["joint_larger"] + row["ties"] != n):
            raise ValueError("Paired contrasts disagree with endpoint summaries")
    return endpoints, contrasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="CSV with image_id,sha256 and optional relative_path")
    parser.add_argument("measurements", type=Path, help="one CSV row per original image, rate and policy")
    parser.add_argument("output", type=Path, help="write the verified JSON summary here")
    parser.add_argument("--packet-root", type=Path, help="require packet files and resolve packet_path here")
    parser.add_argument("--strict", action="store_true",
                        help="verify individual metric components, source code hashes, packet CRC/layout/values and scoring work")
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--draws", type=int, default=20000)
    args = parser.parse_args()
    if args.draws < 2:
        parser.error("--draws must exceed one")
    if args.output.resolve() in {args.manifest.resolve(), args.measurements.resolve()}:
        parser.error("output must differ from input files")
    manifest = load_manifest(args.manifest, args.strict)
    measures, metrics, checked_files, original_codes = read_measurements(
        args.measurements, manifest, args.packet_root, args.strict)
    endpoints, contrasts = summarize(measures, metrics, sorted(manifest), args.seed, args.draws)
    summary = {
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "measurements_sha256": hashlib.sha256(args.measurements.read_bytes()).hexdigest(),
        "image_count": len(manifest), "row_count": len(measures),
        "serialized_packet_files_checked": checked_files,
        "strict_wire_trajectory_and_objective_checks": args.strict,
        "image_full_code_arrays_verified": original_codes,
        "bootstrap": {"seed": args.seed, "draws": args.draws, "unit": "source image",
                      "interval": "pointwise percentile 95%", "rng": "NumPy default_rng"},
        "endpoints": endpoints, "paired_contrasts": contrasts,
    }
    args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
