"""Record aggregate GPU state while the endpoint evaluator is running."""

import argparse
import csv
import io
import json
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
import statistics
import subprocess
import time


def rows(nvidia_smi, query):
    data = subprocess.run(
        [nvidia_smi, "-i", "0", query, "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=12,
    )
    return [[item.strip() for item in row] for row in csv.reader(io.StringIO(data.stdout)) if row]


def optional_number(value):
    try:
        return float(value)
    except ValueError:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvidia-smi", default="nvidia-smi")
    parser.add_argument("--our-pid", required=True, type=int)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--interval", default=15, type=float)
    args = parser.parse_args()
    target = args.run / "gpu_load.csv"
    measures = ("gpu_util_pct", "memory_util_pct", "memory_used_mib", "graphics_clock_mhz", "temperature_c", "power_w")
    fields = ("utc", *measures, "evaluator_context_seen", "other_compute_contexts", "other_python_contexts", "query_status")
    collected = []
    with target.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        while True:
            tick = time.monotonic()
            row = {"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "query_status": "ok"}
            try:
                values = rows(args.nvidia_smi, "--query-gpu=utilization.gpu,utilization.memory,memory.used,clocks.gr,temperature.gpu,power.draw")[0]
                row.update(zip(measures, map(optional_number, values), strict=True))
                processes = rows(args.nvidia_smi, "--query-compute-apps=pid,process_name")
                processes = [(int(pid), PureWindowsPath(name).name.lower()) for pid, name in processes if pid.isdecimal()]
                row["evaluator_context_seen"] = int(any(pid == args.our_pid for pid, _ in processes))
                row["other_compute_contexts"] = sum(pid != args.our_pid for pid, _ in processes)
                row["other_python_contexts"] = sum(pid != args.our_pid and name in ("python", "python.exe", "pythonw.exe") for pid, name in processes)
            except (subprocess.SubprocessError, OSError, IndexError, ValueError) as exc:
                row["query_status"] = type(exc).__name__
            writer.writerow(row)
            f.flush()
            collected.append(row)
            if (args.run / "exit-code.txt").exists() or (args.run / "endpoints.csv").exists():
                break
            time.sleep(max(0, args.interval - (time.monotonic() - tick)))
    samples = [row for row in collected if row["query_status"] == "ok"]
    summary = {
        "coverage_start_utc": collected[0]["utc"], "coverage_end_utc": collected[-1]["utc"],
        "samples": len(collected), "successful_samples": len(samples), "nominal_interval_s": args.interval,
        "samples_with_other_python_context": sum(row["other_python_contexts"] > 0 for row in samples),
        "samples_with_evaluator_context": sum(row["evaluator_context_seen"] for row in samples),
        "notes": "Logging started after evaluator launch. Utilization covers the whole GPU. CUDA-context residency does not measure per-process GPU activity. No process names or identifiers are published.",
    }
    for measure in measures:
        values = [row[measure] for row in samples if row[measure] is not None]
        if values:
            summary[measure] = {"min": min(values), "median": statistics.median(values), "max": max(values)}
    (args.run / "gpu_load_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
