"""Summarize fixed-packet probe latency and device conditions around timing trials."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def main(root,output):
    paths=sorted((root/"timing").rglob("*.json"), key=lambda p:p.as_posix())
    logs=[json.loads(p.read_bytes()) for p in paths]
    if len(logs)!=64:
        raise ValueError("Expected eight methods on each of eight images")
    with (root/"timing_telemetry.csv").open(encoding="utf8",newline="") as f:
        samples=list(csv.DictReader(f))
    rows=[]
    for trial in logs:
        before=trial["calibration_prefix56_before_s"]
        after=trial["calibration_prefix56_after_s"]
        if len(before)!=3 or len(after)!=3 or min(before+after)<=0:
            raise ValueError("Incomplete fixed-packet calibration")
        background=trial["background_utilization_pct"]
        if len(background)!=3 or not all(0<=reading<=100 for reading in background):
            raise ValueError("Incomplete background-utilization sampling")
        rows_in=[s for s in samples if trial["wall_start_utc_s"]<=float(s["unix_s"])<=trial["wall_end_utc_s"]]
        own=str(trial["process_id"])
        def med(field):
            vals=[float(s[field]) for s in rows_in if s["gpu_query_exit"]=="0" and s[field] not in ("","N/A","[N/A]")]
            return float(np.median(vals)) if vals else None
        rows.append(dict(image=trial["image_id"],policy=trial["policy"],block=trial["timing_block"],
            probe_before_s=float(np.median(before)),probe_after_s=float(np.median(after)),
            probe_median_s=float(np.median(before+after)),gpu_samples=len(rows_in),max_pretrial_gpu_pct=max(background),
            sender_s=trial["rows"][0]["sender_s"],
            samples_with_other_python=sum(any(p!=own for p in s["compute_python_pids"].split("|") if p)
                                          for s in rows_in if s["process_query_exit"]=="0"),
            gpu_clock_MHz_median=med("clock_MHz"),temperature_C_median=med("temperature_C"),power_W_median=med("power_W")))
    groups={}
    for method in sorted({r["policy"] for r in rows}):
        rs=[r for r in rows if r["policy"]==method]
        groups[method]=float(np.median([r["probe_median_s"] for r in rs]))
    summary=dict(policies=groups,policy_median_min_s=min(groups.values()),policy_median_max_s=max(groups.values()),
        timed_trials=len(rows),trials_with_telemetry=sum(r["gpu_samples"]>0 for r in rows),
        sampled_trials_with_other_python=sum(r["samples_with_other_python"]>0 for r in rows),
        note="Process residency does not identify per-process utilization. The short search-free trials may fall between telemetry samples.")
    trials={(r["image"],r["policy"]):r for r in rows}
    subsets=[]
    for a,b in (("JointLegacy","Joint8"),("AdditiveLegacy","Additive8"),("SwapMatched","Joint8")):
        eligible=[]
        for ident in sorted({r["image"] for r in rows}):
            left,right=trials[ident,a],trials[ident,b]
            probes=left["probe_median_s"],right["probe_median_s"]
            if max(left["max_pretrial_gpu_pct"],right["max_pretrial_gpu_pct"])<=15 and max(probes)/min(probes)<=1.10:
                eligible.append((left["sender_s"],right["sender_s"]))
        subsets.append(dict(first=a,second=b,images=len(eligible),
                            first_over_second_median=float(np.median([x/y for x,y in eligible])) if eligible else None))
    summary["matched_background_comparisons"]=subsets
    output.mkdir(parents=True,exist_ok=True)
    with (output/"timing_load.csv").open("w",encoding="utf8",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    (output/"timing_load.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("root",type=Path);ap.add_argument("output",type=Path)
    args=ap.parse_args();main(args.root,args.output)
