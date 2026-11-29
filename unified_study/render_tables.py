"""Render manuscript LaTeX from the unified study's audited numerical output."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from analyze import ImageBootstrap, ids_digest, seed_label


POLICY_LABELS = dict(Prefix="Official prefix", Local9="9-call prefix swaps",
    Joint8="Joint, optimized", Additive8="Additive, optimized", SwapMatched="Matched prefix swaps",
    Swap99="99-call prefix swaps", JointLegacy="Joint, original", AdditiveLegacy="Additive, original")
DATASETS = ("DIV2K", "CLIC")
RATES = (896, 1088, 1280)


def read_csv(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as data:
        return list(csv.DictReader(data))


def find(rows, **keys):
    matches = [r for r in rows if all(r.get(k) == v for k, v in keys.items())]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous summary selection: {keys}")
    return matches[0] if matches else None


def number(value, digits, signed=False):
    value=float(value)
    if abs(value)<.5*10**(-digits):
        return format(0, "."+str(digits)+"f")
    return format(value, ("+" if signed else "") + "." + str(digits) + "f")


def interval(result, digits, scale=1.0):
    mean = number(result["mean_advantage"] * scale, digits, True)
    if result["ci95_low"] is None:
        return f"${mean}$"
    low = number(result["ci95_low"] * scale, digits, True)
    high = number(result["ci95_high"] * scale, digits, True)
    return rf"${mean}\,[{low},{high}]$"


def make_table(label, caption, align, headers, body):
    if not body:
        return None
    start = [r"\begin{table}[tbp]", r"\centering\scriptsize\setlength{\tabcolsep}{3.3pt}",
             r"\caption{" + caption + "}", r"\label{tab:unified_" + label + "}",
             r"\begin{tabular}{@{}" + align + r"@{}}\toprule"]
    lines = [" & ".join(str(c) for c in row) + r" \\" for row in [headers, *body]]
    lines.insert(1, r"\midrule")
    return "\n".join(start + lines + [r"\bottomrule\end{tabular}", r"\end{table}"]) + "\n"


def raw_index(data):
    return {(r["dataset"], r["precision"], int(r["bits"]), r["policy"], r["image_id"], int(r["seed"])): r for r in data}


def paired_images(idx, dataset, bits, specs, seeds):
    available = [{image for d, p, n, method, image, s in idx
                  if (d,p,n,method,s)==(dataset,precision,bits,policy,seed)}
                 for precision, policy in specs for seed in seeds]
    return sorted(set.intersection(*available))


def estimate(idx, dataset, precision, bits, policy, images, seeds, metric):
    return np.mean([float(idx[dataset,precision,bits,policy,image,seed][metric]) for image in images for seed in seeds])


def assert_sample(row, images):
    if row["images"] != len(images) or row["image_ids_sha256"] != ids_digest(images):
        raise ValueError("The absolute means and paired effect would use different images")


def primary(summary, idx, coverage):
    body = []
    effects = summary["paired_contrasts"]
    seeds = tuple(summary["requested_seeds"])
    for data in DATASETS:
        for bits in RATES:
            keys = dict(dataset=data, precision="bf16", bits=bits, kind="policy", reference="Joint8", comparator="Additive8",
                        scope="all_requested", seeds=seed_label(seeds))
            loss, psnr = (find(effects, metric=m, **keys) for m in ("loss","psnr_db"))
            if not loss or not psnr:
                continue
            ids = paired_images(idx, data, bits, (("bf16","Joint8"),("bf16","Additive8")), seeds)
            assert_sample(loss, ids)
            abs_means = [estimate(idx,data,"bf16",bits,m,ids,seeds,"loss") for m in ("Joint8","Additive8")]
            body.append((data, bits, len(ids), *[number(x,4) for x in abs_means], interval(loss,4), interval(psnr,2)))
            coverage[f"primary:{data}:{bits}"] = len(ids)
    return make_table("primary",
        r"Unified FlexTok verification with BF16 model autocast. The middle columns give absolute composite losses. "
        r"Loss advantage is Additive minus Joint and PSNR advantage is Joint minus Additive (dB). "
        r"Each image contributes one observation after averaging its matched seeds (" + seed_label(seeds)
        + r"). Brackets give percentile 95\% image-bootstrap intervals. The prespecified primary rate is 1088 bits.",
        "lrrr rll".replace(" ",""), ["Dataset","Bits","Images","Joint","Additive","Loss advantage","PSNR advantage"],body)


def seeds_table(summary):
    effects = summary["paired_contrasts"]
    seeds = tuple(summary["requested_seeds"])
    body = []
    for data in DATASETS:
        for metric,label,digits in (("loss","Loss",4),("psnr_db","PSNR (dB)",2)):
            base = dict(dataset=data, precision="bf16", bits=1088, kind="policy",reference="Joint8", comparator="Additive8",metric=metric)
            pooled = find(effects,scope="all_requested",seeds=seed_label(seeds),**base)
            if not pooled:
                continue
            points=[]
            for seed in seeds:
                q=find(effects,scope="per_seed_on_complete_images",seeds=str(seed),**base)
                if not q:
                    q=find(effects,scope="per_seed",seeds=str(seed),**base)
                if not q or q["image_ids_sha256"] != pooled["image_ids_sha256"]:
                    raise ValueError(f"Seed cohort mismatch in {data}/{seed}")
                points.append(number(q["mean_advantage"],digits,True))
            body.append([data,label,pooled["images"],*points])
    return make_table("seeds",
        r"Seed-specific mean advantages of Joint over Additive at 1088 bits. The same images enter each column. "
        r"Each seed controls posterior sampling, initial flow noise and candidate proposals. "
        r"Loss is Additive minus Joint and PSNR is Joint minus Additive.",
        "llr"+"r"*len(seeds),["Dataset","Metric","Images",*["Seed "+str(s) for s in seeds]],body)


def precision_table(summary, idx, coverage):
    seeds = tuple(summary["precision_seeds"])
    specs = [(p,m) for p in ("bf16","fp32") for m in ("Joint8","Additive8")]
    body=[]
    for data in DATASETS:
        ids=paired_images(idx,data,1088,specs,seeds)
        if not ids:
            continue
        for metric,label,digits in (("loss","Loss",4),("psnr_db","PSNR (dB)",2)):
            d=find(summary["paired_contrasts"],dataset=data,precision="fp32_minus_bf16",bits=1088,
                kind="precision_interaction",reference="Joint8 advantage over Additive8 in FP32",
                comparator="same advantage in BF16",metric=metric,scope="all_requested",seeds=seed_label(seeds))
            if not d:
                continue
            assert_sample(d,ids)
            estimates=[]
            for p in ("bf16","fp32"):
                a=estimate(idx,data,p,1088,"Additive8",ids,seeds,metric)
                j=estimate(idx,data,p,1088,"Joint8",ids,seeds,metric)
                estimates.append(a-j if metric=="loss" else j-a)
            if not np.isclose(estimates[1]-estimates[0],d["mean_advantage"],atol=1e-12):
                raise ValueError(f"Precision interaction sign mismatch: {data}/{metric}")
            body.append([data,label,len(ids),*[number(x,digits,True) for x in estimates],interval(d,digits)])
            coverage[f"precision:{data}"]=len(ids)
    return make_table("precision",
        r"Precision sensitivity at 1088 bits on four-way matched image--seed records (seeds "+seed_label(seeds)
        + r"). Entries under BF16 and FP32 are mean advantages of Joint over Additive, oriented as in Table~\ref{tab:unified_primary}. "
        r"The final column gives the change in that advantage (FP32 minus BF16) with a paired 95\% interval.",
        "llrrrl",["Dataset","Metric","Images","BF16","FP32","Precision interaction"],body)


def budget_table(summary, analysis, coverage):
    endpoints=read_csv(analysis/"archive_swap_endpoints.csv")
    effects=summary.get("archived_swap_contrasts",[])
    body=[]
    for bits,query in ((896,64),(1088,88),(1280,112),(1088,99)):
        baseline="Swap99" if query==99 else "SwapMatched"
        ref="JointLegacy" if query==99 else "Joint8-certified"
        rows=[r for r in endpoints if r["reference"]==ref and r["comparator"]==baseline and int(r["bits"])==bits]
        if not rows:
            continue
        keys=dict(dataset="CLIC",precision="bf16",bits=bits,kind="archive_matched",reference=ref,comparator=baseline,scope="per_seed",seeds="17")
        loss,psnr=(find(effects,metric=m,**keys) for m in ("loss","psnr_db"))
        if not loss or not psnr:
            raise ValueError(f"Missing matched-swap contrast at {bits}/{query}")
        ids=sorted(r["image_id"] for r in rows)
        assert_sample(loss,ids)
        if any(int(r["queries_per_method"])!=query for r in rows):
            raise ValueError("Inconsistent search budget")
        j=np.mean([float(r["reference_loss"]) for r in rows])
        w=np.mean([float(r["comparator_loss"]) for r in rows])
        body.append([bits,query,len(ids),number(j,4),number(w,4),interval(loss,4),interval(psnr,2)])
        coverage[f"swap:{bits}:{query}"]=len(ids)
    return make_table("budget",
        r"Compute-matched comparisons on CLIC at identical serialized packet lengths, seed 17. Decodes are the per-method search budget. "
        r"The 64/88/112-call Joint endpoints are certified from unique candidate maxima in the archived search traces after removal of the common current-state decode. "
        r"The 99-call row uses the measured original Joint search. The last two columns are Swap minus Joint for loss and Joint minus Swap for PSNR (dB), with paired 95\% intervals.",
        "rrr rrll".replace(" ",""),["Bits","Decodes","Images","Joint loss","Swap loss","Loss advantage","PSNR advantage"],body)


def group_table(summary,idx,coverage):
    sizes=(1,2,4,8); policies=["Group"+str(g) for g in sizes]
    ids=paired_images(idx,"DIV2K",1088,[("bf16",p) for p in policies],(17,))
    body=[]
    if ids:
        boot=ImageBootstrap(summary["bootstrap_draws"],summary["bootstrap_seed"])
        ref=np.array([float(idx["DIV2K","bf16",1088,"Group4",i,17]["loss"]) for i in ids])
        for g,policy in zip(sizes,policies):
            obs=[idx["DIV2K","bf16",1088,policy,i,17] for i in ids]
            calls={int(r["queries"]) for r in obs}
            if calls!={96}:
                raise ValueError(f"Group size {g} has unmatched search budget {calls}")
            loss=np.array([float(r["loss"]) for r in obs])
            gain=loss-ref
            lo,hi=boot.intervals(gain[:,None])
            effect=dict(mean_advantage=float(gain.mean()),ci95_low=lo[0],ci95_high=hi[0])
            body.append([g,32//g,3*g,96,number(loss.mean(),4),number(np.mean([float(r["psnr_db"]) for r in obs]),2),
                         "---" if g==4 else interval(effect,4)])
        coverage["group:DIV2K"]=len(ids)
    return make_table("group",
        fr"Group-size ablation on {len(ids)} disjoint DIV2K validation images, seed 17. All methods transmit 40 values and the same 256-bit register bitmap, totaling 1088 serialized bits. "
        r"Steps and candidates per step vary inversely at 96 search decodes. The last column gives each method's loss minus the four-token loss with a paired 95\% interval.",
        "rrrrrrl",["Size","Steps","Width","Decodes","Loss","PSNR (dB)",r"Loss vs.\ size 4"],body)


def objective_table(summary,idx,coverage):
    body=[]
    specs=[("bf16",p) for p in ("Joint8","Additive8","JointMSE","AdditiveMSE")]
    for data in DATASETS:
        ids=paired_images(idx,data,1088,specs,(17,))
        if not ids:
            continue
        for objective,j,a in (("Composite","Joint8","Additive8"),("RGB MSE","JointMSE","AdditiveMSE")):
            keys=dict(dataset=data,precision="bf16",bits=1088,kind="objective_crossover",
                      scope="per_seed",seeds="17",reference=j,comparator=a)
            stats=[find(summary["paired_contrasts"],metric=m,**keys) for m in ("loss","mse","psnr_db")]
            for r in stats:
                if r is None:
                    raise ValueError("Missing crossover objective contrast")
                assert_sample(r,ids)
            body.append([data,objective,len(ids),interval(stats[0],4),interval(stats[1],2,1000),interval(stats[2],2)])
            coverage[f"objective:{data}"]=len(ids)
    return make_table("objective",
        r"Joint versus Additive after complete 1088-bit searches minimizing the indicated objective. "
        r"All four policies are evaluated on the same images, seed 17, with BF16 autocast. Differences are Additive minus Joint for composite loss and RGB MSE, and Joint minus Additive for PSNR (dB). Brackets give paired 95\% intervals.",
        "llrlll",["Dataset","Search objective","Images","Loss advantage",r"MSE advantage ($\times10^3$)","PSNR advantage"],body)


def timing_table(summary,coverage):
    rows=summary["verified_timing"]; pairs=summary["paired_timing"]; body=[]
    for p in ("Prefix","Local9","SwapMatched","Joint8","JointLegacy","Additive8","AdditiveLegacy","Swap99"):
        r=find(rows,dataset="CLIC",precision="bf16",bits=1088,policy=p)
        if not r:
            continue
        calls=r["queries_min"]
        if calls!=r["queries_max"] or calls is None:
            raise ValueError(f"Uncertain call count for timed policy {p}")
        speed="---"
        if p in ("Joint8","Additive8"):
            old={"Joint8":"JointLegacy","Additive8":"AdditiveLegacy"}[p]
            ratio=find(pairs,dataset="CLIC",precision="bf16",bits=1088,reference=p,comparator=old)
            if ratio:
                speed=number(ratio["median_sender_ratio_comparator_over_reference"],2)
        rx=r["receiver_s_median"]
        body.append([POLICY_LABELS[p],r["images"],calls,number(r["sender_s_median"],3),
                     number(rx,3) if rx is not None else "---",speed])
        coverage[f"timing:{p}"]=r["images"]
    return make_table("timing",
        r"Standalone sender and receiver measurements on CLIC at 1088 bits, seed 17, on one warmed RTX 3060. "
        r"Times are image medians in seconds. Speedup is the median per-image ratio of original to optimized sender time within the same timing block.",
        "lrrrrr",["Policy","Images","Decodes","Sender (s)","Receiver (s)",r"Speedup ($\times$)"],body)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("analysis",type=Path);ap.add_argument("output",type=Path)
    ap.add_argument("--require-complete",action="store_true",help="Check the coverage prescribed in PROTOCOL.md before delivery")
    args=ap.parse_args()
    summary=json.loads((args.analysis/"analysis.json").read_text(encoding="utf8"))
    idx=raw_index(read_csv(args.analysis/"per_image_seed.csv")); coverage={}
    tables=dict(primary=primary(summary,idx,coverage),seed_sensitivity=seeds_table(summary),
                precision_sensitivity=precision_table(summary,idx,coverage),matched_budget=budget_table(summary,args.analysis,coverage),
                group_size=group_table(summary,idx,coverage),objective=objective_table(summary,idx,coverage),timing=timing_table(summary,coverage))
    expected={f"primary:{d}:{b}":8 for d in DATASETS for b in RATES}
    expected.update({f"{arm}:{d}":4 for arm in ("precision","objective") for d in DATASETS})
    expected.update({f"swap:{b}:{q}":41 for b,q in ((896,64),(1088,88),(1280,112),(1088,99))})
    expected.update({"group:DIV2K":8,**{f"timing:{p}":8 for p in POLICY_LABELS}})
    missing={k:dict(expected=n,observed=coverage.get(k,0)) for k,n in expected.items() if coverage.get(k,0)!=n}
    if args.require_complete and missing:
        raise ValueError(f"Planned cohorts incomplete: {missing}")
    args.output.mkdir(parents=True,exist_ok=True)
    for name,table in tables.items():
        path=args.output/(name+".tex")
        if table:
            path.write_text(table,encoding="utf8")
        elif path.exists():
            path.unlink()
    (args.output/"results_tables.tex").write_text("\n".join(t for t in tables.values() if t),encoding="utf8")
    manifest=dict(tables=[k for k,v in tables.items() if v],coverage=coverage,planned_coverage_gaps=missing)
    (args.output/"table_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
    print(json.dumps(manifest))


if __name__=="__main__":
    main()
