"""Aggregate common-state rankings and the two signed terms in the MSE identity."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def summarize(root,out):
    out.mkdir(exist_ok=True,parents=True)
    rng=np.random.default_rng(20261129)
    rows=[]
    terms=[]
    for dataset in ("DIV2K","CLIC"):
        subjects=[json.loads(f.read_text(encoding="utf8")) for f in sorted((root/dataset).glob("*.json"))]
        if len(subjects)!=8:
            raise ValueError(f"Expected eight prespecified common states for {dataset}")
        bootstrap=rng.integers(len(subjects),size=(20000,len(subjects)))
        for key in subjects[0]["diagnostics"]:
            a=[s["diagnostics"][key] for s in subjects]
            regrets=np.array([v["regret"] for v in a])
            lows,highs=np.quantile(regrets[bootstrap].mean(1),[.025,.975])
            rows.append(dict(dataset=dataset,objective=key,images=len(subjects),
                             first_choice_disagreements=sum(v["mismatch"] for v in a),
                             reversed_pairs=sum(v["reversed_pairs"] for v in a),
                             pairs=sum(v["pair_count"] for v in a),mean_regret=float(regrets.mean()),
                             regret_ci_low=float(lows),regret_ci_high=float(highs)))
        allc=[c for s in subjects for c in s["candidates"]]
        assert len(allc)==64
        values=dict(dataset=dataset,images=len(subjects),groups=len(allc))
        for k in ("quadratic_cross","decoder_departure","measured_mse_residual","identity_error"):
            vector=np.array([c[k] for c in allc])
            values[k+"_mean"]=float(vector.mean())
            values[k+"_mean_abs"]=float(np.abs(vector).mean())
            values[k+"_max_abs"]=float(np.abs(vector).max())
        values["opposite_sign_terms"]=sum(c["quadratic_cross"]*c["decoder_departure"]<0 for c in allc)
        terms.append(values)
    for name,data in (("anchor_objectives",rows),("mse_residual_terms",terms)):
        with (out/(name+".csv")).open("w",newline="",encoding="utf8") as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]))
            writer.writeheader();writer.writerows(data)
    (out/"mechanism_summary.json").write_text(json.dumps(dict(anchor=rows,mse_terms=terms),indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mechanism_root",type=Path);p.add_argument("output",type=Path)
    args=p.parse_args()
    summarize(args.mechanism_root,args.output)
