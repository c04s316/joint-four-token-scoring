"""Audit, summarize, and package a completed unified run with one interpreter."""
import argparse
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent


def main(args):
    root=args.run.resolve()
    out=root/"analysis"
    base=[sys.executable,"-u"]
    code=lambda f:str(HERE/f)
    jobs=[
        ["audit_study.py",root,"--final","--weights","--legacy-clic",args.legacy_clic,"--legacy-swaps",args.legacy_swaps,"--output",root/"final_integrity.json"],
        ["analyze.py",root/"results",out,"--archived-clic",args.legacy_clic,"--timing-file",root/"timing"],
        ["exact_primary_bootstrap.py",root,"--output",out/"exact_primary_bootstrap.json"],
        ["summarize_mechanism.py",root/"mechanism",out],
        ["summarize_timing_load.py",root,out],
        ["render_tables.py",out,out/"tex","--require-complete"],
        ["package_study.py",root,out,root/"final_integrity.json",args.zip,"--legacy-clic",args.legacy_clic,"--legacy-swaps",args.legacy_swaps],
        ["audit_study.py",root,"--final","--weights","--legacy-clic",args.legacy_clic,"--legacy-swaps",args.legacy_swaps,
         "--package",args.zip,"--output",root/"package_integrity.json"]]
    for i,(tool,*params) in enumerate(jobs):
        log=root/f"postprocess_{i+1}_{Path(tool).stem}.log"
        with log.open("w",encoding="utf8") as f:
            result=subprocess.run(base+[code(tool),*map(str,params)],stdout=f,stderr=subprocess.STDOUT)
        if result.returncode:
            print(log.read_text(encoding="utf8",errors="replace")[-2400:],flush=True)
            raise SystemExit(result.returncode)
        print(tool,"ok",flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    for name in ("run","zip"):ap.add_argument(name,type=Path)
    ap.add_argument("--legacy-clic",type=Path,default=HERE.parent/"runs/clic")
    ap.add_argument("--legacy-swaps",type=Path,default=HERE.parent/"runs/prefix_local9")
    main(ap.parse_args())
