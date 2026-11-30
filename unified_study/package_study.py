"""Package and verify the measured unified study, excluding datasets and weights."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile


def main(args):
    support=Path(__file__).resolve().parents[1]
    study=support/"unified_study"
    from summarize_timing_load import main as summarize_timing_load
    summarize_timing_load(args.run,args.analysis)
    members={}
    def add(name,path):
        if name in members or not path.is_file():
            raise ValueError(f"Missing or repeated entry: {name}")
        members[name]=path
    add("README.md",study/"README.md")
    add("PROTOCOL.md",study/"PROTOCOL.md")
    for p in sorted(study.glob("*.py")):
        if p.name != "revise_prose.py":
            add("support/unified_study/"+p.name,p)
    for name in ("evaluate_flextok.py","frozen_metrics.py","evaluate_prefix_local9.py","packet_format.py","capture_decoder.py","runtime/model_loader.py"):
        add("support/"+name,support/name)
    original=args.legacy_clic or support/"runs/clic"
    add("archived_clic/frozen_run.json",original/"frozen_run.json")
    add("archived_clic/endpoints.csv",original/"endpoints.csv")
    original_swaps=args.legacy_swaps or support/"runs/prefix_local9"
    add("archived_swaps/frozen_run.json",original_swaps/"frozen_run.json")
    for d in sorted(original.iterdir()):
        if not (d/"Joint8"/"trace.json").is_file():
            continue
        add("archived_clic/"+d.name+"/source_codes.u16be",d/"source_codes.u16be")
        for f in sorted((original_swaps/d.name).iterdir()):
            if f.suffix in (".bin",".json",".u16be"):
                add("archived_swaps/"+d.name+"/"+f.name,f)
        for method in ("Joint8","Additive8","Prefix"):
            for f in sorted((d/method).iterdir()):
                if f.suffix in (".bin",".json"):
                    add("archived_clic/"+d.name+"/"+method+"/"+f.name,f)
    for name in ("manifest.json","environment.json","cohort_overlap.json","timing_telemetry.csv"):
        add("run/"+name,args.run/name)
    for folder in ("results","timing","mechanism","source_codes"):
        for p in sorted((args.run/folder).rglob("*")):
            if p.is_file() and p.suffix in (".json",".u16be"):
                add("run/"+p.relative_to(args.run).as_posix(),p)
    provenance=args.run/"provenance"
    for p in sorted(provenance.rglob("*")):
        if p.is_file() and p.suffix in (".py",".json"):
            add("run/"+p.relative_to(args.run).as_posix(),p)
    for p in sorted(args.analysis.rglob("*")):
        if p.is_file() and p.suffix.lower() in (".json",".csv",".pdf",".tex"):
            add("analysis/"+p.relative_to(args.analysis).as_posix(),p)
    add("verification.json",args.audit)
    audit=json.loads(args.audit.read_text(encoding="utf8"))
    # Package is constructed only after executing the independent final verifier.
    for name in ("core","swap","size","precision","swapfull","loss","mechanism","timing"):
        if (args.run/(name+".exit")).read_text().strip()!="0":
            raise ValueError(f"Incomplete stage: {name}")
    checks={}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent,delete=False) as f:
        temp=Path(f.name)
    try:
        with zipfile.ZipFile(temp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
            for name,path in sorted(members.items()):
                data=path.read_bytes()
                archive.writestr(name,data)
                checks[name]=hashlib.sha256(data).hexdigest()
            archive.writestr("SHA256SUMS.txt","".join(f"{h}  {n}\n" for n,h in checks.items()))
        with zipfile.ZipFile(temp) as archive:
            if archive.testzip() is not None or len(archive.namelist())!=len(members)+1:
                raise ValueError("Package integrity test failed")
            for n,h in checks.items():
                if hashlib.sha256(archive.read(n)).hexdigest()!=h:
                    raise ValueError(f"Member checksum mismatch: {n}")
        os.replace(temp,args.output)
    finally:
        temp.unlink(missing_ok=True)
    print(len(members)+1,"verified files;",args.output.stat().st_size,"bytes")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    for key in ("run","analysis","audit","output"):
        ap.add_argument(key,type=Path)
    ap.add_argument("--legacy-clic",type=Path)
    ap.add_argument("--legacy-swaps",type=Path)
    main(ap.parse_args())
