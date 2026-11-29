"""Complete group and singleton scores on common initial states under six losses."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from study import Study, SUPPORT, official, slots, write_json


def measure_image(study, prepared, rgb):
    m=study.metrics.measure(prepared,rgb)
    return dict(composite=m["loss"],mse=float((prepared[0]-rgb).square().mean()),
                lpips=m["lpips"],structure=1-m["ms_ssim"],color=m["delta_e00"]/25,
                semantic=1-m["clip_cosine"])


def audit(study,dataset,entry):
    ident=entry["image_id"]
    path=study.output/"mechanism"/dataset/(ident+".json")
    if path.exists():
        return
    with Image.open(study.dirs[dataset]/(ident+".png")) as picture:
        ref=official.rgb_tensor(picture.convert("RGB"))
    official.SEED=17
    codes=study.engine.encoding(ref)
    prepared=study.metrics.prepare(ref)
    known=list(range(8))
    y=study.engine.image(codes,known)
    base=measure_image(study,prepared,y)
    old=y.double().cpu().numpy()
    residual=ref.double().cpu().numpy()-old
    pool=[2,*np.random.default_rng(17).permutation(np.arange(3,64))[:7].tolist()]
    candidates=[]
    for g in pool:
        ds=[]
        scores=[]
        for i in slots([g]):
            one=study.engine.image(codes,known+[i])
            scores.append(measure_image(study,prepared,one))
            ds.append(one.double().cpu().numpy()-old)
        together=study.engine.image(codes,known+slots([g]))
        group_scores=measure_image(study,prepared,together)
        total=sum(ds)
        error=together.double().cpu().numpy()-old-total
        cross=-2*sum(float(np.mean(ds[i]*ds[j])) for i in range(4) for j in range(i))
        decoder=2*float(np.mean((residual-total)*error))-float(np.mean(error*error))
        joint={k:base[k]-group_scores[k] for k in base}
        additive={k:sum(base[k]-m[k] for m in scores) for k in base}
        measured=joint["mse"]-additive["mse"]
        if abs(cross+decoder-measured)>5e-7:
            raise ValueError("MSE identity check failed")
        candidates.append(dict(group=g,joint_gain=joint,additive_gain=additive,
                               quadratic_cross=cross,decoder_departure=decoder,
                               measured_mse_residual=measured,identity_error=cross+decoder-measured))
    diagnostics={}
    for key in base:
        j=np.array([c["joint_gain"][key] for c in candidates])
        a=np.array([c["additive_gain"][key] for c in candidates])
        ij,ia=int(np.argmax(j)),int(np.argmax(a))
        reversals=sum((j[i]-j[k])*(a[i]-a[k])<0 for i in range(len(j)) for k in range(i))
        diagnostics[key]=dict(joint_winner=pool[ij],additive_winner=pool[ia],mismatch=ij!=ia,
            regret=float(j[ij]-j[ia]),reversed_pairs=int(reversals),pair_count=28)
    write_json(path,dict(dataset=dataset,image_id=ident,anchor=list(range(8)),seed=17,
                  precision="bf16",base=base,diagnostics=diagnostics,candidates=candidates))
    print(dataset,ident,diagnostics["mse"],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--div",type=Path,required=True)
    ap.add_argument("--clic",type=Path,default=SUPPORT/"datasets/clic2020_professional_valid/images")
    ap.add_argument("--output",type=Path,default=SUPPORT/"runs/unified_20261129")
    args=ap.parse_args()
    args.precision="bf16"
    torch.set_num_threads(4)
    with torch.inference_mode():
        study=Study(args)
        for dataset in ("DIV2K","CLIC"):
            for item in study.cohorts[dataset][:8]:
                audit(study,dataset,item)
