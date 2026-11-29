"""Run the controlled FlexTok comparison on the two manifest-defined cohorts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
SUPPORT = HERE.parent
sys.path.insert(0, str(SUPPORT))
import evaluate_flextok as official
from capture_decoder import CapturedDecoder
from frozen_metrics import FrozenMetrics
from packet_format import serialize, deserialize

BITS = {896: 40, 1088: 52, 1280: 64}
SEEDS = [17, 42, 2026]
CORE = ["Joint8", "Additive8", "Prefix"]
sha = lambda b: hashlib.sha256(b).hexdigest()


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    official.save_atomic(path, (json.dumps(obj, ensure_ascii=False, indent=1, allow_nan=False) + "\n").encode())


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def background_utilization():
    """Measure the active device while this trial is idle, before any timed work."""
    executable = shutil.which("nvidia-smi") or "C:/Windows/System32/nvidia-smi.exe"
    gpu = "GPU-" + str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid).removeprefix("GPU-")
    command = [executable, "-i", gpu, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]
    recent = []
    start = time.monotonic()
    while True:
        reading = int(subprocess.check_output(command, text=True, timeout=12).strip())
        recent = (recent + [reading])[-3:]
        if len(recent) == 3 and (max(recent) <= 15 or time.monotonic() - start >= 30):
            return recent
        time.sleep(1)


def slots(groups, size=4):
    return [g*size+i for g in sorted(groups) for i in range(size)]


def select_cohorts(divdir, clicdir, root):
    if (root/"manifest.json").exists():
        return json.loads((root/"manifest.json").read_text(encoding="utf8"))
    allsets = {}
    digests = {}
    for name, folder, expected in [("DIV2K", divdir, 100), ("CLIC", clicdir, 41)]:
        paths = list(folder.glob("*.png"))
        if len(paths) != expected:
            raise ValueError(f"{name}: {len(paths)} inputs, expected {expected}")
        order = sorted(paths, key=lambda p: sha(("unified-flextok-v1|"+name+"|"+p.stem).encode()))
        entries = []
        for i,p in enumerate(order):
            digest = sha(p.read_bytes())
            if digest in digests:
                raise ValueError(f"Duplicate content {name}/{p.stem} and {digests[digest]}")
            digests[digest] = (name,p.stem)
            entries.append(dict(image_id=p.stem,sha256=digest,rank=i+1,
                                cohort="core" if i<8 else ("size" if name=="DIV2K" and i<16 else "remaining")))
        allsets[name]=entries
    write_json(root/"manifest.json", allsets)
    return allsets


class Study:
    def __init__(self, args):
        self.args = args
        self.output = args.output
        self.dirs = dict(DIV2K=args.div, CLIC=args.clic)
        stage=getattr(args,"stage","mechanism")
        hashes={}
        for path in (Path(__file__),HERE/"local_search.py",HERE/"mask_packet.py",HERE/"mechanism.py",
                     SUPPORT/"evaluate_flextok.py",SUPPORT/"frozen_metrics.py",SUPPORT/"packet_format.py",
                     SUPPORT/"capture_decoder.py",SUPPORT/"runtime/model_loader.py"):
            exact=path.read_bytes()
            digest=sha(exact)
            hashes[path.name]=digest
            archive=self.output/"provenance"/"sources"/(digest+".py")
            archive.parent.mkdir(parents=True,exist_ok=True)
            if not archive.exists():
                official.save_atomic(archive,exact)
        write_json(self.output/"provenance"/f"{stage}_{args.precision}.json",hashes)
        self.cohorts = select_cohorts(args.div, args.clic, args.output)
        self.engine = official.Receiver(official.load_model(), args.precision)
        self.metrics = FrozenMetrics(SUPPORT/"runtime"/"clip-vit-base-patch32")
        self.engine.model.pipeline.model = CapturedDecoder(self.engine)
        # Build both CUDA Graph branches and metric kernels outside measured blocks.
        name=self.cohorts["DIV2K"][0]["image_id"]
        with Image.open(args.div/(name+".png")) as im:
            ref=official.rgb_tensor(im.convert("RGB"))
        codes=self.engine.encoding(ref)
        self.calibration_codes=codes
        img=self.engine.image(codes,list(range(44)),True)
        self.metrics.measure(self.metrics.prepare(ref),img)
        self.engine.image(codes,slots([0,1,3]))
        clock()
        if getattr(args,"stage",None)=="swap" and args.precision=="bf16":
            self.backfill_core_codes()

    def calibration(self):
        durations=[]
        for _ in range(3):
            t=clock()
            self.engine.image(self.calibration_codes,list(range(56)),True)
            durations.append(clock()-t)
        return durations

    def store_codes(self,dataset,ident,seed,codes):
        data=codes.detach().cpu().numpy().astype(">u2").tobytes()
        if len(data)!=512:
            raise ValueError("Expected 256 uint16 source codes")
        path=self.output/"source_codes"/dataset/ident/self.args.precision/f"{seed}.u16be"
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():
            if path.read_bytes()!=data:
                raise ValueError(f"Non-repeatable source encoding: {path}")
        else:
            official.save_atomic(path,data)
        return sha(data)

    def backfill_core_codes(self):
        for dataset, entries in self.cohorts.items():
            for entry in entries[:8]:
                ident=entry["image_id"]
                with Image.open(self.dirs[dataset]/(ident+".png")) as im:
                    ref=official.rgb_tensor(im.convert("RGB"))
                for seed in SEEDS:
                    official.SEED=seed
                    digest=self.store_codes(dataset,ident,seed,self.engine.encoding(ref))
                    original=self.output/"results"/dataset/ident/self.args.precision/str(seed)/"Joint8.json"
                    if digest!=json.loads(original.read_text(encoding="utf8"))["code_sha256"]:
                        raise ValueError(f"Source hash mismatch: {original}")

    def score(self, prepared, image, mode):
        if mode=="mse":
            return (prepared[0]-image.float()).square().mean().item()
        return self.metrics.measure(prepared,image)["loss"]

    def run(self,dataset,entry,seed,policy,rates,stage,block=None):
        ident=entry["image_id"]
        sub="results" if block is None else "timing"
        target=self.output/sub/dataset/ident/self.args.precision/str(seed)
        dest=target/(policy+".json")
        if dest.exists():
            existing=json.loads(dest.read_text(encoding="utf8"))
            if [r["bits"] for r in existing["rows"]]!=list(rates):
                raise ValueError(f"Inconsistent endpoint list in {dest}")
            return
        target.mkdir(parents=True,exist_ok=True)
        path=self.dirs[dataset]/(ident+".png")
        if sha(path.read_bytes())!=entry["sha256"]:
            raise ValueError(f"Input hash mismatch {path}")
        with Image.open(path) as im:
            original=im.convert("RGB")
        official.SEED=seed
        idle_gpu=background_utilization() if block is not None else []
        load_before=self.calibration() if block is not None else []
        wall_start=time.time()
        start=clock()
        ref=official.rgb_tensor(original)
        codes=self.engine.encoding(ref)
        prepared=None if policy=="Prefix" else self.metrics.prepare(ref)
        setup=clock()-start
        cumulative=setup
        gsize=int(policy[5:]) if policy.startswith("Group") else 4
        groups=set(range(8//gsize))
        rng=np.random.default_rng(seed)
        trace=[]
        q=0
        rows=[]
        mode="mse" if policy.endswith("MSE") else "composite"
        for bits in rates:
            t=clock()
            is_local=policy in ("Local9","SwapMatched","Swap99")
            if policy=="Prefix":
                pos=list(range(official.PREFIX_TOKENS[bits]))
                native=True
                packet=serialize(codes.cpu().numpy(),pos,True)
            elif is_local:
                from local_search import local_search
                limit=9 if policy=="Local9" else (99 if policy=="Swap99" else 8*((BITS[bits]-8)//4))
                packet,local_trace=local_search(self,codes,prepared,seed,bits,limit)
                q=len(local_trace)
                trace.append(dict(bits=bits,local=local_trace))
                pos,_,native=deserialize(packet)
            else:
                ablate=policy.startswith("Group")
                ntok=40 if ablate else BITS[bits]
                width=3*gsize if ablate else 8
                while len(groups)*gsize<ntok:
                    unused=sorted(set(range(256//gsize))-groups)
                    pool=[unused[0],*rng.permutation(unused[1:])[:width-1].tolist()]
                    assert len(pool)==width and len(set(pool))==width
                    known=slots(groups,gsize)
                    def loss(extra):
                        y=self.engine.image(codes,sorted(known+extra))
                        return self.score(prepared,y,mode)
                    legacy=policy.endswith("Legacy")
                    current=loss([]) if legacy else None
                    q+=int(legacy)
                    additive=policy.startswith("Additive")
                    scores=[]
                    for g in pool:
                        new=slots([g],gsize)
                        if additive:
                            single=[loss([j]) for j in new]
                            score=sum(current-v for v in single) if legacy else -sum(single)
                            q+=len(new)
                        else:
                            val=loss(new)
                            score=current-val if legacy else -val
                            q+=1
                        scores.append(score)
                    winner=pool[int(np.argmax(scores))]
                    groups.add(winner)
                    trace.append(dict(pool=pool,scores=scores,selected=winner))
                pos=slots(groups,gsize)
                native=False
                if ablate:
                    import mask_packet
                    mask_packet.validate_groups(pos,gsize)
                    packet=mask_packet.serialize(codes.cpu().numpy(),pos)
                else:
                    packet=serialize(codes.cpu().numpy(),pos,False)
            duration=clock()-t
            sender=setup+duration if (is_local or policy=="Prefix") else cumulative+duration
            if not is_local and policy!="Prefix":
                cumulative+=duration
            assert len(packet)*8==bits,(policy,bits,len(packet)*8)
            rx0=clock()
            if policy.startswith("Group"):
                import mask_packet
                loc,vals=mask_packet.deserialize(packet)
                sparse=torch.zeros(256,dtype=torch.long,device=codes.device)
                sparse[loc]=torch.as_tensor(vals,dtype=torch.long,device=codes.device)
                decoded=self.engine.image(sparse,loc,False)
            else:
                decoded=self.engine.packet_image(packet)
            rx=clock()-rx0
            metrics=self.metrics.measure(prepared if prepared is not None else self.metrics.prepare(ref),decoded)
            metrics["mse"]=(ref-decoded.float()).square().mean().item()
            row=dict(bits=bits,registers=len(pos),positions=pos,queries=q,sender_s=sender,receiver_s=rx,
                     metrics=metrics,packet_sha256=sha(packet),packet_hex=packet.hex(),native=native)
            if policy.startswith("Group"):assert q==96
            if policy in ("Joint8","Additive8","JointLegacy","AdditiveLegacy","JointMSE","AdditiveMSE"):
                expected=(BITS[bits]-8)//4*((32 if policy.startswith("Additive") else 8)+int(policy.endswith("Legacy")))
                assert q==expected
            rows.append(row)
        wall_end=time.time()
        load_after=self.calibration() if block is not None else []
        digest=self.store_codes(dataset,ident,seed,codes)
        write_json(dest,dict(dataset=dataset,image_id=ident,precision=self.args.precision,seed=seed,policy=policy,
                             image_sha256=entry["sha256"],code_sha256=digest,
                             timing_verified=block is not None,timing_block=block,stage=stage,rows=rows,trace=trace,
                             wall_start_utc_s=wall_start,wall_end_utc_s=wall_end,process_id=os.getpid(),
                             calibration_prefix56_before_s=load_before,calibration_prefix56_after_s=load_after,
                             background_utilization_pct=idle_gpu))
        print(dataset,ident,self.args.precision,seed,policy,[round(r["metrics"]["loss"],5) for r in rows],flush=True)

    def jobs(self):
        stage=self.args.stage
        for index in range(8):
            for dataset in ("DIV2K","CLIC"):
                core=self.cohorts[dataset][index]
                if stage=="core":
                    for seed in SEEDS:
                        order=CORE[index%3:]+CORE[:index%3]
                        for p in order:
                            yield dataset,core,seed,p,list(BITS),None
                if stage=="precision" and index<4:
                    for seed in [17,42]:
                        for p in CORE:
                            yield dataset,core,seed,p,[1088],None
                if stage=="swap" and dataset=="CLIC":
                    for p in ["SwapMatched","Local9"]:
                        yield dataset,core,17,p,list(BITS),None
                    yield dataset,core,17,"Swap99",[1088],None
                if stage=="size" and dataset=="DIV2K":
                    for p in ["Group1","Group2","Group4","Group8"]:
                        yield dataset,self.cohorts[dataset][8+index],17,p,[1088],None
                if stage=="loss" and index<4:
                    for p in ["JointMSE","AdditiveMSE"]:
                        yield dataset,core,17,p,[1088],None
                if stage=="timing" and dataset=="CLIC":
                    methods=["Prefix","Local9","Joint8","SwapMatched","Additive8","JointLegacy","AdditiveLegacy","Swap99"]
                    order=methods[index:]+methods[:index]
                    for p in order:
                        yield dataset,core,17,p,[1088],f"clic-bf16-{index+1}"
        if stage=="swapfull":
            for e in self.cohorts["CLIC"][8:]:
                yield "CLIC",e,17,"SwapMatched",list(BITS),None
                yield "CLIC",e,17,"Swap99",[1088],None

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--div",type=Path,required=True)
    p.add_argument("--clic",type=Path,default=SUPPORT/"datasets/clic2020_professional_valid/images")
    p.add_argument("--output",type=Path,default=SUPPORT/"runs/unified_20261129")
    p.add_argument("--precision",choices=["bf16","fp32"],default="bf16")
    p.add_argument("--stage",choices=["core","precision","swap","size","loss","timing","swapfull"],default="core")
    args=p.parse_args()
    torch.set_num_threads(4)
    with torch.inference_mode():
        study=Study(args)
        for dataset,e,seed,policy,rates,block in study.jobs():
            study.run(dataset,e,seed,policy,rates,args.stage,block)

if __name__=="__main__":
    main()
