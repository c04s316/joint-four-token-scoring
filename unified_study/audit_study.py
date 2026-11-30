"""Independently check the unified FlexTok study on CPU (Python and NumPy).

Run audit_study.py ROOT [--final] [--output report.json]. Progress mode checks
every completed artifact, allowing protocol cells and source backfills to be
pending. Final mode additionally requires all prespecified cells and vectors.
"""
import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
import struct
import sys
import zipfile
import zlib

import numpy as np


HERE = Path(__file__).resolve().parent
SUPPORT = HERE.parent
RATES = (896, 1088, 1280)
TOKENS = dict(zip(RATES, (40, 52, 64)))
SEEDS = (17, 42, 2026)
CORE = ("Joint8", "Additive8", "Prefix")
LOCAL = ("Local9", "SwapMatched", "Swap99")
TIMED = ("Prefix", "Local9", "Joint8", "SwapMatched", "Additive8", "JointLegacy", "AdditiveLegacy", "Swap99")
METRICS = ("loss", "psnr_db", "lpips", "ms_ssim", "delta_e00", "clip_cosine")
OBJECTIVES = ("composite", "mse", "lpips", "structure", "color", "semantic")
HEADER = struct.Struct(">4sBBBBIII")
CRC = struct.Struct(">I")


def need(condition, message):
    if not condition:
        raise ValueError(message)


def near(a, b, tolerance=1e-10):
    return math.isfinite(a) and math.isfinite(b) and abs(a-b) <= tolerance


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def slots(groups, g=4):
    return [g*i+j for i in sorted(groups) for j in range(g)]


def expected_cells(manifest):
    plan = {}
    def assign(where, ds, image, precision, seed, policy, rates, stage):
        key = where, ds, image, precision, seed, policy
        need(key not in plan, "Duplicate protocol cell")
        plan[key] = (tuple(rates), stage)
    for ds, entries in manifest.items():
        for rank, entry in enumerate(entries, 1):
            image = entry["image_id"]
            if rank <= 8:
                for seed in SEEDS:
                    for policy in CORE:
                        assign("results",ds,image,"bf16",seed,policy,RATES,"core")
            if rank <= 4:
                for seed in (17,42):
                    for policy in CORE:
                        assign("results",ds,image,"fp32",seed,policy,(1088,),"precision")
                for policy in ("JointMSE","AdditiveMSE"):
                    assign("results",ds,image,"bf16",17,policy,(1088,),"loss")
            if ds == "DIV2K" and 9 <= rank <= 16:
                for g in (1,2,4,8):
                    assign("results",ds,image,"bf16",17,"Group"+str(g),(1088,),"size")
            if ds == "CLIC":
                stage = "swap" if rank <= 8 else "swapfull"
                assign("results",ds,image,"bf16",17,"SwapMatched",RATES,stage)
                assign("results",ds,image,"bf16",17,"Swap99",(1088,),stage)
                if rank <= 8:
                    assign("results",ds,image,"bf16",17,"Local9",RATES,"swap")
                    for policy in TIMED:
                        assign("timing",ds,image,"bf16",17,policy,(1088,),"timing")
    return plan


def check_manifest(manifest, overlap):
    need(set(manifest) == {"DIV2K","CLIC"}, "Unexpected manifest datasets")
    need(overlap["image_counts"] == {"DIV2K":100,"CLIC":41}, "Wrong overlap scope")
    need(set(overlap["duplicates"]) == {"bytes","rgb","crop_rgb"}, "Missing overlap tests")
    need(not any(overlap["duplicates"].values()), "Duplicate cohort inputs")
    rows = {(r["dataset"],r["image_id"]):r for r in overlap["records"]}
    need(len(rows) == len(overlap["records"]) == 141, "Duplicate or missing input records")
    for field in ("bytes","rgb","crop_rgb"):
        need(len({r[field] for r in rows.values()}) == 141, "Duplicate "+field)
    image_map = {}
    for ds, entries in manifest.items():
        ids = [e["image_id"] for e in entries]
        need(len(ids) == {"DIV2K":100,"CLIC":41}[ds], "Wrong cohort size")
        if ds == "DIV2K":
            need(set(ids) == {f"{i:04d}" for i in range(801,901)}, "Wrong official DIV2K IDs")
        need(ids == sorted(ids,key=lambda s:digest(("unified-flextok-v1|"+ds+"|"+s).encode())), "Hash rank mismatch")
        for ix,e in enumerate(entries,1):
            key = ds, e["image_id"]
            need(e["rank"] == ix and rows[key]["bytes"] == e["sha256"], "Manifest SHA/rank mismatch")
            label = "core" if ix<=8 else ("size" if ds=="DIV2K" and ix<=16 else "remaining")
            need(e["cohort"] == label, "Unexpected image cohort")
            image_map[key] = e
    return image_map


def decode_packet(blob):
    need(len(blob) >= 24 and zlib.crc32(blob[:-4]) == CRC.unpack(blob[-4:])[0], "Packet CRC mismatch")
    magic,ver,mode,nbytes,flags,n,w,h = HEADER.unpack_from(blob)
    need((magic,ver,flags,w,h)==(b"FT26",1,0,256,256) and 0 < n <= 256, "Malformed packet header")
    need(len(blob) == 24+nbytes+2*n, "Malformed packet length")
    descriptor = int.from_bytes(blob[20:20+nbytes],"big")
    if mode == 0:
        need(nbytes == 0, "Prefix descriptor must be empty")
        pos = list(range(n))
    elif mode == 1:
        size = n//4
        need(n%4==0 and nbytes==(6*size+7)//8 and nbytes<=8, "Bad index-list length")
        pad = nbytes*8-6*size
        need(descriptor % (1<<pad)==0, "Nonzero index-list padding")
        g = [(descriptor >> (nbytes*8-6*(i+1))) & 63 for i in range(size)]
        need(g == sorted(set(g)), "Noncanonical group list")
        pos = slots(g)
    elif mode == 2:
        need(n%4==0 and nbytes==8 and (6*(n//4)+7)//8>8, "Bad quartet bitmap")
        pos = slots(i for i in range(64) if descriptor>>i&1)
    elif mode == 3:
        need(n==40 and nbytes==32, "Bad group-ablation bitmap")
        pos = [i for i in range(256) if descriptor>>i&1]
    else:
        raise ValueError("Unknown packet mode")
    need(len(pos)==n and pos[:8]==list(range(8)), "Packet position count or common anchor mismatch")
    return mode, pos, struct.unpack_from(f">{n}H",blob,20+nbytes)


def pack_local(codes, groups, native):
    pos = slots(groups)
    if native:
        need(pos == list(range(len(pos))), "Malformed native proposal")
        mode, d = 0, b""
    elif (len(groups)*6+7)//8 <= 8:
        nbytes = (len(groups)*6+7)//8
        index = sum(g << (8*nbytes-6*(i+1)) for i,g in enumerate(groups))
        mode, d = 1, index.to_bytes(nbytes,"big")
    else:
        mode, d = 2, sum(1<<g for g in groups).to_bytes(8,"big")
    block = HEADER.pack(b"FT26",1,mode,len(d),0,len(pos),256,256)+d+struct.pack(f">{len(pos)}H",*(codes[i] for i in pos))
    return block+CRC.pack(zlib.crc32(block))


def initial_local(n):
    base = set(range(n))
    choices = [(True,tuple(range(n+1))),(False,tuple(range(n)))]
    for drop in (n-2,n-1):
        for add in range(n,n+3):
            choices.append((False,tuple(sorted(base-{drop}|{add}))))
    choices.append((False,tuple(sorted(base-{n-2,n-1}|{n+1,n+2}))))
    return choices


def next_round(center, seen, rng):
    selected = set(center)
    drops = sorted(selected-{0,1})
    adds = sorted(set(range(64))-selected)
    def exchange(remove, include):
        return tuple(sorted(selected-set(remove)|set(include)))
    one = sorted((abs(d-a),d,a,exchange([d],[a])) for d in drops for a in adds
                 if (False,exchange([d],[a])) not in seen)
    need(len(one)>=8, "Insufficient local neighborhood")
    chosen = [e[3] for e in one[:3]]
    chosen += [one[int(i)+3][3] for i in rng.choice(len(one)-3,4,replace=False)]
    for _ in range(128):
        two = exchange(rng.choice(drops,2,replace=False),rng.choice(adds,2,replace=False))
        if (False,two) not in seen:
            break
    else:
        two = next(exchange(d,a) for d in combinations(drops,2) for a in combinations(adds,2) if (False,exchange(d,a)) not in seen)
    return [(False,g) for g in chosen+[two]]


def validate_local(trace, bits, seed, budget, winner_pos, native, codes):
    ng = TOKENS[bits]//4
    need(len(trace)==budget, "Wrong local-search query count")
    seen = set()
    sparse_best = best = None
    prescribed = initial_local(ng)
    rng = np.random.default_rng(seed)
    for i,t in enumerate(trace):
        kind, groups = t["native"],tuple(t["groups"])
        if i==9 or (i>9 and (i-9)%8==0):
            prescribed = next_round(trace[sparse_best]["groups"],seen,rng)
        ix = i if i<9 else (i-9)%8
        need((kind,groups) == prescribed[ix], f"Local proposal {i} or its incumbent is wrong")
        need(t["round"] == (0 if i<9 else 1+(i-9)//8), "Local round index mismatch")
        need((kind,groups) not in seen and math.isfinite(t["loss"]), "Repeated candidate or invalid loss")
        need(list(groups)==sorted(set(groups)) and groups[:2]==(0,1) and groups[-1]<64, "Bad groups")
        seen.add((kind,groups))
        if codes is not None:
            b = pack_local(codes,groups,kind)
            mode,pos,values = decode_packet(b)
            need((mode==0)==kind and pos==slots(groups) and len(b)*8==bits and values==tuple(codes[j] for j in pos), "Local packet roundtrip mismatch")
        if best is None or t["loss"]<trace[best]["loss"]:
            best = i
        if not kind and (sparse_best is None or t["loss"]<trace[sparse_best]["loss"]):
            sparse_best = i
    need(slots(trace[best]["groups"])==winner_pos and trace[best]["native"]==native, "Wrong best full packet")
    return trace[best]["loss"]


def validate_growth(trace, seed, g, width):
    groups = set(range(8//g))
    rng = np.random.default_rng(seed)
    positions = {}
    for t in trace:
        available = sorted(set(range(256//g))-groups)
        expected = [available[0],*rng.permutation(available[1:])[:width-1].tolist()]
        need(t["pool"]==expected and len(expected)==len(set(expected))==width, "Wrong candidate pool")
        scores = t["scores"]
        need(len(scores)==width and all(map(math.isfinite,scores)), "Wrong candidate scores")
        winner = expected[max(range(width),key=scores.__getitem__)]
        need(winner==t["selected"], "Wrong greedy choice or first-tie rule")
        groups.add(winner)
        positions[g*len(groups)] = slots(groups,g)
    return positions


def check_metrics(m):
    need(all(math.isfinite(m[k]) for k in (*METRICS,"mse")), "Nonfinite metric")
    need(0<m["mse"]<=1 and 0<=m["delta_e00"] and -1.00001<=m["clip_cosine"]<=1.00001, "Invalid metric range")
    need(near(m["psnr_db"],-10*math.log10(m["mse"]),1e-5), "PSNR and MSE disagree")
    reconstructed = .35*m["lpips"]+.20*(1-m["ms_ssim"])+.008*m["delta_e00"]+.25*(1-m["clip_cosine"])
    need(near(m["loss"],reconstructed), "Composite score and components disagree")


def mechanism_file(run, ds, image, trace_source):
    need((run["dataset"],run["image_id"],run["precision"],run["seed"])==(ds,image,"bf16",17), "Bad mechanism identity")
    need(run["anchor"]==list(range(8)), "Unexpected mechanism anchor")
    pool = [2,*np.random.default_rng(17).permutation(np.arange(3,64))[:7].tolist()]
    cand = run["candidates"]
    need([v["group"] for v in cand]==pool, "Unexpected mechanism pool")
    base = run["base"]
    def composite(z):
        return .35*z["lpips"]+.2*z["structure"]+.2*z["color"]+.25*z["semantic"]
    need(set(base)==set(OBJECTIVES) and near(base["composite"],composite(base)), "Bad anchor scores")
    worst = 0
    for c in cand:
        for field in ("joint_gain","additive_gain"):
            gains=c[field]
            need(set(gains)==set(OBJECTIVES) and near(composite(gains),gains["composite"]), "Composite gain is not its weighted component sum")
        observed=c["joint_gain"]["mse"]-c["additive_gain"]["mse"]
        error=c["quadratic_cross"]+c["decoder_departure"]-observed
        need(near(observed,c["measured_mse_residual"]) and near(error,c["identity_error"]) and abs(error)<=5e-7, "MSE decomposition failed")
        worst=max(worst,abs(error))
    for objective in OBJECTIVES:
        j=[c["joint_gain"][objective] for c in cand]
        a=[c["additive_gain"][objective] for c in cand]
        ij=max(range(8),key=j.__getitem__)
        ia=max(range(8),key=a.__getitem__)
        s=run["diagnostics"][objective]
        rev=sum((j[i]-j[k])*(a[i]-a[k])<0 for i,k in combinations(range(8),2))
        need((s["joint_winner"],s["additive_winner"],s["mismatch"])==(pool[ij],pool[ia],ij!=ia), "Mechanism winner mismatch")
        need(near(s["regret"],j[ij]-j[ia]) and s["reversed_pairs"]==rev and s["pair_count"]==28, "Invalid mismatch/regret count")
        if objective in ("mse","composite"):
            for p,v,offset in (("Joint",j,1),("Additive",a,4)):
                policy = p+("MSE" if objective=="mse" else "8")
                trajectory = trace_source.get(("results",ds,image,"bf16",17,policy))
                if trajectory:
                    step=trajectory["trace"][0]
                    need(step["pool"]==pool and all(near(x-offset*base[objective],y,1e-8) for x,y in zip(v,step["scores"])), "Mechanism and end-to-end scorer disagree on common state")
    return worst


class Audit:
    def __init__(self,args):
        self.args=args
        self.root=args.root
        manifest=read(self.root/"manifest.json")
        self.images=check_manifest(manifest,read(self.root/"cohort_overlap.json"))
        self.plan=expected_cells(manifest)
        self.runs={}
        self.code_hash={}
        self.registers=defaultdict(dict)
        self.packet_metrics={}
        self.unbacked=set()
        self.count=Counter()
        self.observed_stages=Counter()
        self.endpoint_stages=Counter()
        self.metric_error=defaultdict(float)
        self.mechanism_worst=0.0
        self.archive=read(args.legacy_clic/"frozen_run.json")
        self.trace_margin=defaultdict(list)
        self.source_paths={}
        self.result_hashes={}

    @lru_cache(maxsize=None)
    def vector(self, ds, ident, precision, seed):
        key=(ds,ident,precision,seed)
        path=self.root/"source_codes"/ds/ident/precision/(str(seed)+".u16be")
        archived=self.args.legacy_clic/ident/"source_codes.u16be"
        old=archived.read_bytes() if ds=="CLIC" and precision=="bf16" and seed==17 else None
        if path.is_file():
            raw=path.read_bytes()
            if old is not None:
                need(raw==old,"Historical and new CLIC source vectors differ")
            self.source_paths[key]="new vector" if old is None else "new and historical vectors"
        else:
            self.unbacked.add(key)
            need(not self.args.final,"Missing exact source-vector file "+str(path))
            raw=old
            self.source_paths[key]="historical vector" if old is not None else "pending vector"
        if raw is None:
            return None,None
        need(len(raw)==512,"Bad source vector length")
        return digest(raw),struct.unpack(">256H",raw)

    @lru_cache(maxsize=None)
    def original_endpoints(self,ident,policy):
        data=read(self.args.legacy_clic/ident/policy/"results.json")
        return {int(r["target_bits"]):r for r in data}

    @lru_cache(maxsize=None)
    def original_local(self,ident,bits):
        folder=self.args.legacy_swaps/ident
        return (read(folder/f"{bits}.candidates.json"), (folder/f"{bits}.candidate_packets.bin").read_bytes())

    def check_archive(self, ds,ident,precision,seed,policy,r,run,local_trace,codes):
        if ds!="CLIC" or precision!="bf16" or seed!=17:
            return
        bits=r["bits"]
        pb=bytes.fromhex(r["packet_hex"])
        if policy in (*CORE,"JointLegacy","AdditiveLegacy"):
            original={"JointLegacy":"Joint8","AdditiveLegacy":"Additive8"}.get(policy,policy)
            prior=self.original_endpoints(ident,original)[bits]
            old=(self.args.legacy_clic/ident/original/f"{bits}.bin").read_bytes()
            need(pb==old and r["packet_sha256"]==prior["packet_sha256"], "Archived main policy selected different bytes")
            need(prior["codes_sha256"]==run["code_sha256"] and prior["source_sha256"]==run["image_sha256"], "Archived source hash differs")
            for m in METRICS:
                err=abs(prior[m]-r["metrics"][m])
                self.metric_error["archive_"+m]=max(self.metric_error["archive_"+m],err)
                need(err<=1e-6, "Archived endpoint differs for "+m)
            self.count["archive_core_or_timing_endpoints"]+=1
        if policy in LOCAL:
            entries,archive_bytes=self.original_local(ident,bits)
            need(len(entries)==9 and len(archive_bytes)==9*bits//8,"Malformed archived profile")
            width=bits//8
            for i,(new,old) in enumerate(zip(local_trace[:9],entries)):
                prior_b=archive_bytes[i*width:(i+1)*width]
                oldmode,oldpos,oldvalues=decode_packet(prior_b)
                need(old["groups"]==new["groups"] and (oldmode==0)==new["native"] and oldpos==slots(new["groups"]), "Initial swap does not match archived proposal")
                need(old["packet_sha256"]==digest(prior_b), "Invalid archived local candidate hash")
                need(codes is not None and prior_b==pack_local(codes,tuple(new["groups"]),new["native"]), "Initial nine packets differ from archive")
                err=abs(old["loss"]-new["loss"])
                self.metric_error["archive_local_loss"]=max(self.metric_error["archive_local_loss"],err)
                need(err<=1e-6, "Initial local candidate and archive losses differ")
                self.count["archive_local_candidate_matches"]+=1

    def one(self, path, where):
        run=read(path)
        ds,ident,precision,seed,policy=(run[k] for k in ("dataset","image_id","precision","seed","policy"))
        key=(where,ds,ident,precision,seed,policy)
        source=(ds,ident,precision,seed)
        need(path.relative_to(self.root/where).parts==(ds,ident,precision,str(seed),policy+".json"), "Path and record disagree")
        need(key in self.plan and key not in self.runs, "Unexpected cohort, duplicate, or experimental cell")
        rates,stage=self.plan[key]
        need(run["stage"]==stage and tuple(r["bits"] for r in run["rows"])==rates,"Wrong stage or endpoint rates")
        image=self.images[ds,ident]
        need(run["image_sha256"]==image["sha256"],"Source image hash differs from cohort")
        code_hash=run["code_sha256"]
        need(len(code_hash)==64 and bytes.fromhex(code_hash).hex()==code_hash and self.code_hash.setdefault(source,code_hash)==code_hash,"Source SHA differs among policies")
        full_hash,codes=self.vector(*source)
        need(full_hash is None or full_hash==code_hash, "Full source code digest mismatch")
        timed=where=="timing"
        need(run["timing_verified"] is timed and run["timing_block"]==(f"clic-bf16-{image['rank']}" if timed else None),"Timing record contamination")
        if timed:
            need(run["process_id"]>0 and run["wall_end_utc_s"]>run["wall_start_utc_s"]>0,"Bad timing provenance")
        trace=run["trace"]
        g=int(policy[5:]) if policy.startswith("Group") else 4
        width=3*g if policy.startswith("Group") else 8
        additive=policy.startswith("Additive")
        legacy=policy.endswith("Legacy")
        growing=policy!="Prefix" and policy not in LOCAL
        if growing:
            ntok=40 if policy.startswith("Group") else TOKENS[rates[-1]]
            need(len(trace)==(ntok-8)//g,"Wrong growth trajectory length")
            paths=validate_growth(trace,seed,g,width)
        elif policy=="Prefix":
            need(trace==[], "Official prefix has unintended search")
        else:
            need(tuple(t["bits"] for t in trace)==rates,"Wrong local traces")
        for i,r in enumerate(run["rows"]):
            bits=r["bits"]
            raw=bytes.fromhex(r["packet_hex"])
            need(len(raw)*8==bits and digest(raw)==r["packet_sha256"], "Packet digest or actual bitrate mismatch")
            mode,pos,values=decode_packet(raw)
            need(len(pos)==r["registers"] and pos==r["positions"] and (mode==0) is r["native"],"Decoded endpoint positions differ")
            need((mode==3)==policy.startswith("Group"),"Common bitmap outside group-size ablation")
            for j,val in zip(pos,values):
                need(self.registers[source].setdefault(j,val)==val,"Shared source slot value changes between packets")
                if codes is not None:
                    need(codes[j]==val,"Packet value differs from full source vector")
            check_metrics(r["metrics"])
            replay_key=(*source,r["packet_sha256"])
            prev=self.packet_metrics.setdefault(replay_key,r["metrics"])
            need(all(near(prev[k],r["metrics"][k],1e-7) for k in (*METRICS,"mse")),"Identical packet/source/flow seed has inconsistent metrics")
            need(all(math.isfinite(r[k]) and r[k]>=0 for k in ("sender_s","receiver_s")), "Invalid clock value")
            local_trace=None
            if growing:
                ntokens=40 if policy.startswith("Group") else TOKENS[bits]
                need(mode!=0 and pos==paths[ntokens],"Growth trace and transmitted packet differ")
                expected_q=(ntokens-8)//g*(width*(g if additive else 1)+int(legacy))
            elif policy=="Prefix":
                expected_q=0
                need(mode==0 and len(pos)==TOKENS[bits]+4,"Incorrect native prefix length")
            else:
                expected_q=9 if policy=="Local9" else (99 if policy=="Swap99" else 8*((TOKENS[bits]-8)//4))
                local_trace=trace[i]["local"]
                winning=validate_local(local_trace,bits,seed,expected_q,pos,r["native"],codes)
                need(near(winning,r["metrics"]["loss"],1e-8), "Selected local candidate differs from packet-only replay")
                self.count["local_candidates"]+=expected_q
            need(r["queries"]==expected_q,"Wrong candidate reconstruction count")
            self.check_archive(ds,ident,precision,seed,policy,r,run,local_trace,codes)
            self.endpoint_stages[stage]+=1
            self.count["endpoints_with_source_vector"]+=int(codes is not None)
        self.observed_stages[stage]+=1
        self.runs[key]=run
        self.result_hashes[path.relative_to(self.root).as_posix()]=file_digest(path)

    def cross_checks(self):
        for key,run in self.runs.items():
            where,ds,ident,precision,seed,policy=key
            if policy in ("Joint8","Additive8","JointLegacy","AdditiveLegacy") and ds=="CLIC" and precision=="bf16" and seed==17:
                orig={"JointLegacy":"Joint8","AdditiveLegacy":"Additive8"}.get(policy,policy)
                old=read(self.args.legacy_clic/ident/orig/"trace.json")
                for a,b in zip(run["trace"],old):
                    need(a["pool"]==b["pool"] and a["selected"]==b["selected"],"Archived greedy decision differs")
                    # Both conventions can be compared after subtracting one common candidate score.
                    delta=max(abs((v-a["scores"][0])-(w-b["scores"][0])) for v,w in zip(a["scores"],b["scores"]))
                    self.metric_error["archive_relative_scores"]=max(self.metric_error["archive_relative_scores"],delta)
                    need(delta<=1e-6,"Archived centered candidate scores differ")
                self.count["archive_greedy_state_matches"]+=len(run["trace"])
            if where=="timing":
                refp={"JointLegacy":"Joint8","AdditiveLegacy":"Additive8"}.get(policy,policy)
                other=self.runs.get(("results",ds,ident,precision,seed,refp))
                if other:
                    self.compare_replay(run,other,refp==policy)
                if refp!=policy:
                    othert=self.runs.get(("timing",ds,ident,precision,seed,refp))
                    if othert:
                        self.compare_replay(run,othert,False)
                        self.count["timing_legacy_optimized_pair"]+=1
            if policy in ("SwapMatched","Swap99"):
                for t in run["trace"]:
                    bits=t["bits"]
                    for other_name in (("Local9",) if policy=="SwapMatched" else ("SwapMatched","Local9")):
                        other=self.runs.get((where,ds,ident,precision,seed,other_name))
                        if other:
                            common=next((r for r in other["trace"] if r["bits"]==bits),None)
                            if common:
                                a,b=t["local"],common["local"]
                                n=min(len(a),len(b))
                                need(a[:n]==b[:n],"Prefix-local budgets changed the common search history")
                                self.count["verified_common_local_search_prefixes"]+=1
        for ds in ("DIV2K","CLIC"):
            for path in sorted((self.root/"mechanism"/ds).glob("*.json")):
                ident=path.stem
                need((ds,ident) in self.images and self.images[ds,ident]["rank"]<=8,"Unexpected mechanism image")
                error=mechanism_file(read(path),ds,ident,self.runs)
                self.mechanism_worst=max(self.mechanism_worst,error)
                self.count["mechanism_images"]+=1
                self.result_hashes[path.relative_to(self.root).as_posix()]=file_digest(path)

    def vector_inventory(self):
        possible={(ds,ident,precision,seed) for _,ds,ident,precision,seed,_ in self.plan}
        folder=self.root/"source_codes"
        files=set()
        for p in folder.rglob("*.u16be"):
            labels=p.relative_to(folder).parts
            need(len(labels)==4,"Malformed source-vector path")
            source=(*labels[:3],int(p.stem))
            need(source in possible and source not in files and p.stem==str(source[3]),"Source vector outside protocol cohort")
            files.add(source)
            data=p.read_bytes()
            need(len(data)==512,"Invalid source-vector byte count")
            sha=digest(data)
            if source in self.code_hash:
                need(sha==self.code_hash[source],"Source inventory changed relative to endpoint SHA")
            self.result_hashes[p.relative_to(self.root).as_posix()]=sha
        if self.args.final:
            need(files==possible,"Source inventory does not cover all planned image/seed/precision tuples")

    def compare_replay(self, a, b, same_policy):
        bybits={r["bits"]:r for r in b["rows"]}
        for ra in a["rows"]:
            rb=bybits[ra["bits"]]
            need(ra["packet_hex"]==rb["packet_hex"] and ra["metrics"]==rb["metrics"],"Parallel measurement or optimization changed replayed RGB metrics/packet")
            if same_policy:
                need(ra["queries"]==rb["queries"],"Repeated policy changed query budget")
            self.count["offline_vs_independently_timed_matches"]+=1

    def legacy(self):
        """Audit the entire archived CLIC cohort used by the full-sample comparisons."""
        with (self.args.legacy_clic/"endpoints.csv").open(encoding="utf-8-sig",newline="") as f:
            records=list(csv.DictReader(f))
        csv_by_key={(r["image_id"],r["policy"],int(r["target_bits"])):r for r in records}
        need(len(records)==len(csv_by_key)==41*3*3,"Historical CLIC CSV coverage mismatch")
        for (ds,ident),entry in self.images.items():
            if ds!="CLIC":
                continue
            raw=(self.args.legacy_clic/ident/"source_codes.u16be").read_bytes()
            need(len(raw)==512,"Invalid archived source vector")
            values=struct.unpack(">256H",raw)
            for policy in CORE:
                folder=self.args.legacy_clic/ident/policy
                if policy!="Prefix":
                    history=read(folder/"trace.json")
                    need(len(history)==14,"Unexpected archived trajectory length")
                    expected=validate_growth(history,17,4,8)
                    for t in history:
                        top=sorted(t["scores"])[-2:]
                        self.trace_margin[policy].append(top[-1]-top[-2])
                for bits in RATES:
                    row=self.original_endpoints(ident,policy)[bits]
                    table=csv_by_key[ident,policy,bits]
                    blob=(folder/f"{bits}.bin").read_bytes()
                    mode,pos,codes=decode_packet(blob)
                    need((mode==0)==(policy=="Prefix") and len(blob)*8==bits and row["packet_sha256"]==table["packet_sha256"]==digest(blob),"Archived packet verification failed")
                    need(tuple(values[i] for i in pos)==codes and row["codes_sha256"]==table["codes_sha256"]==digest(raw) and row["source_sha256"]==table["source_sha256"]==entry["sha256"],"Archived source/input verification failed")
                    if policy=="Prefix":
                        need(len(pos)==TOKENS[bits]+4 and row["scoring_calls"]==0,"Invalid archived native point")
                    else:
                        steps=(TOKENS[bits]-8)//4
                        need(expected[TOKENS[bits]]==pos and row["scoring_calls"]==steps*(9 if policy=="Joint8" else 33),"Invalid archived maximum or budget")
                        if policy=="Joint8":
                            t=history[steps-1]
                            need(near(t["current_loss"]-max(t["scores"]),row["loss"],1e-7),"Archived winning joint loss differs from endpoint")
                    need(all(near(row[k],float(table[k]),1e-7) for k in METRICS),"Archived CSV and raw metrics differ")
                    self.count["archived_protocol_endpoints"]+=1
            for bits in RATES:
                records,blobs=self.original_local(ident,bits)
                expected=initial_local(TOKENS[bits]//4)
                need(len(records)==9 and len(blobs)==9*bits//8,"Invalid archived 9-packet batch")
                for i,((native,groups),r) in enumerate(zip(expected,records)):
                    b=blobs[i*(bits//8):(i+1)*(bits//8)]
                    need(r["index"]==i and r["mode"]==("prefix" if native else "subset") and tuple(r["groups"])==groups
                         and r["packet_sha256"]==digest(b) and b==pack_local(values,groups,native),"Invalid archived one-of-nine candidate")
                winner=min(range(9),key=lambda i:records[i]["loss"])
                winb=blobs[winner*(bits//8):(winner+1)*(bits//8)]
                folder=self.args.legacy_swaps/ident
                old=read(folder/f"{bits}.endpoint.json")
                need(winb==(folder/f"{bits}.bin").read_bytes() and old["packet_sha256"]==digest(winb) and near(old["loss"],records[winner]["loss"],1e-7),"Archived selected swap candidate is inconsistent")
                self.count["archived_initial_nine_packets"]+=9

    def timing(self):
        events=[r for k,r in self.runs.items() if k[0]=="timing"]
        intervals=sorted((r["wall_start_utc_s"],r["wall_end_utc_s"],r["process_id"]) for r in events)
        for (_,previous_end,_),(next_start,_,_) in zip(intervals,intervals[1:]):
            need(next_start >= previous_end,"Timing blocks overlap in wall-clock time")
        for (ds,ident),entry in self.images.items():
            if ds!="CLIC" or entry["rank"]>8:
                continue
            block=sorted((r for r in events if r["image_id"]==ident),key=lambda r:r["wall_start_utc_s"])
            shift=entry["rank"]-1
            order=TIMED[shift:]+TIMED[:shift]
            observed=[r["policy"] for r in block]
            need(observed == [p for p in order if p in observed],"Counterbalanced timing order mismatch")
        path=self.root/"timing_telemetry.csv"
        if not path.exists():
            need(not self.args.final,"Missing GPU timing telemetry")
            return {"covered_policy_intervals":0}
        with path.open(encoding="utf8",newline="") as f:
            samples=list(csv.DictReader(f))
        if self.args.final:
            need(samples and any(s["gpu_query_exit"]=="0" and s["process_query_exit"]=="0" for s in samples),"Missing successful timing telemetry queries")
        covered=active=foreign=0
        usage=[]
        for lo,hi,pid in intervals:
            rows=[s for s in samples if lo<=float(s["unix_s"])<=hi and s["gpu_query_exit"]=="0" and s["process_query_exit"]=="0"]
            covered+=bool(rows)
            for s in rows:
                active+=1
                participants={int(p) for p in s["compute_python_pids"].split("|") if p}
                foreign+=bool(participants-{pid,int(s["launcher_pid"])})
                try:
                    v=float(s["gpu_pct"])
                    if math.isfinite(v):
                        usage.append(v)
                except ValueError:
                    pass
        return dict(timing_intervals=len(intervals),covered_policy_intervals=covered,active_samples=active,
                    samples_listing_another_python_compute_context=foreign,
                    total_device_util_pct_median=float(np.median(usage)) if usage else None,
                    interpretation="Rotated, nonoverlapping measurement windows. GPU utilization is device-wide; listed CUDA contexts do not establish per-process activity.")

    def provenance(self):
        historical=self.archive["scripts"]
        frozen={p:file_digest(SUPPORT/p) for p in historical}
        need(historical==frozen,"Frozen evaluator, scorer, packet, loader or CUDA Graph source changed since the archived CLIC run")
        core_scripts=("study.py","mechanism.py","mask_packet.py","local_search.py")
        locations={p:file_digest(HERE/p) for p in core_scripts}
        actual={}
        if self.args.weights:
            clip=SUPPORT/"runtime"/"clip-vit-base-patch32"
            token=SUPPORT/"runtime"/"d12"
            for parent,folder,names in (("clip",clip,("pytorch_model.bin","config.json")),("flextok",token,("model.safetensors","config.json"))):
                for name in names:
                    actual[f"{parent}/{name}"]=file_digest(folder/name)
            import importlib.util
            spec=importlib.util.find_spec("lpips")
            need(spec is not None,"Use the study interpreter to find the actual LPIPS v0.1 calibration weights")
            actual["lpips/alex_v0.1.pth"]=file_digest(Path(spec.origin).parent/"weights/v0.1/alex.pth")
            torch_dir=Path(os.environ.get("TORCH_HOME",Path(os.environ.get("XDG_CACHE_HOME",Path.home()/".cache"))/"torch"))
            actual["lpips/alexnet-owt-7be5be79.pth"]=file_digest(torch_dir/"hub/checkpoints/alexnet-owt-7be5be79.pth")
        return dict(historical_and_current_evaluator_sha256=frozen,study_sources_at_audit_sha256=locations,
                    weight_files_at_audit_sha256=actual,datasets_using_common_scorer=["DIV2K","CLIC"],
                    documented_scorer="FrozenMetrics measured on unquantized float RGB, tensor antialiased bicubic CLIP resize; CPU color and double-precision coefficient aggregation retain their original dtypes.",
                    manifest_sha256=file_digest(self.root/"manifest.json"),input_overlap_record_sha256=file_digest(self.root/"cohort_overlap.json"))

    def run(self):
        self.legacy()
        for where in ("results","timing"):
            for path in sorted((self.root/where).rglob("*.json")):
                try:
                    self.one(path,where)
                except Exception as exc:
                    raise ValueError(f"{path.relative_to(self.root)}: {exc}") from exc
        self.cross_checks()
        self.vector_inventory()
        mechanism_dir=self.root/"mechanism"
        need(all(p.relative_to(mechanism_dir).parts[0] in ("DIV2K","CLIC") and len(p.relative_to(mechanism_dir).parts)==2
                 for p in mechanism_dir.rglob("*.json")),"Unexpected mechanism file")
        if self.args.final:
            missing=set(self.plan)-set(self.runs)
            need(not missing,f"Missing {len(missing)} prespecified runs, e.g. {sorted(missing)[:2]}")
            need(self.count["mechanism_images"]==16,"Missing mechanism images")
        plan_counts=Counter(s for _,s in self.plan.values())
        plan_endpoints=Counter()
        for rates,s in self.plan.values():
            plan_endpoints[s]+=len(rates)
        return dict(final=bool(self.args.final),passed=True,planned_run_files=plan_counts,
                    completed_run_files=self.observed_stages,planned_endpoints=plan_endpoints,
                    completed_endpoints=self.endpoint_stages,code_vector_coverage=dict(Counter(self.source_paths.values())),
                    pending_new_vector_files=len(self.unbacked),independent_tests=self.count,
                    mechanism_max_abs_mse_identity_error=self.mechanism_worst if self.count["mechanism_images"] else None,
                    historical_winner_margin={p:dict(steps=len(a),min=min(a),exact_top_ties=sum(v==0 for v in a)) for p,a in self.trace_margin.items()},
                    maximum_abs_differences=self.metric_error,provenance=self.provenance(),timing=self.timing(),
                    result_inventory_sha256=digest("".join(f"{k}\0{v}\n" for k,v in sorted(self.result_hashes.items())).encode()),
                    result_inventory_files=len(self.result_hashes),
                    scope="Quality and standalone timing cells are keyed separately. Archived CLIC endpoint bytes are checked against original files and source codes. New local candidate bytes are reconstructed from their logged positions and authenticated source vectors. First-nine bytes are compared to independently archived packets. Endpoint RGB tensors and intermediate scoring tensors are not stored by this study.")


def package_checks(path, image_hashes):
    """Keep original images, large dependency checkpoints and machine state outside a review ZIP."""
    with zipfile.ZipFile(path) as archive:
        names=archive.namelist()
        need(archive.testzip() is None and len(names)==len(set(names)), "Damaged or duplicate ZIP members")
        required={"run/manifest.json","archived_clic/frozen_run.json","archived_clic/endpoints.csv",
                  "archived_swaps/frozen_run.json","support/unified_study/audit_study.py","SHA256SUMS.txt"}
        need(required.issubset(names), "Missing offline verification inputs: "+str(sorted(required-set(names))))
        for name in names:
            relative=Path(name)
            lower={part.lower() for part in relative.parts}
            need(not relative.is_absolute() and ".." not in relative.parts and not lower.intersection({"datasets","venv",".git","__pycache__","div2k_valid_hr","div2k_train_hr"}),
                 "Raw dataset, environment, or nonrelative member "+name)
            need(relative.suffix.lower() not in (".safetensors",".onnx",".pth",".ckpt",".pkl",".pyc",".part"),"Weights/cache member "+name)
            need(relative.name.lower() not in ("pytorch_model.bin",".env"),"Unexpected environment or checkpoint "+name)
            if relative.suffix.lower() in (".png",".jpg",".jpeg",".webp",".tif",".tiff"):
                need(digest(archive.read(name)) not in image_hashes,"Original benchmark image in supplement "+name)
        return dict(checked_members=len(names),sha256=file_digest(path))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--weights",action="store_true",help="Hash installed model/metric weights; run under the original study interpreter")
    ap.add_argument("--legacy-clic",type=Path,default=SUPPORT/"runs"/"clic")
    ap.add_argument("--legacy-swaps",type=Path,default=SUPPORT/"runs"/"prefix_local9")
    ap.add_argument("--package",type=Path,help="Additionally check exclusions of a completed supplement ZIP")
    ap.add_argument("--output",type=Path,help="Write the complete machine-readable audit report")
    args=ap.parse_args()
    try:
        checker=Audit(args)
        report=checker.run()
        if args.package:
            report["supplement"]=package_checks(args.package,{entry["sha256"] for entry in checker.images.values()})
    except (KeyError,IndexError,TypeError,ValueError,OSError,struct.error) as exc:
        print(f"Audit failed: {exc}",file=sys.stderr)
        return 1
    if args.output:
        args.output.parent.mkdir(exist_ok=True,parents=True)
        args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(report,indent=2,allow_nan=False))
    return 0


if __name__=="__main__":
    sys.exit(main())
