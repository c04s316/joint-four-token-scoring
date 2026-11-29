"""Offline unit tests of the numerical integrity checker; all fixtures stay in memory."""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import zlib

import numpy as np

import audit_study as audit
import mask_packet

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from packet_format import serialize


class ArrayForPacket:
    def __init__(self,array):
        self.array=array

    def cpu(self):
        return self

    def numpy(self):
        return self.array


class AuditTests(unittest.TestCase):
    def test_independent_decoders_and_crc(self):
        codes=np.arange(256,dtype=np.uint16)
        groups=[0,1,2,4,8,10,16,22,37,63]
        for pos,native in [(list(range(44)),True),(audit.slots(groups),False),
                           (audit.slots(groups+[3,5,6]),False)]:
            packed=serialize(codes,pos,native)
            mode,restored,values=audit.decode_packet(packed)
            self.assertEqual((mode==0,restored,list(values)),(native,pos,pos))
            with self.assertRaisesRegex(ValueError,"CRC"):
                audit.decode_packet(packed[:-1]+bytes([packed[-1]^64]))
        pos=audit.slots(groups)
        mode,decoded,values=audit.decode_packet(mask_packet.serialize(codes,pos))
        self.assertEqual((mode,decoded,list(values)),(3,pos,pos))

    def test_local_replay_all_budgets_and_sticky_incumbents(self):
        from local_search import local_search
        codes=np.arange(256,dtype=np.uint16)
        for constant in (False,True):
            def score(_,blob):
                return {"loss": .4 if constant else zlib.crc32(blob[:-4])/(2**32)}
            toy=SimpleNamespace(metrics=SimpleNamespace(measure=score),engine=SimpleNamespace(packet_image=lambda packet:packet))
            for bits,limit in ((896,9),(896,64),(1088,88),(1088,99),(1280,112)):
                packet,trace=local_search(toy,ArrayForPacket(codes),None,17,bits,limit)
                mode,pos,_=audit.decode_packet(packet)
                measured=audit.validate_local(trace,bits,17,limit,pos,mode==0,codes)
                self.assertEqual(measured,score(None,packet)["loss"])
                if constant:
                    self.assertEqual(mode,0)
                broken=copy.deepcopy(trace)
                broken[-1]["groups"]=broken[0]["groups"]
                with self.assertRaises(ValueError):
                    audit.validate_local(broken,bits,17,limit,pos,mode==0,codes)

    def test_growth_sequence_and_first_tie(self):
        for g in (1,2,4,8):
            rng=np.random.default_rng(42)
            current=set(range(8//g))
            trace=[]
            for _ in range(32//g):
                available=sorted(set(range(256//g))-current)
                pool=[available[0],*rng.permutation(available[1:])[:3*g-1].tolist()]
                trace.append(dict(pool=pool,selected=pool[0],scores=[.25]*len(pool)))
                current.add(pool[0])
            self.assertEqual(audit.validate_growth(trace,42,g,3*g)[40],list(range(40)))
            trace[0]["selected"]=trace[0]["pool"][1]
            with self.assertRaisesRegex(ValueError,"greedy choice"):
                audit.validate_growth(trace,42,g,3*g)

    def test_mse_identity_orientation_and_rank_regret(self):
        pool=[2,*np.random.default_rng(17).permutation(np.arange(3,64))[:7].tolist()]
        state=dict(dataset="DIV2K",image_id="fixture",precision="bf16",seed=17,anchor=list(range(8)),
                   base=dict.fromkeys(audit.OBJECTIVES,1.0),candidates=[],diagnostics={})
        for i,g in enumerate(pool):
            individual=np.array([.05,.08,.01,.015])*(i+1)
            delta=individual.sum()+.05*(-1)**i
            # Scalar reference 1 and initial reconstruction 0 under ordinary MSE.
            joint=1-(1-delta)**2
            additive=sum(1-(1-one)**2 for one in individual)
            residual=joint-additive
            cross=-2*sum(individual[k]*individual[j] for j in range(4) for k in range(j))
            state["candidates"].append(dict(group=g,joint_gain=dict.fromkeys(audit.OBJECTIVES,joint),
                    additive_gain=dict.fromkeys(audit.OBJECTIVES,additive),quadratic_cross=cross,
                    decoder_departure=residual-cross,measured_mse_residual=residual,identity_error=0.0))
        j=[r["joint_gain"]["mse"] for r in state["candidates"]]
        a=[r["additive_gain"]["mse"] for r in state["candidates"]]
        ij,ia=np.argmax(j),np.argmax(a)
        rev=sum((j[i]-j[k])*(a[i]-a[k])<0 for i in range(8) for k in range(i))
        for k in audit.OBJECTIVES:
            state["diagnostics"][k]=dict(joint_winner=pool[ij],additive_winner=pool[ia],mismatch=ij!=ia,
                                          regret=j[ij]-j[ia],reversed_pairs=rev,pair_count=28)
        self.assertLess(audit.mechanism_file(state,"DIV2K","fixture",{}),1e-12)
        state["candidates"][2]["quadratic_cross"] += 1e-4
        with self.assertRaisesRegex(ValueError,"MSE decomposition"):
            audit.mechanism_file(state,"DIV2K","fixture",{})


if __name__=="__main__":
    unittest.main()
