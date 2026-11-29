"""Anytime, packet-scored local refinement rooted at the native prefix."""
from itertools import combinations
import numpy as np

from packet_format import serialize

COUNT = {896: 10, 1088: 13, 1280: 16}


def initial_packets(count):
    """The native and eight sparse options from the archived nine-packet control."""
    prefix=set(range(count))
    yield True,list(range(count+1))
    yield False,sorted(prefix)
    for dropped in (count-2,count-1):
        for added in (count,count+1,count+2):
            yield False,sorted((prefix-{dropped})|{added})
    yield False,sorted((prefix-{count-2,count-1})|{count+1,count+2})


def neighborhood(center, seen, rng, width=8):
    selected=set(center)
    removable=sorted(selected-{0,1})
    unseen=sorted(set(range(64))-selected)
    one=[]
    for drop in removable:
        for add in unseen:
            result=tuple(sorted((selected-{drop})|{add}))
            if (False,result) not in seen:
                one.append((abs(drop-add),drop,add,result))
    one.sort()
    if len(one)<width:
        raise RuntimeError("One-exchange neighborhood exhausted")
    # Three close alternatives, four uniformly sampled distant or close single
    # exchanges, and one two-exchange move in each full round.
    close=[a[3] for a in one[:3]]
    random_idx=rng.choice(len(one)-3,size=4,replace=False)+3
    group=close+[one[int(i)][3] for i in random_idx]
    double=None
    for _ in range(128):
        dropped=rng.choice(removable,size=2,replace=False).tolist()
        added=rng.choice(unseen,size=2,replace=False).tolist()
        candidate=tuple(sorted((selected-set(dropped))|set(added)))
        if (False,candidate) not in seen:
            double=candidate
            break
    if double is None:
        for d in combinations(removable,2):
            for a in combinations(unseen,2):
                candidate=tuple(sorted((selected-set(d))|set(a)))
                if (False,candidate) not in seen:
                    double=candidate
                    break
            if double is not None:
                break
    if double is None:
        raise ValueError("Two-exchange neighborhood exhausted")
    return (group+[double])[:width]


def local_search(study,codes,prepared,seed,bits,limit):
    m=COUNT[bits]
    rng=np.random.default_rng(seed)
    codes_cpu=codes.cpu().numpy()
    history=[]
    seen=set()
    blobs=[]
    best_sparse=None
    best_all=None
    def evaluate(native,groups,round_id):
        nonlocal best_sparse,best_all
        key=(native,tuple(sorted(groups)))
        if key in seen:
            raise ValueError("Duplicate candidate packet")
        seen.add(key)
        selected_positions=[4*g+j for g in key[1] for j in range(4)]
        pkt=serialize(codes_cpu,selected_positions,native)
        assert len(pkt)*8==bits
        value=study.metrics.measure(prepared,study.engine.packet_image(pkt))["loss"]
        i=len(history)
        history.append(dict(round=round_id,groups=list(key[1]),native=native,loss=value))
        blobs.append(pkt)
        if best_all is None or value<history[best_all]["loss"]:
            best_all=i
        if not native and (best_sparse is None or value<history[best_sparse]["loss"]):
            best_sparse=i
    for native,groups in initial_packets(m):
        evaluate(native,groups,0)
    round_id=0
    while len(history)<limit:
        round_id+=1
        center=history[best_sparse]["groups"]
        for grp in neighborhood(center,seen,rng,min(8,limit-len(history))):
            evaluate(False,grp,round_id)
    assert len(set(blobs))==len(history)==limit
    return blobs[best_all],history
