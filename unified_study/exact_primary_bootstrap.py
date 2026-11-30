"""Recompute the exact empirical image-bootstrap distribution at the primary rate."""
import argparse
import json
from math import factorial, prod
from pathlib import Path

def compositions(parts, total):
    if parts == 1:
        yield (total,)
    else:
        for count in range(total + 1):
            for tail in compositions(parts - 1, total - count):
                yield (count, *tail)

def verify(run):
    manifest = json.loads((run/"manifest.json").read_bytes())
    result = {}
    for dataset in ("DIV2K", "CLIC"):
        deltas = []
        for row in manifest[dataset][:8]:
            by_seed = []
            for seed in (17, 42, 2026):
                base = run/"results"/dataset/row["image_id"]/"bf16"/str(seed)
                def loss(policy):
                    runs = json.loads((base/(policy+".json")).read_bytes())["rows"]
                    return next(x["metrics"]["loss"] for x in runs if x["bits"] == 1088)
                by_seed.append(loss("Additive8") - loss("Joint8"))
            deltas.append(sum(by_seed)/3)
        n = len(deltas)
        weighted = sorted((sum(k*d for k,d in zip(counts,deltas))/n,
                           factorial(n)//prod(factorial(k) for k in counts))
                          for counts in compositions(n,n))
        ordered_resamples = n**n
        assert sum(mass for _,mass in weighted) == ordered_resamples
        def quantile(q):
            cumulative = 0
            for value,mass in weighted:
                cumulative += mass
                if cumulative >= q*ordered_resamples:
                    return value
        result[dataset] = dict(images=n, mean=sum(deltas)/n, ordered_resamples=ordered_resamples,
                               exact_percentile_025=quantile(.025), exact_percentile_975=quantile(.975))
    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, help="Write the check as JSON; otherwise print it")
    args = parser.parse_args()
    report = json.dumps(verify(args.run), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf8")
    else:
        print(report, end="")
