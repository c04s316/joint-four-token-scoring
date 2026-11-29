"""Summarize serialized FlexTok endpoints from matched image/seed experiments.

Run: python analyze.py RESULTS_DIR OUTPUT_DIR [--timing-file TIMING.csv]
All paired effects orient positive differences in favor of the reference method.
The independent sampling unit for intervals is the image.
"""

import argparse
import csv
import hashlib
import json
import math
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np


METRICS = ("loss", "psnr_db", "mse", "lpips", "ms_ssim", "clip_cosine", "delta_e00")
HIGHER = {"psnr_db", "ms_ssim", "clip_cosine"}
DIRECTION = np.array([1.0 if name in HIGHER else -1.0 for name in METRICS])
PAIRS = (
    ("Joint8", "Additive8"), ("Joint8", "SwapMatched"), ("Joint8", "Local9"),
    ("Joint8", "Prefix"), ("SwapMatched", "Local9"), ("SwapMatched", "Prefix"),
    ("JointLegacy", "Swap99"), ("Joint8", "JointLegacy"), ("Additive8", "AdditiveLegacy"),
    ("Group4", "Group1"), ("Group4", "Group2"), ("Group4", "Group8"),
    ("JointMSE", "AdditiveMSE"), ("JointMSE", "Joint8"), ("AdditiveMSE", "Additive8"),
)
CORE = ("Prefix", "Local9", "SwapMatched", "Joint8", "Additive8")
LABELS = dict(Prefix="Official prefix", Local9="9-call swaps", SwapMatched="Matched swaps",
              Joint8="Joint scoring", Additive8="Additive scoring")


def flag(value):
    return value is True or str(value).lower() in ("true", "1", "yes")


def finite(value, label):
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f"{label} is not finite: {value}")
    return number


def integer(value, label, minimum):
    number = finite(value, label)
    if number < minimum or not number.is_integer():
        raise ValueError(f"Invalid {label}: {value}")
    return int(number)


def read_runs(root):
    """Each complete file provides all recorded endpoint rows for a policy."""
    cells = defaultdict(lambda: defaultdict(dict))
    records, timing, digests = [], [], {}
    images, encodings = {}, {}
    for path in sorted(root.rglob("*.json")):
        data = path.read_bytes()
        run = json.loads(data)
        if not isinstance(run, dict) or not {"dataset", "image_id", "precision", "seed", "policy", "rows"} <= run.keys():
            continue
        rel = path.relative_to(root).as_posix()
        digests[rel] = hashlib.sha256(data).hexdigest()
        if not run["rows"]:
            raise ValueError(f"{rel} has no endpoints")
        dataset, policy = str(run["dataset"]), str(run["policy"])
        precision = str(run["precision"]).lower()
        image, seed = str(run["image_id"]), integer(run["seed"], "seed", 0)
        for endpoint in run["rows"]:
            bits = integer(endpoint["bits"], "bits", 1)
            cell = cells[dataset, precision, bits][policy]
            if (image, seed) in cell:
                raise ValueError(f"Duplicate image/seed endpoint in {rel} at {bits} bits")
            metrics = dict(endpoint["metrics"])
            metrics.setdefault("mse", 10.0 ** (-float(metrics["psnr_db"]) / 10))
            ent = dict(dataset=dataset, image_id=image, precision=precision, seed=seed,
                       policy=policy, bits=bits, queries=integer(endpoint["queries"], "queries", 0),
                       packet_sha256=endpoint.get("packet_sha256", ""),
                       image_sha256=run.get("image_sha256", ""), code_sha256=run.get("code_sha256", ""),
                       selected_quartets="")
            if policy in ("Joint8", "Additive8"):
                positions = set(endpoint["positions"])
                quartets = sorted({p // 4 for p in positions})
                if positions != {4*g+j for g in quartets for j in range(4)}:
                    raise ValueError(f"Incomplete quartet in {rel}/{bits}")
                ent["selected_quartets"] = " ".join(map(str, quartets))
            ent.update({k: finite(metrics[k], k) for k in METRICS})
            score = .35*ent["lpips"] + .20*(1-ent["ms_ssim"]) + .008*ent["delta_e00"] + .25*(1-ent["clip_cosine"])
            if abs(score-ent["loss"]) > 1e-6 or not np.isclose(ent["mse"],10.0**(-ent["psnr_db"]/10),rtol=4e-6,atol=1e-10):
                raise ValueError(f"Endpoint metrics disagree with their component definitions: {rel}/{bits}")
            if endpoint.get("packet_hex"):
                wire = bytes.fromhex(endpoint["packet_hex"])
                if (len(wire)*8 != bits or hashlib.sha256(wire).hexdigest() != ent["packet_sha256"]
                        or int.from_bytes(wire[-4:],"big") != zlib.crc32(wire[:-4])):
                    raise ValueError(f"Endpoint packet mismatch: {rel}/{bits}")
            for db, key, field in ((images, (dataset,image), "image_sha256"),
                                   (encodings, (dataset,image,seed,precision), "code_sha256")):
                if ent[field] and db.setdefault(key,ent[field]) != ent[field]:
                    raise ValueError(f"Policies disagree on {field}: {key}")
            cell[image, seed] = ent
            records.append(ent)
            if flag(endpoint.get("timing_verified", run.get("timing_verified", False))):
                timing.append({**run, **endpoint, **{k: ent[k] for k in
                    ("dataset", "image_id", "precision", "seed", "policy", "bits")}})
    if not records:
        raise ValueError(f"No completed endpoint files in {root}")
    return cells, records, timing, digests


def selection_stability(cells, seeds, precision_seeds):
    """Count reversals within images and set changes at the primary rate."""
    summary, detail = {}, []
    for dataset in ("DIV2K", "CLIC"):
        modes = {p: cells.get((dataset, p, 1088), {}) for p in ("bf16", "fp32")}
        def observations(precision):
            a = modes[precision].get("Additive8", {})
            j = modes[precision].get("Joint8", {})
            return {k: a[k]["loss"] - j[k]["loss"] for k in (a.keys() & j.keys())}
        delta = {p: observations(p) for p in modes}
        ids = sorted({i for i, _ in delta["bf16"]})
        complete = [i for i in ids if all((i,s) in delta["bf16"] for s in seeds)]
        seed_changes = sum(min(delta["bf16"][i,s] for s in seeds) < 0 <
                           max(delta["bf16"][i,s] for s in seeds) for i in complete)
        matched = sorted(k for k in delta["bf16"].keys() & delta["fp32"].keys()
                         if k[1] in precision_seeds)
        counts = {}
        for policy in ("Joint8", "Additive8"):
            replacements = []
            for image, seed in matched:
                sets = [set(modes[p][policy][image,seed]["selected_quartets"].split())
                        for p in ("bf16", "fp32")]
                if len(sets[0]) != len(sets[1]):
                    raise ValueError("Unequal quartet counts at the same packet length")
                replaced = len(sets[0] - sets[1])
                replacements.append(replaced)
                detail.append(dict(dataset=dataset, image_id=image, seed=seed, bits=1088, policy=policy,
                                   quartets_replaced=replaced, bf16_add_minus_joint=delta["bf16"][image,seed],
                                   fp32_add_minus_joint=delta["fp32"][image,seed]))
            counts[policy] = sum(n > 0 for n in replacements)
        summary[dataset] = dict(three_seed_images=len(complete), winner_changes_across_seeds=seed_changes,
                                matched_precision_pairs=len(matched), changed_quartet_sets=counts,
                                winner_changes_across_precision=sum(delta["bf16"][k]*delta["fp32"][k] < 0
                                                                   for k in matched))
    return summary, detail


class ImageBootstrap:
    def __init__(self, draws, seed):
        self.draws = draws
        self.seed = seed
        self.weights = {}

    def intervals(self, rows):
        n, k = rows.shape
        if n < 2:
            return [None] * k, [None] * k
        if n not in self.weights:
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, n]))
            self.weights[n] = rng.multinomial(n, np.full(n, 1 / n), size=self.draws) / n
        return np.quantile(self.weights[n] @ rows, (.025, .975), axis=0)


def cohorts(keys, wanted):
    by_seed = defaultdict(set)
    for image, seed in keys:
        by_seed[seed].add(image)
    common = set.intersection(*(by_seed[s] for s in wanted))
    if common:
        yield "all_requested", wanted, sorted(common)
    for seed in sorted(by_seed):
        images = by_seed[seed]
        if images:
            yield "per_seed", (seed,), sorted(images)
        if seed in wanted and common and images != common:
            yield "per_seed_on_complete_images", (seed,), sorted(common)


def seed_label(seeds):
    return ",".join(str(s) for s in seeds)


def ids_digest(ids):
    return hashlib.sha256("\n".join(ids).encode("utf8")).hexdigest()


def vector(row):
    return np.array([row[m] for m in METRICS])


def endpoint_means(cells, wanted, precision_seeds):
    output = []
    for (dataset, precision, bits), methods in sorted(cells.items()):
        for policy, cell in sorted(methods.items()):
            for scope, seeds, images in cohorts(cell.keys(), precision_seeds if precision == "fp32" else wanted):
                obs = [cell[i, s] for i in images for s in seeds]
                row = dict(dataset=dataset, precision=precision, bits=bits, policy=policy,
                           scope=scope, seeds=seed_label(seeds), images=len(images), observations=len(obs),
                           image_ids_sha256=ids_digest(images), queries_mean=np.mean([e["queries"] for e in obs]),
                           queries_min=min(e["queries"] for e in obs), queries_max=max(e["queries"] for e in obs))
                row.update({m + "_mean": np.mean([e[m] for e in obs]) for m in METRICS})
                output.append(row)
    return output


def contrast_values(meta, differences, wanted, bootstrap, contrasts, individual):
    for (i, s), v in sorted(differences.items()):
        individual.append({**meta, "image_id": i, "seed": s, **dict(zip(METRICS, v))})
    for scope, seeds, images in cohorts(differences.keys(), wanted):
        # Equal weight per image, with seeds paired within image before resampling.
        values = np.array([np.mean([differences[i, s] for s in seeds], axis=0) for i in images])
        low, high = bootstrap.intervals(values)
        means = values.mean(axis=0)
        for j, metric in enumerate(METRICS):
            signed = values[:, j]
            wins = int(np.sum(signed > 0))
            losses = int(np.sum(signed < 0))
            trials = wins + losses
            sign_p = min(1.0, (2 * sum(math.comb(trials, i) for i in range(min(wins, losses) + 1)))
                         / (2**trials)) if trials else None
            contrasts.append({**meta, "scope": scope, "seeds": seed_label(seeds),
                "images": len(images), "paired_observations": len(images) * len(seeds),
                "image_ids_sha256": ids_digest(images), "metric": metric, "mean_advantage": means[j],
                "ci95_low": low[j], "ci95_high": high[j],
                "positive_images": wins, "negative_images": losses, "zero_images": int(np.sum(signed == 0)),
                "sign_test_two_sided_p": sign_p})


def paired_analysis(cells, wanted, precision_seeds, bootstrap):
    contrasts, individual = [], []
    for (dataset, precision, bits), methods in sorted(cells.items()):
        for reference, comparator in PAIRS:
            if reference not in methods or comparator not in methods:
                continue
            a, b = methods[reference], methods[comparator]
            if (comparator == "SwapMatched" or (reference,comparator) == ("JointLegacy","Swap99")
                    or (reference.startswith("Group") and comparator.startswith("Group"))):
                if any(a[key]["queries"] != b[key]["queries"] for key in a.keys() & b.keys()):
                    raise ValueError(f"Unequal query counts in intended matched comparison: {reference}, {comparator}, {bits}")
            diffs = {k: (vector(a[k]) - vector(b[k])) * DIRECTION for k in a.keys() & b.keys()}
            meta = dict(dataset=dataset, precision=precision, bits=bits, kind="policy",
                        reference=reference, comparator=comparator)
            contrast_values(meta, diffs, precision_seeds if precision == "fp32" else wanted,
                            bootstrap, contrasts, individual)
        if all(name in methods for name in ("Joint8","Additive8","JointMSE","AdditiveMSE")):
            joint, additive, jmse, amse = (methods[p] for p in ("Joint8","Additive8","JointMSE","AdditiveMSE"))
            paired = joint.keys() & additive.keys() & jmse.keys() & amse.keys()
            for a,b,reference,comparator in ((joint,additive,"Joint8","Additive8"),(jmse,amse,"JointMSE","AdditiveMSE")):
                diffs = {k:(vector(a[k])-vector(b[k]))*DIRECTION for k in paired}
                meta = dict(dataset=dataset, precision=precision, bits=bits, kind="objective_crossover",
                            reference=reference, comparator=comparator)
                contrast_values(meta,diffs,wanted,bootstrap,contrasts,individual)
        other = cells.get((dataset, "fp32", bits))
        if precision != "bf16" or not other:
            continue
        if not all(name in cell for name in ("Joint8", "Additive8") for cell in (methods, other)):
            continue
        bj, ba = methods["Joint8"], methods["Additive8"]
        fj, fa = other["Joint8"], other["Additive8"]
        paired = bj.keys() & ba.keys() & fj.keys() & fa.keys()
        diff = {k: (vector(fj[k]) - vector(fa[k]) - vector(bj[k]) + vector(ba[k])) * DIRECTION for k in paired}
        meta = dict(dataset=dataset, precision="fp32_minus_bf16", bits=bits, kind="precision_interaction",
                    reference="Joint8 advantage over Additive8 in FP32", comparator="same advantage in BF16")
        contrast_values(meta, diff, precision_seeds, bootstrap, contrasts, individual)
    return contrasts, individual


def extra_timings(path):
    if path.is_dir():
        _, _, observations, _ = read_runs(path)
        return observations
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    doc = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(doc, list):
        return doc
    meta = {k: v for k, v in doc.items() if k != "rows"}
    return [{**meta, **r} for r in doc["rows"]]


def archived_swaps(root, cells, bootstrap):
    """Certify legacy Joint choices against no-current argmin, retaining distinct provenance."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from packet_format import deserialize

    audit = []
    endpoints, contrasts, effects = [], [], []
    differences = defaultdict(dict)
    for trace_file in sorted(root.glob("*/Joint8/trace.json")):
        folder = trace_file.parent
        image = folder.parent.name
        trajectory = json.loads(trace_file.read_bytes())
        originals = json.loads((folder / "results.json").read_bytes())
        if len(trajectory) != 14 or len(originals) != 3:
            raise ValueError(f"Incomplete legacy Joint8 trajectory: {image}")
        scores, groups = [], {0, 1}
        rng = np.random.default_rng(17)
        selected = {}
        for step, record in enumerate(trajectory, 1):
            unused = sorted(set(range(64)) - groups)
            pool = [unused[0], *rng.permutation(unused[1:])[:7].tolist()]
            gains = np.asarray(record["scores"], dtype=float)
            if gains.shape != (8,) or not np.isfinite(gains).all() or not np.isfinite(record["current_loss"]):
                raise ValueError(f"Invalid candidate scores: {image}/{step}")
            if record["pool"] != pool or record["selected"] != pool[int(np.argmax(gains))]:
                raise ValueError(f"Candidate pool/choice disagreement: {image}/{step}")
            # Strictly ordered rounded c-L values certify the same order for the
            # underlying L values (rounded subtraction is monotone). A tie would
            # require checking raw losses to certify the effect of removing c.
            margin = float(np.sort(gains)[-1] - np.sort(gains)[-2])
            if margin <= 0:
                raise ValueError(f"Uncertified maximum tie in archived Joint8 trace: {image}/{step}")
            scores.append(margin)
            groups.add(record["selected"])
            selected[step] = [4 * g + j for g in sorted(groups) for j in range(4)]
        raw_codes = (folder.parent / "source_codes.u16be").read_bytes()
        codes = np.frombuffer(raw_codes, dtype=">u2")
        for row in originals:
            bits = int(row["target_bits"])
            steps = {896: 8, 1088: 11, 1280: 14}[bits]
            original_queries, no_current_queries = steps * 9, steps * 8
            packet = (folder / f"{bits}.bin").read_bytes()
            digest = hashlib.sha256(packet).hexdigest()
            pos, values, prefix = deserialize(packet)
            if (row["image_id"] != image or row["policy"] != "Joint8" or len(packet) * 8 != bits
                    or row["scoring_calls"] != original_queries or row["packet_sha256"] != digest or prefix
                    or row["codes_sha256"] != hashlib.sha256(raw_codes).hexdigest() or pos != selected[steps]
                    or not np.array_equal(codes[pos], values)):
                raise ValueError(f"Legacy Joint8 packet/accounting check failed: {image}/{bits}")
            methods = cells.get(("CLIC", "bf16", bits), {})
            key = (image, 17)
            replay = methods.get("Joint8", {}).get(key)
            if replay is not None and (replay["packet_sha256"] != digest or replay["queries"] != no_current_queries):
                raise ValueError(f"Fresh optimized Joint8 replay differs from archive: {image}/{bits}")
            legacy = {m: finite(row[m], m) for m in METRICS if m != "mse"}
            legacy["mse"] = 10.0 ** (-legacy["psnr_db"] / 10)
            audit.append(dict(image_id=image, bits=bits, steps=steps, unique_maxima=steps,
                smallest_winner_margin=min(scores[:steps]), original_queries=original_queries,
                certified_no_current_queries=no_current_queries, packet_sha256=digest,
                source_sha256=row["source_sha256"], trace_sha256=hashlib.sha256(trace_file.read_bytes()).hexdigest(),
                fresh_replay_checked=replay is not None,
                replay_loss_delta=(replay["loss"] - legacy["loss"]) if replay else None))
            for name, budget in (("SwapMatched", no_current_queries), ("Swap99", 99)):
                fresh = methods.get(name, {}).get(key)
                if fresh is None:
                    continue
                if name == "Swap99" and original_queries != budget:
                    raise ValueError(f"99-call comparison incompatible with {bits} bits")
                if (fresh["queries"] != budget or fresh["code_sha256"] != row["codes_sha256"]
                        or fresh["image_sha256"] != row["source_sha256"]):
                    raise ValueError(f"Swap input/query mismatch: {name}/{image}/{bits}")
                joint = "Joint8-certified" if name == "SwapMatched" else "JointLegacy"
                differences[bits, joint, name][key] = (vector(legacy) - vector(fresh)) * DIRECTION
                endpoints.append(dict(image_id=image, bits=bits, seed=17, reference=joint,
                    comparator=name, queries_per_method=budget, reference_loss=legacy["loss"],
                    reference_psnr_db=legacy["psnr_db"], comparator_loss=fresh["loss"],
                    comparator_psnr_db=fresh["psnr_db"], reference_packet_sha256=digest,
                    comparator_packet_sha256=fresh["packet_sha256"]))
    if not audit:
        raise ValueError(f"No archived CLIC Joint8 trajectories in {root}")
    for (bits, reference, comparator), vals in sorted(differences.items()):
        meta = dict(dataset="CLIC", precision="bf16", bits=bits, kind="archive_matched",
                    reference=reference, comparator=comparator)
        contrast_values(meta, vals, (17,), bootstrap, effects, [])
        contrasts.extend(r for r in effects if r["scope"] == "per_seed")
        effects.clear()
    return audit, endpoints, contrasts


def timing_analysis(observations):
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in observations:
        if not flag(r.get("timing_verified", False)):
            continue
        sender = finite(r["sender_s"], "sender_s")
        if sender <= 0:
            raise ValueError("A standalone sender time must be positive")
        receiver = r.get("receiver_s")
        if receiver is not None and receiver != "":
            receiver = finite(receiver, "receiver_s")
            if receiver <= 0:
                raise ValueError("A receiver time must be positive")
        else:
            receiver = None
        trial = (str(r["image_id"]), int(r["seed"]), str(r.get("timing_block") or ""))
        methods = groups[str(r["dataset"]), str(r["precision"]).lower(), int(r["bits"])]
        queries = integer(r["queries"], "queries", 0) if r.get("queries") not in (None,"") else None
        methods[str(r["policy"])][trial].append((sender, receiver, queries))
    marginals, paired = [], []
    for (dataset, precision, bits), methods in sorted(groups.items()):
        meta = dict(dataset=dataset, precision=precision, bits=bits)
        for policy, trials in sorted(methods.items()):
            tx, rx = defaultdict(list), defaultdict(list)
            for (image, _, _), obs in trials.items():
                tx[image].append(np.median([t for t, _, _ in obs]))
                rec = [t for _, t, _ in obs if t is not None]
                if rec:
                    rx[image].append(np.median(rec))
            counts = [q for observations in trials.values() for _,_,q in observations if q is not None]
            marginals.append({**meta, "policy": policy, "images": len(tx),
                "standalone_measurements": sum(len(v) for v in trials.values()),
                "queries_min": min(counts) if counts else None, "queries_max": max(counts) if counts else None,
                "sender_s_median": np.median([np.median(vals) for vals in tx.values()]),
                "receiver_s_median": np.median([np.median(vals) for vals in rx.values()]) if rx else None})
        for reference, comparator in PAIRS:
            if reference not in methods or comparator not in methods:
                continue
            a, b = methods[reference], methods[comparator]
            diffs, ratios = defaultdict(list), defaultdict(list)
            n = 0
            for key in a.keys() & b.keys():
                image, _, block = key
                if block:
                    first = np.median([x for x, _, _ in a[key]])
                    second = np.median([x for x, _, _ in b[key]])
                    diffs[image].append(second - first)
                    ratios[image].append(second / first)
                    n += 1
            if n:
                paired.append({**meta, "reference": reference, "comparator": comparator,
                    "images": len(ratios), "paired_image_seed_blocks": n,
                    "median_sender_difference_comparator_minus_reference_s": np.median([np.median(v) for v in diffs.values()]),
                    "median_sender_ratio_comparator_over_reference": np.median([np.median(v) for v in ratios.values()])})
    return marginals, paired


def tradeoff_points(cells, seeds, policies):
    """Use the same images and seeds at every endpoint in a dataset's panels."""
    figures = []
    for dataset in sorted({dataset for dataset, _, _ in cells}):
        rates = sorted(bits for d, precision, bits in cells if d == dataset and precision == "bf16")
        selected = {}
        for rate in rates:
            methods = cells[dataset, "bf16", rate]
            for policy in policies:
                if policy in methods and all(any(s == seed for _, s in methods[policy]) for seed in seeds):
                    selected[rate, policy] = methods[policy]
        if len({m for _, m in selected}) < 2:
            continue
        ids = set.intersection(*({i for i, s in cell if s == seed}
                                 for cell in selected.values() for seed in seeds))
        if not ids:
            continue
        for (bits, policy), cell in sorted(selected.items()):
            obs = [cell[i, s] for i in sorted(ids) for s in seeds]
            figures.append(dict(dataset=dataset, precision="bf16", policy=policy, bits=bits, seeds=seed_label(seeds),
                                images=len(ids), image_ids_sha256=ids_digest(sorted(ids)),
                                loss_mean=np.mean([r["loss"] for r in obs]), psnr_db_mean=np.mean([r["psnr_db"] for r in obs]),
                                queries_mean=np.mean([r["queries"] for r in obs])))
    return figures


def plot_tradeoff(points, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    datasets = sorted({r["dataset"] for r in points})
    styles = {"Prefix": ("#595959", "s", ":"), "Local9": ("#009E73", "D", "--"),
              "SwapMatched": ("#D55E00", "o", "--"), "Joint8": ("#0072B2", "+", "-"),
              "Additive8": ("#865391", "^", "-.")}
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": .65})
    fig, axes = plt.subplots(len(datasets), 3, squeeze=False, figsize=(7.12, .8 + 2.22 * len(datasets)))
    legend = {}
    for i, dataset in enumerate(datasets):
        entries = [r for r in points if r["dataset"] == dataset]
        ticks = sorted({r["bits"] for r in entries})
        for j, (metric, title) in enumerate((("loss_mean", "Composite loss"), ("psnr_db_mean", "PSNR (dB)"),
                                             ("queries_mean", "Search decodes"))):
            ax = axes[i, j]
            for policy in CORE:
                group = sorted((r for r in entries if r["policy"] == policy), key=lambda r: r["bits"])
                if not group:
                    continue
                color, marker, ls = styles[policy]
                line, = ax.plot([r["bits"] for r in group], [r[metric] for r in group], ls=ls, color=color,
                                marker=marker, markerfacecolor="none", mew=1.1,
                                ms=6 if policy in ("SwapMatched", "Joint8") else 4.5, lw=1.15,
                                zorder=4 if policy == "Joint8" else 3)
                legend[policy] = line
            ax.grid(axis="y", linewidth=.45, color="#dddddd")
            ax.set_xticks(ticks)
            ax.set_xlabel("Packet length (bits)")
            ax.set_ylabel(title)
            if j == 0:
                ax.set_title(f"{dataset.upper()}  ($n$ = {entries[0]['images']})", loc="left", fontsize=9)
            if j == 2:
                ax.set_ylim(bottom=-max(1, ax.get_ylim()[1] * .03))
                ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
    order = [p for p in CORE if p in legend]
    fig.legend([legend[p] for p in order], [LABELS[p] for p in order], loc="upper center",
               bbox_to_anchor=(.5, 1), ncol=min(5, len(order)), frameon=False, columnspacing=1.2,
               fontsize=7.6, handlelength=2.1, handletextpad=.4)
    fig.tight_layout(rect=(0, 0, 1, 1 - .11 / len(datasets)), h_pad=1.15, w_pad=.85)
    fig.savefig(path, bbox_inches="tight", pad_inches=.035, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def write_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf8")
        return
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--timing-file", type=Path, help="Separate timing directory or CSV/JSON; replaces embedded timings")
    ap.add_argument("--archived-clic", type=Path, help="Existing CLIC run for strict-rank Joint8 certificate and full-cohort swaps")
    ap.add_argument("--seeds", nargs="+", type=int, default=[17, 42, 2026])
    ap.add_argument("--precision-seeds", nargs="+", type=int, default=[17, 42])
    ap.add_argument("--plot-seeds", nargs="+", type=int, default=[17])
    ap.add_argument("--plot-policies", nargs="+", choices=CORE, default=list(CORE))
    ap.add_argument("--bootstrap", type=int, default=20000)
    ap.add_argument("--bootstrap-seed", type=int, default=20261129)
    args = ap.parse_args()
    if args.bootstrap < 2 or any(len(set(v)) != len(v) for v in (args.seeds, args.precision_seeds, args.plot_seeds)):
        ap.error("Use distinct seeds and at least two bootstrap draws")
    cells, raw, timing, hashes = read_runs(args.results)
    args.output.mkdir(exist_ok=True, parents=True)
    bootstrap = ImageBootstrap(args.bootstrap, args.bootstrap_seed)
    endpoint = endpoint_means(cells, tuple(args.seeds), tuple(args.precision_seeds))
    effects, detailed = paired_analysis(cells, tuple(args.seeds), tuple(args.precision_seeds), bootstrap)
    if args.timing_file:
        timing = extra_timings(args.timing_file)
    medians, speeds = timing_analysis(timing)
    points = tradeoff_points(cells, tuple(args.plot_seeds), args.plot_policies)
    stability, selection_rows = selection_stability(cells, args.seeds, args.precision_seeds)
    tables = dict(per_image_seed=raw, endpoints=endpoint, paired_contrasts=effects, paired_image_seed=detailed,
                  verified_timing=medians, paired_timing=speeds, tradeoff_points=points,
                  precision_quartet_changes=selection_rows)
    archive_effects = []
    if args.archived_clic:
        archive_audit, archive_endpoints, archive_effects = archived_swaps(args.archived_clic, cells, bootstrap)
        tables.update(archive_joint_certificate=archive_audit, archive_swap_endpoints=archive_endpoints,
                      archive_swap_contrasts=archive_effects)
    for name, rows in tables.items():
        write_csv(args.output / (name + ".csv"), rows)
    figure = args.output / "rate_quality_compute.pdf"
    if points:
        plot_tradeoff(points, figure)
    elif figure.exists():
        figure.unlink()
    meta = dict(bootstrap_draws=args.bootstrap, bootstrap_seed=args.bootstrap_seed,
        interval="Paired percentile bootstrap; average paired differences over the specified seeds within each image, then resample images.",
        sign="Positive favors the reference: comparator minus reference for loss, MSE, LPIPS and delta E; reference minus comparator for PSNR, MS-SSIM and CLIP.",
        precision_interaction="FP32 Joint8 advantage minus BF16 Joint8 advantage, restricted to the same images, rates and seeds in all four arms.",
        mse="Per-image normalized RGB mean squared error from the metric record or 10^(-PSNR_dB/10).",
        timing="Only verified standalone timings. Medians are computed per trial, then per image, then across images. Paired comparisons require matching named timing blocks.",
        sign_test="Exact two-sided binomial sign test for paired image effects, excluding exact ties; separate from the magnitude-based bootstrap interval, unadjusted.",
        requested_seeds=args.seeds, precision_seeds=args.precision_seeds, plot_seeds=args.plot_seeds,
        source_files_sha256=hashes, timing_file_sha256=hashlib.sha256(args.timing_file.read_bytes()).hexdigest()
        if args.timing_file and args.timing_file.is_file() else None,
        plotted_common_cohort=bool(points), table_rows={n: len(rows) for n, rows in tables.items()},
        endpoints=endpoint, paired_contrasts=effects, archived_swap_contrasts=archive_effects,
        primary_selection_stability=stability,
        verified_timing=medians, paired_timing=speeds)
    (args.output / "analysis.json").write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps(meta["table_rows"]))


if __name__ == "__main__":
    main()
