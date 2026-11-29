"""Derived diagnostic for a common anchor and the same fixed-width first pool."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('run', type=Path)
    parser.add_argument('--seed', type=int, default=20261128)
    args = parser.parse_args()
    with args.manifest.open(encoding='utf-8-sig', newline='') as f:
        ids = [row['image_id'] for row in csv.DictReader(f)]
    rows = []
    for image_id in ids:
        first = []
        for name in ('Joint8','Additive8'):
            trace = json.loads((args.run / image_id / name / 'trace.json').read_text())
            first.append(trace[0])
        joint, additive = first
        if joint['pool'] != additive['pool'] or len(joint['pool']) != 8:
            raise ValueError(f'First candidate sets differ for {image_id}')
        if abs(joint['current_loss'] - additive['current_loss']) > 1e-7:
            raise ValueError(f'First anchor reconstructions differ for {image_id}')
        j, a = np.asarray(joint['scores']), np.asarray(additive['scores'])
        idx_j, idx_a = int(j.argmax()), int(a.argmax())
        if joint['pool'][idx_j] != joint['selected'] or joint['pool'][idx_a] != additive['selected']:
            raise ValueError(f'Logged first choice does not use first maximum for {image_id}')
        rows.append(dict(image_id=image_id, pool=joint['pool'], anchor_loss=joint['current_loss'],
                         joint_scores=j.tolist(), additive_scores=a.tolist(), joint_choice=joint['selected'],
                         additive_choice=additive['selected'], mismatch=int(idx_j != idx_a),
                         regret=float(j[idx_j] - j[idx_a]), joint_tie=int((j==j.max()).sum()>1),
                         additive_tie=int((a==a.max()).sum()>1),
                         additive_underestimate=float(np.mean(j>a)), additive_overestimate=float(np.mean(j<a))))
    idx = np.random.default_rng(args.seed).integers(len(ids), size=(20000, len(ids)))
    quantities = {}
    for name in ('mismatch','regret','additive_underestimate','additive_overestimate'):
        vals = np.array([row[name] for row in rows])
        quantities[name] = dict(mean=float(vals.mean()), ci95_low=float(np.quantile(vals[idx].mean(1), .025)),
                                ci95_high=float(np.quantile(vals[idx].mean(1), .975)))
    summary = dict(images=len(ids), candidates_per_image=8, states_per_image=1, bootstrap_resamples=20000,
                   seed=args.seed, mismatches=sum(row['mismatch'] for row in rows),
                   joint_ties=sum(row['joint_tie'] for row in rows), additive_ties=sum(row['additive_tie'] for row in rows),
                   tie_rule='first exact maximum in logged proposal order', quantities=quantities,
                   scope='secondary analysis of the first state only; no re-decoding or exploration after divergence')
    (args.run/'initial_state_per_image.json').write_text(json.dumps(rows, indent=2))
    (args.run/'initial_state_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__=='__main__':
    main()
