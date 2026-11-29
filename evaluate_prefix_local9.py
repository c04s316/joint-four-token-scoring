"""Nine fixed, equal-byte candidates near the native FlexTok prefix."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from evaluate_flextok import (FrozenMetrics, HERE, Receiver, SUBSET_BITS, load_model, peak,
                             positions, rgb_tensor, save_atomic, serialize, timer, warmup)


POLICY = 'PrefixLocal9'


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def save_json(path, value):
    save_atomic(path, json.dumps(value, indent=2, allow_nan=False).encode())


def proposal(q):
    short = set(range(q))
    yield 'native', True, list(range(q + 1))
    yield 'short', False, sorted(short)
    for removed in (q - 2, q - 1):
        for added in (q, q + 1, q + 2):
            yield f'swap_{removed}_{added}', False, sorted((short - {removed}) | {added})
    yield 'double', False, sorted((short - {q - 2, q - 1}) | {q + 1, q + 2})


def pack(codes, groups, is_prefix):
    live = positions(groups)
    transmitted = codes[live].cpu().tolist()
    return serialize(dict(zip(live, transmitted)), live, is_prefix)


def calibration(receiver, metrics, image, q):
    # This is an independently timed, search-free prefix on the same host.
    start = timer()
    ref = rgb_tensor(image)
    tokens = receiver.encoding(ref)
    packet = pack(tokens, list(range(q + 1)), True)
    sender = timer() - start
    start = timer()
    recon = receiver.packet_image(packet)
    rx = timer() - start
    measured = metrics.measure(metrics.prepare(ref), recon)
    return packet, dict(calibration_prefix_sender_s=sender, calibration_prefix_receiver_s=rx,
                        calibration_prefix_loss=measured['loss'], calibration_prefix_packet_sha256=digest(packet))


def evaluate(receiver, metrics, image, q, bits):
    torch.cuda.reset_peak_memory_stats()
    start = timer()
    ref = rgb_tensor(image)
    codes = receiver.encoding(ref)
    prepared = metrics.prepare(ref)
    candidates, packets = [], []
    for name, native, groups in proposal(q):
        packet = pack(codes, groups, native)
        if len(packet) * 8 != bits:
            raise ValueError(f'Candidate {name} at {bits} bits has {len(packet)} bytes')
        # No image, score or previous endpoint is reused as a candidate result.
        score = metrics.measure(prepared, receiver.packet_image(packet))
        candidates.append(dict(index=len(packets), id=name, mode='prefix' if native else 'subset', groups=groups, **score))
        packets.append(packet)
    winner = min(candidates, key=lambda c: c['loss'])
    packet = pack(codes, winner['groups'], winner['mode'] == 'prefix')
    tx = timer() - start
    tx_peak = peak()
    torch.cuda.reset_peak_memory_stats()
    start = timer()
    decoded = receiver.packet_image(packet)
    rx = timer() - start
    rx_peak = peak()
    endpoints = metrics.measure(prepared, decoded)
    if not np.allclose([endpoints[k] for k in endpoints], [winner[k] for k in endpoints], atol=1e-7, rtol=0):
        raise ValueError('Selected score differs from independent packet replay')
    if packets[winner['index']] != packet:
        raise ValueError('Final serialized bytes differ from scored proposal')
    for candidate, contents in zip(candidates, packets):
        candidate.update(packet_sha256=digest(contents), packet_bytes=len(contents))
    code_bytes = codes.cpu().numpy().astype('>u2').tobytes()
    result = dict(policy=POLICY, target_bits=bits, packet_bytes=len(packet), packet_sha256=digest(packet),
                  codes_sha256=digest(code_bytes), selected_id=winner['id'], selected_mode=winner['mode'],
                  selected_registers=len(winner['groups'])*4, scoring_calls=len(candidates),
                  prefix_replay_loss=candidates[0]['loss'], scored_selected_loss=winner['loss'],
                  sender_s=tx, receiver_s=rx, sender_peak_mib=tx_peak, receiver_peak_mib=rx_peak, **endpoints)
    return result, code_bytes, candidates, packets, packet, decoded


def audit_prefix(previous, candidates, packets, calibration_data):
    packet, fields = calibration_data
    if packet != packets[0] or digest(packet) != previous['packet_sha256']:
        raise ValueError('Native-prefix calibration or previous-run prefix packet mismatch')
    for k in ('loss','psnr_db','lpips','ms_ssim','delta_e00','clip_cosine'):
        if abs(candidates[0][k] - float(previous[k])) > 1e-6:
            raise ValueError(f'Prefix replay differs from previous run on {k}')
    if abs(fields['calibration_prefix_loss'] - candidates[0]['loss']) > 1e-7:
        raise ValueError('Same-session prefix calibration differs from the scored prefix')


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('previous', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--warm-image', required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    frozen = json.loads((args.previous/'frozen_run.json').read_text())
    for path, expected in frozen['scripts'].items():
        if digest((HERE/path).read_bytes()) != expected:
            raise ValueError(f'Original frozen module changed: {path}')
    if digest(args.manifest.read_bytes()) != frozen['manifest_sha256']:
        raise ValueError('Source manifest changed')
    if torch.cuda.get_device_name() != frozen['hardware'] or torch.version.cuda != frozen['cuda']:
        raise ValueError('Device/driver toolkit differs from original run')
    for pkg, version in frozen['software'].items():
        if importlib.metadata.version(pkg) != version:
            raise ValueError(f'Changed dependency: {pkg}')
    checks = json.loads((HERE/'runtime/public_model_smoke.json').read_text())['checkpoint_sha256']
    for key, path in [('d12', HERE/'runtime/d12/model.safetensors'),
                      ('clip-vit-base-patch32', HERE/'runtime/clip-vit-base-patch32/pytorch_model.bin')]:
        with path.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=checks[key]:
                raise ValueError(f'Checkpoint checksum mismatch: {key}')
    prior_summary = json.loads((args.previous/'summary.json').read_text())
    if not prior_summary['strict_wire_trajectory_and_objective_checks']:
        raise ValueError('Previous run did not pass strict validation')
    prior_csv = args.previous/'endpoints.csv'
    if digest(prior_csv.read_bytes()) != prior_summary['measurements_sha256']:
        raise ValueError('Prior endpoint records changed')
    with prior_csv.open(encoding='utf-8-sig', newline='') as f:
        prefixes = {(r['image_id'],int(r['target_bits'])):r for r in csv.DictReader(f) if r['policy']=='Prefix'}
    with args.manifest.open(encoding='utf-8-sig', newline='') as f:
        items=list(csv.DictReader(f))
    spec = dict(frozen, new_evaluator_sha256=digest(Path(__file__).read_bytes()), weights_sha256=checks,
                prior_measurements_sha256=prior_summary['measurements_sha256'], policy=POLICY,
                rate_candidates={str(b):list(proposal(n//4)) for n,b in SUBSET_BITS.items()},
                calibration_order='native first for even image index plus rate index; native last for odd')
    if (args.output/'frozen_run.json').exists() and json.loads((args.output/'frozen_run.json').read_text())!=json.loads(json.dumps(spec)):
        raise ValueError('Run directory contains incompatible previous measurements')
    save_json(args.output/'frozen_run.json',spec)
    torch.set_num_threads(4)
    start = timer()
    receiver = Receiver(load_model(),frozen['precision'])
    model_load = timer()-start
    start = timer()
    metrics = FrozenMetrics(HERE/'runtime/clip-vit-base-patch32')
    metric_load = timer()-start
    with Image.open(args.warm_image) as img:
        facts = warmup(receiver,metrics,img.convert('RGB'),True)
    facts.update(model_load_s=model_load,metric_load_s=metric_load,warmup_image=args.warm_image.name)
    save_json(args.output/'warmup.json',facts)
    print('Validated prior files, source manifests, model/metric weights and warm-up equivalence.',flush=True)
    rows=[]
    for i,item in enumerate(items):
        image_id=item['image_id']
        image_path=args.manifest.parent/item['relative_path']
        if digest(image_path.read_bytes()) != item['sha256']:
            raise ValueError(f'Changed source image: {image_id}')
        with Image.open(image_path) as src:
            image=src.convert('RGB')
        directory=args.output/image_id
        directory.mkdir(exist_ok=True)
        prior_codes=(args.previous/image_id/'source_codes.u16be').read_bytes()
        for j,(count,bits) in enumerate(SUBSET_BITS.items()):
            finished=directory/f'{bits}.endpoint.json'
            if finished.exists():
                row=json.loads(finished.read_text())
                if digest((args.output/row['packet_path']).read_bytes())!=row['packet_sha256']:
                    raise ValueError(f'Damaged stored endpoint: {finished}')
                rows.append(row)
                continue
            q=count//4
            base=prefixes[(image_id,bits)]
            cal_first=(i+j)%2==0
            if cal_first:
                cal=calibration(receiver,metrics,image,q)
            record,allcodes,candidates,packets,selected,recon=evaluate(receiver,metrics,image,q,bits)
            if not cal_first:
                cal=calibration(receiver,metrics,image,q)
            if allcodes!=prior_codes:
                raise ValueError(f'Source token array differs from previous run: {image_id} at {bits}')
            audit_prefix(base,candidates,packets,cal)
            save_atomic(directory/'source_codes.u16be',allcodes)
            p=directory/f'{bits}.bin'
            save_atomic(p,selected)
            save_atomic(directory/f'{bits}.candidate_packets.bin',b''.join(packets))
            save_json(directory/f'{bits}.candidates.json',candidates)
            Image.fromarray((recon[0].permute(1,2,0).cpu().numpy()*255).round().astype(np.uint8)).save(directory/f'{bits}.png')
            record.update(image_id=image_id,source_sha256=item['sha256'],packet_path=p.relative_to(args.output).as_posix(),
                          calibration_order='before' if cal_first else 'after',previous_prefix_loss=float(base['loss']),**cal[1])
            save_json(finished,record)
            rows.append(record)
            print(f"{i+1}/{len(items)} {image_id} {bits} {record['selected_id']} loss={record['loss']:.6f} tx={record['sender_s']:.3f}s rx={record['receiver_s']:.3f}s",flush=True)
            del recon
    temp=args.output/'endpoints.csv.part'
    with temp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    os.replace(temp,args.output/'endpoints.csv')
    print(f'Completed {len(rows)} measured image-rate endpoints.',flush=True)


if __name__=='__main__':
    main()
