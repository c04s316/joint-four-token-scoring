"""Frozen external FlexTok evaluation with timed sender and packet-only receiver."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
from torchvision.transforms import functional as TF, InterpolationMode

from frozen_metrics import FrozenMetrics
from packet_format import serialize, deserialize


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'runtime'))
from model_loader import load_model

SEED = 17
SUBSET_BITS = {40: 896, 52: 1088, 64: 1280}
PREFIX_TOKENS = {896: 44, 1088: 56, 1280: 68}
POLICIES = ('Joint8', 'Additive8', 'Prefix')


def timer():
    torch.cuda.synchronize()
    return time.perf_counter()


def peak():
    return torch.cuda.max_memory_allocated() / 2**20


def rgb_tensor(image):
    crop = TF.center_crop(TF.resize(image, 256, interpolation=InterpolationMode.BICUBIC), [256, 256])
    return TF.to_tensor(crop).unsqueeze(0).cuda()


class Receiver:
    def __init__(self, model, precision):
        self.model = model
        self.precision = precision
        self.dropout = model.decoder.module_dict['dec_nested_dropout']
        self.known = None
        self.handle = self.dropout.register_forward_hook(self._mask_unknown)

    def encoding(self, reference):
        torch.manual_seed(SEED)
        with self.autocast():
            tokens = self.model.tokenize(reference * 2 - 1)[0][0]
        if tuple(tokens.shape) != (256,):
            raise ValueError('Expected 256 source codes')
        return tokens

    def autocast(self):
        dtype = torch.float16 if self.precision == 'fp16' else torch.bfloat16
        return torch.autocast('cuda', dtype=dtype, enabled=self.precision != 'fp32')

    def _mask_unknown(self, module, args, output):
        if self.known is not None:
            # This module follows register projection/positional embedding. The
            # official unconditional override runs next and remains unmodified.
            conditioned = output[module.read_write_key][0]
            output[module.read_write_key][0] = torch.where(
                self.known[None, :, None], conditioned, module.dropout_mask_token.to(conditioned.dtype))
        return output

    def image(self, codes, positions, prefix=False):
        ids = torch.as_tensor(positions, device=codes.device, dtype=torch.long)
        # Both sender and receiver pass only known values into detokenize.
        if prefix:
            seq = codes.index_select(0, ids)
        else:
            self.known = torch.zeros(256, dtype=torch.bool, device=codes.device)
            self.known[ids] = True
            seq = torch.zeros_like(codes)
            seq[ids] = codes[ids]
        try:
            generator = torch.Generator(device=codes.device).manual_seed(SEED)
            with self.autocast():
                y = self.model.detokenize([seq.unsqueeze(0)], timesteps=20, guidance_scale=7.5,
                                          perform_norm_guidance=True, generator=generator, verbose=False)
            return (y.float() / 2 + 0.5).clamp(0, 1)
        finally:
            self.known = None

    def packet_image(self, blob):
        pos, values, prefix = deserialize(blob)
        codes = torch.zeros(256, dtype=torch.long, device='cuda')
        codes[pos] = torch.tensor(values, dtype=torch.long, device='cuda')
        return self.image(codes, pos, prefix)


def positions(groups):
    return [4 * g + k for g in sorted(groups) for k in range(4)]


def scoring_step(receiver, codes, metrics, prepared, groups, rng, policy):
    unused = sorted(set(range(64)).difference(groups))
    candidates = [unused[0], *rng.permutation(unused[1:])[:7].tolist()]
    known = positions(groups)
    def loss_after(extra):
        return metrics.measure(prepared, receiver.image(codes, sorted(known + extra)))['loss']
    current = loss_after([])
    scores = []
    for g in candidates:
        if policy == 'Joint8':
            scores.append(current - loss_after(positions([g])))
        else:
            scores.append(sum(current - loss_after([i]) for i in positions([g])))
    choice = candidates[int(np.argmax(scores))]
    return choice, dict(pool=candidates, scores=scores, selected=choice, current_loss=current)


def save_atomic(path, data):
    temp = path.with_suffix(path.suffix + '.part')
    temp.write_bytes(data)
    os.replace(temp, path)


def evaluate_policy(receiver, metrics, image, item, policy, dest, trace_steps):
    idir = dest / item['image_id'] / policy
    idir.mkdir(parents=True, exist_ok=True)
    completed = idir / 'results.json'
    if completed.exists():
        rows = json.loads(completed.read_text())
        if len(rows) == 3 and all((dest / row['packet_path']).stat().st_size * 8 == row['target_bits'] for row in rows):
            return
        raise ValueError(f'Invalid completed policy: {completed}')
    torch.cuda.reset_peak_memory_stats()
    start = timer()
    ref = rgb_tensor(image)
    codes = receiver.encoding(ref)
    prepared = None if policy == 'Prefix' else metrics.prepare(ref)
    groups, rng = {0, 1}, np.random.default_rng(SEED)
    sender_time, sender_peak = timer() - start, peak()
    # This all-register hash is an offline check of equal source tokens.
    all_code_bytes = codes.cpu().numpy().astype('>u2').tobytes()
    code_hash = hashlib.sha256(all_code_bytes).hexdigest()
    token_file = idir.parent / 'source_codes.u16be'
    if token_file.exists():
        if token_file.read_bytes() != all_code_bytes:
            raise ValueError('Source encoding changed between policies')
    else:
        save_atomic(token_file, all_code_bytes)
    traces, outputs = [], []
    for token_count, bits in SUBSET_BITS.items():
        if policy == 'Prefix':
            live = list(range(PREFIX_TOKENS[bits]))
        else:
            while 4 * len(groups) < token_count:
                torch.cuda.reset_peak_memory_stats()
                t = timer()
                selected, tr = scoring_step(receiver, codes, metrics, prepared, groups, rng, policy)
                groups.add(selected)
                dt = timer() - t
                sender_time += dt
                sender_peak = max(sender_peak, peak())
                tr['step_seconds'] = dt
                traces.append(tr)
                if trace_steps:
                    print(f"{item['image_id']} {policy} step {len(traces)} {dt:.3f} s", flush=True)
            live = positions(groups)
        # A packet for the measured endpoint is serialized exactly once. Work
        # measuring/replaying earlier endpoints is outside the continued timer.
        torch.cuda.reset_peak_memory_stats()
        t = timer()
        transmitted = codes[live].cpu().tolist()
        blob = serialize(dict(zip(live, transmitted)), live, policy == 'Prefix')
        tx = sender_time + (timer() - t)
        if len(blob) * 8 != bits:
            raise ValueError(f'{policy} at {bits}: {len(blob) * 8} actual bits')
        tx_peak = max(sender_peak, peak())
        torch.cuda.reset_peak_memory_stats()
        t = timer()
        recon = receiver.packet_image(blob)
        rx = timer() - t
        rx_peak = peak()
        # Reference feature extraction for prefix evaluation is offline.
        eval_ref = prepared if prepared is not None else metrics.prepare(ref)
        measures = metrics.measure(eval_ref, recon)
        if not np.isfinite(list(measures.values())).all():
            raise ValueError(f'Non-finite evaluation: {measures}')
        packet = idir / f'{bits}.bin'
        save_atomic(packet, blob)
        png = idir / f'{bits}.png'
        Image.fromarray((recon[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)).save(png)
        outputs.append(dict(image_id=item['image_id'], source_sha256=item['sha256'], policy=policy,
                            target_bits=bits, packet_bytes=len(blob), packet_path=packet.relative_to(dest).as_posix(),
                            packet_sha256=hashlib.sha256(blob).hexdigest(), codes_sha256=code_hash,
                            selected_registers=len(live), scoring_calls=len(traces) * (9 if policy=='Joint8' else 33),
                            sender_s=tx, receiver_s=rx, sender_peak_mib=tx_peak, receiver_peak_mib=rx_peak, **measures))
        print(f"{item['image_id']} {policy} {bits} loss={measures['loss']:.6f} tx={tx:.3f}s rx={rx:.3f}s", flush=True)
        del eval_ref, recon
    save_atomic(idir / 'trace.json', json.dumps(traces, indent=2).encode())
    save_atomic(completed, json.dumps(outputs, indent=2).encode())


def warmup(receiver, metrics, image, use_graph):
    ref = rgb_tensor(image)
    codes = receiver.encoding(ref)
    prepared = metrics.prepare(ref)
    pos = list(range(44))
    t = timer()
    official = receiver.image(codes, pos, True)
    official_s = timer() - t
    explicit = receiver.image(codes, pos, False)
    diff = (official - explicit).abs().max().item()
    if diff > 1e-5:
        raise ValueError(f'Prefix/subset replay mismatch: {diff}')
    p = positions([0, 1, 5, 12, 23, 36, 41, 49, 54, 60])
    sparse = receiver.image(codes, p)
    blob = serialize(codes.cpu().numpy(), p, False)
    assert len(blob) == 112
    replay = receiver.packet_image(blob)
    replay_diff = (sparse - replay).abs().max().item()
    if replay_diff > 1e-5:
        raise ValueError(f'Sparse packet replay mismatch: {replay_diff}')
    facts = dict(eager_prefix_s=official_s, prefix_subset_max_abs=diff, sparse_replay_max_abs=replay_diff,
                 prefix_metrics=metrics.measure(prepared, official), gpu=torch.cuda.get_device_name(),
                 torch_version=torch.__version__, cuda_version=torch.version.cuda, precision=receiver.precision)
    if use_graph:
        from capture_decoder import CapturedDecoder
        checks = {}
        for n, target_bits in SUBSET_BITS.items():
            prefix = list(range(PREFIX_TOKENS[target_bits]))
            subset = positions(np.random.default_rng(SEED + n).choice(64, n // 4, replace=False))
            checks[f'prefix_{target_bits}'] = (prefix, True, receiver.image(codes, prefix, True))
            checks[f'subset_{target_bits}'] = (subset, False, receiver.image(codes, subset, False))
        pool = [2, *np.random.default_rng(SEED).permutation(np.arange(3,64))[:7].tolist()]
        for g in pool:
            candidate = positions([0,1,g])
            checks[f'candidate_{g}'] = (candidate, False, receiver.image(codes, candidate, False))
        eager_losses = [metrics.measure(prepared,checks[f'candidate_{g}'][2])['loss'] for g in pool]
        graph = CapturedDecoder(receiver)
        receiver.model.pipeline.model = graph
        maxdiffs, graph_losses = {}, []
        for label, (registers, prefix, before) in checks.items():
            after = receiver.image(codes, registers, prefix)
            maxdiffs[label] = (before - after).abs().max().item()
            if label.startswith('candidate_'):
                graph_losses.append(metrics.measure(prepared, after)['loss'])
        if max(maxdiffs.values()) > 1e-5 or np.argmin(eager_losses) != np.argmin(graph_losses):
            raise ValueError('Graph equivalence failed: '+json.dumps(dict(pixel_errors=maxdiffs, eager=eager_losses, graph=graph_losses)))
        t = timer()
        receiver.image(codes, pos, True)
        graph_s = timer() - t
        facts['graph_validation'] = dict(pixel_tolerance=1e-5, rgb_max_abs=maxdiffs, pool=pool, eager_losses=eager_losses,
                                        graph_losses=graph_losses, eager_group=pool[int(np.argmin(eager_losses))],
                                        graph_group=pool[int(np.argmin(graph_losses))], setup_seconds=graph.setup_seconds,
                                        steady_prefix_s=graph_s)
    return facts


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--clip-dir', type=Path, default=HERE / 'runtime' / 'clip-vit-base-patch32')
    parser.add_argument('--precision', choices=['fp32','bf16','fp16'], default='bf16')
    parser.add_argument('--policies', nargs='+', choices=POLICIES, default=list(POLICIES))
    parser.add_argument('--smoke-only', action='store_true')
    parser.add_argument('--cuda-graph', action='store_true', help='Validate and enable fixed-shape, one-candidate CUDA graph replay')
    parser.add_argument('--warm-image', type=Path, help='Optional warm-up image, separate from the evaluation images')
    parser.add_argument('--trace-steps', action='store_true')
    args = parser.parse_args()
    with args.manifest.open(encoding='utf-8-sig', newline='') as f:
        items = list(csv.DictReader(f))
    args.output.mkdir(parents=True, exist_ok=True)
    sources = ('evaluate_flextok.py', 'frozen_metrics.py', 'packet_format.py', 'capture_decoder.py', 'runtime/model_loader.py')
    specification = dict(
        scripts={s:hashlib.sha256((HERE/s).read_bytes()).hexdigest() for s in sources},
        manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        precision=args.precision, cuda_graph=args.cuda_graph, seed=SEED,
        hardware=torch.cuda.get_device_name(), cuda=torch.version.cuda,
        software={n:importlib.metadata.version(n) for n in ('torch','torchvision','transformers','diffusers','lpips',
                                                            'pytorch-msssim','numpy','scikit-image','Pillow')})
    spec_file = args.output / 'frozen_run.json'
    if spec_file.exists() and json.loads(spec_file.read_text()) != specification:
        raise ValueError('Run directory contains a different source manifest, runtime, or implementation')
    save_atomic(spec_file, json.dumps(specification, indent=2).encode())
    torch.set_num_threads(4)
    t = timer()
    receiver = Receiver(load_model(), args.precision)
    model_load_s = timer() - t
    t = timer()
    metrics = FrozenMetrics(args.clip_dir)
    metric_load_s = timer() - t
    def read(item):
        path = args.manifest.parent / item['relative_path']
        if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            raise ValueError(f'Source checksum mismatch: {path}')
        with Image.open(path) as src:
            return src.convert('RGB')
    if args.warm_image:
        with Image.open(args.warm_image) as fixture:
            warm_image = fixture.convert('RGB')
        warm_id = args.warm_image.name
    else:
        warm_image, warm_id = read(items[0]), items[0]['image_id']
    facts = warmup(receiver, metrics, warm_image, args.cuda_graph)
    facts.update(flow_steps=20, guidance_scale=7.5, norm_guidance=True, seed=SEED,
                 proposal_rng='numpy.default_rng(17) per image/policy', image_batch=1,
                 manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(), warmup_image=warm_id,
                 model_load_s=model_load_s, metric_load_s=metric_load_s)
    print(json.dumps(facts), flush=True)
    save_atomic(args.output/'warmup.json', json.dumps(facts, indent=2).encode())
    if args.smoke_only:
        return
    for i, item in enumerate(items):
        image = read(item)
        order = args.policies[i % len(args.policies):] + args.policies[:i % len(args.policies)]
        for policy in order:
            evaluate_policy(receiver, metrics, image, item, policy, args.output, args.trace_steps)
        print(f'{i+1}/{len(items)} images processed', flush=True)
    rows = []
    for item in items:
        current = []
        for policy in args.policies:
            current.extend(json.loads((args.output/item['image_id']/policy/'results.json').read_text()))
        if len({r['codes_sha256'] for r in current}) != 1:
            raise ValueError(f"Policies encoded different source tokens for {item['image_id']}")
        rows.extend(current)
    csv_tmp = args.output/'endpoints.csv.part'
    with csv_tmp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(csv_tmp, args.output/'endpoints.csv')


if __name__ == '__main__':
    main()
