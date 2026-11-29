"""CUDA-graph replay of the released one-image, one-step FlexTok decoder.

The upstream flow scheduler, Gaussian generator, guidance and VAE remain active.
Only the conditional and unconditional transformer invocations are captured.
"""

from functools import lru_cache
import time

import torch
from flextok.model.preprocessors import flex_seq_packing


class CapturedDecoder:
    def __init__(self, receiver):
        self.receiver = receiver
        self.model = receiver.model.decoder
        self.device = self.model.device
        self.quants_key = receiver.model.quants_write_key
        self.flow = receiver.model.pipeline
        self.dropout = receiver.dropout
        self.branches = {}
        self.register_ids = torch.arange(256, device=self.device)
        self.setup_seconds = {}
        torch.cuda.synchronize()
        start = time.perf_counter()
        self._prepare_constants()
        torch.cuda.synchronize()
        self.setup_seconds['constants'] = time.perf_counter() - start

    def _prepare_constants(self):
        # With the agreed seed, fixed grid and fixed flow schedule these values
        # have no dependence on the input RGB or selected register positions.
        embed = self.model.module_dict['dec_time_embedder']
        ticks = []
        with self.receiver.autocast():
            for k in range(1, 21):
                t = (k / 20) * torch.ones(1, device=self.device)
                ticks.append(embed({embed.timesteps_read_key: t})[embed.time_embedding_write_key])
        table = torch.cat(ticks, dim=0)
        # Each block's shift/scale/gate vectors depend on t alone. Preserve
        # the upstream B=1 GEMM shape when evaluating this small lookup table.
        trunk = self.model.module_dict['dec_transformer']
        modulation_tables = []
        with self.receiver.autocast():
            for block in trunk.blocks:
                modulation_tables.append(torch.cat([block.adaLN_modulation(e) for e in ticks], dim=0))
        for block, values in zip(trunk.blocks, modulation_tables):
            def modulation(embedding, values=values):
                return values.index_select(0, self.current_tick)
            block.adaLN_modulation.forward = modulation
        def lookup(data):
            idx = (20 * data[embed.timesteps_read_key]).round().long() - 1
            self.current_tick = idx
            data[embed.time_embedding_write_key] = table.index_select(0, idx)
            return data
        embed.forward = lookup
        flex_seq_packing.create_mask = lru_cache(maxsize=16)(flex_seq_packing.create_mask)

        @lru_cache(maxsize=16)
        def repeat_indices(sizes, device):
            repetitions = torch.tensor(sizes, device=device)
            return torch.arange(len(sizes), device=device).repeat_interleave(repetitions, output_size=sum(sizes))

        def expand(embedding, packed_shapes_list):
            sizes = tuple(shape.numel() for shapes in packed_shapes_list for shape in shapes)
            width = embedding.shape[-1] // len(packed_shapes_list[0])
            idx = repeat_indices(sizes, embedding.device)
            return embedding.reshape(-1, width).index_select(0, idx).unsqueeze(0)
        flex_seq_packing.expand_emb_per_subseq = expand

    def build(self, data, unconditional):
        torch.cuda.synchronize()
        start = time.perf_counter()
        xkey, tkey = self.flow.noised_images_read_key, self.flow.timesteps_read_key
        latent = torch.empty_like(data[xkey][0])
        timestep = torch.empty_like(data[tkey])
        embedding = torch.empty_like(data[self.quants_key][0])
        known = torch.empty(256, dtype=torch.bool, device=self.device)
        latent.copy_(data[xkey][0])
        timestep.copy_(data[tkey])
        embedding.copy_(data[self.quants_key][0])
        known.fill_(True)
        def run():
            state = {xkey: [latent], tkey: timestep, self.quants_key: [embedding], self.dropout.eval_keep_k_read_key: [256]}
            if unconditional:
                state['eval_dropout_mask'] = [True]
            return self.model(state)[self.flow.reconst_write_key][0]
        old_mask = self.receiver.known
        self.receiver.known = known
        try:
            warm = torch.cuda.Stream()
            warm.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(warm):
                for _ in range(2):
                    run()
            torch.cuda.current_stream().wait_stream(warm)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = run()
        finally:
            self.receiver.known = old_mask
        torch.cuda.synchronize()
        self.setup_seconds['unconditional_graph' if unconditional else 'conditional_graph'] = time.perf_counter() - start
        return graph, output, latent, timestep, embedding, known

    def __call__(self, data):
        unconditional = data.get('eval_dropout_mask', [False])[0]
        if unconditional not in self.branches:
            self.branches[unconditional] = self.build(data, unconditional)
        graph, output, latent, timestep, embedding, mask = self.branches[unconditional]
        latent.copy_(data[self.flow.noised_images_read_key][0])
        timestep.copy_(data[self.flow.timesteps_read_key])
        embedding.copy_(data[self.quants_key][0])
        known = self.receiver.known
        if known is None:
            known = self.register_ids < data[self.dropout.eval_keep_k_read_key][0]
        mask.copy_(known)
        graph.replay()
        data[self.flow.reconst_write_key] = [output]
        return data
