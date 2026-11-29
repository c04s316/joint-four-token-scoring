"""Verify pinned checkpoints and run one synchronized official prefix smoke on a fixed test ramp."""
import hashlib
import importlib.metadata
import json
import time

import torch
from transformers import CLIPVisionModelWithProjection

from model_loader import ROOT, load_model
from fetch_weights import SOURCES


def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    checks = {}
    for key, (_, _, filename, size, digest) in SOURCES.items():
        path = ROOT / key / filename
        if path.stat().st_size != size or file_sha(path) != digest:
            raise ValueError(f"Invalid checkpoint: {filename}")
        checks[key] = digest
    packages = ["torch", "torchvision", "diffusers", "transformers", "lpips",
                "scikit-image", "pytorch-msssim", "hydra-core", "safetensors", "Pillow"]
    report = dict(checkpoint_sha256=checks, software={p: importlib.metadata.version(p) for p in packages},
                  hardware=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
                  input="deterministic RGB ramp, program verification only")
    model = load_model()
    clip = CLIPVisionModelWithProjection.from_pretrained(
        ROOT / "clip-vit-base-patch32", local_files_only=True,
    ).requires_grad_(False).eval().cuda()
    with torch.inference_mode():
        ramp = torch.linspace(-1, 1, 256, device="cuda")
        x, y = torch.meshgrid(ramp, ramp, indexing="xy")
        img = torch.stack([x, y, .5*(x+y)]).unsqueeze(0)
        torch.manual_seed(17)
        tokens = model.tokenize(img)[0]
        assert tokens.shape == (1, 256)
        def decode():
            return model.detokenize([tokens[:, :44]], timesteps=20, guidance_scale=7.5,
                                    perform_norm_guidance=True, verbose=False,
                                    generator=torch.Generator(device="cuda").manual_seed(17))
        result_one = decode()
        torch.cuda.synchronize()
        start = time.perf_counter()
        result_two = decode()
        torch.cuda.synchronize()
        report["smoke_warm_decode_s"] = time.perf_counter()-start
        assert torch.isfinite(result_two).all() and result_two.shape == (1, 3, 256, 256)
        report["repeat_max_abs_error"] = (result_one-result_two).abs().max().item()
        report["token_sha256"] = hashlib.sha256(tokens.cpu().numpy().tobytes()).hexdigest()
        out = clip(pixel_values=torch.zeros(1,3,224,224,device="cuda")).image_embeds
        assert out.shape == (1,512) and torch.isfinite(out).all()
        report["clip_embedding_dim"] = out.shape[-1]
    text = json.dumps(report, indent=2, ensure_ascii=False)
    (ROOT / "public_model_smoke.json").write_text(text+"\n", encoding="utf8")
    print(text)


if __name__ == "__main__":
    main()
