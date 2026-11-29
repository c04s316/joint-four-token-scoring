"""Record public model, software and numerical configuration fingerprints."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import torch


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def main(output):
    study=Path(__file__).resolve().parent
    support=study.parent
    rt=support/"runtime"
    models={str(p.relative_to(rt)).replace("\\","/"):digest(p) for p in (
        rt/"d12/config.json",rt/"d12/model.safetensors",rt/"clip-vit-base-patch32/config.json",
        rt/"clip-vit-base-patch32/preprocessor_config.json",rt/"clip-vit-base-patch32/pytorch_model.bin")}
    packages=["torch","torchvision","diffusers","transformers","lpips","pytorch-msssim","numpy","scikit-image","Pillow","matplotlib"]
    info=dict(weights=models,software={n:importlib.metadata.version(n) for n in packages},python=platform.python_version(),
              gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,
              float32_matmul_precision=torch.get_float32_matmul_precision(),
              matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
              cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
              cudnn_benchmark=torch.backends.cudnn.benchmark,deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
              image_batch=1,flow_steps=20,guidance=7.5,normalize_guidance=True)
    output.write_text(json.dumps(info,indent=2)+"\n",encoding="utf8")

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("output",type=Path)
    main(ap.parse_args().output)
