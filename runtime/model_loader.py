"""Load the pinned FlexTok ImageNet d12-d12 from the verified local snapshot."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "ml-flextok"))

from flextok.flextok_wrapper import FlexTokFromHub
from flextok.model.layers.attention import FlexAttention
from flextok.model.preprocessors.flex_seq_packing import BlockWiseSequencePacker
from safetensors.torch import load_file


def load_model(device="cuda"):
    folder = ROOT / "d12"
    config = json.loads((folder / "config.json").read_text(encoding="utf8"))
    model = FlexTokFromHub(config=config)
    model.load_state_dict(load_file(str(folder / "model.safetensors")), strict=True)
    use_sdpa(model)
    return model.requires_grad_(False).eval().to(device)


def use_sdpa(model):
    """Use upstream dense attention and its corresponding exact attention mask on Windows."""
    for module in model.modules():
        if isinstance(module, FlexAttention):
            module.use_flex_attention = False
        elif isinstance(module, BlockWiseSequencePacker):
            module.return_materialized_mask = True
