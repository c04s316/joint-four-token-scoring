"""Fixed four-term evaluation for single 256x256 RGB references and reconstructions."""

import numpy as np
import torch
import torch.nn.functional as F
from skimage.color import rgb2lab, deltaE_ciede2000
from pytorch_msssim import ms_ssim
import lpips
from transformers import CLIPVisionModelWithProjection


class FrozenMetrics:
    def __init__(self, clip_dir, device='cuda'):
        self.lpips = lpips.LPIPS(net='alex', version='0.1', verbose=False).eval().to(device)
        self.clip = CLIPVisionModelWithProjection.from_pretrained(clip_dir, local_files_only=True).eval().to(device)
        self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)

    def features(self, x):
        view = F.interpolate(x, size=(224, 224), mode='bicubic', align_corners=False, antialias=True).clamp(0, 1)
        return F.normalize(self.clip(pixel_values=(view - self.mean) / self.std).image_embeds, dim=-1)

    @staticmethod
    def lab(x):
        return rgb2lab(x[0].permute(1, 2, 0).cpu().numpy())

    def prepare(self, reference):
        ref = reference.float().clamp(0, 1)
        return ref, self.features(ref), self.lab(ref)

    def measure(self, prepared, image):
        reference, ref_clip, ref_lab = prepared
        y = image.float().clamp(0, 1)
        lp = self.lpips(reference * 2 - 1, y * 2 - 1).squeeze()
        structure = ms_ssim(reference, y, data_range=1, size_average=True)
        cosine = (ref_clip * self.features(y)).sum()
        psnr = -10 * (reference - y).square().mean().log10()
        lp, structure, cosine, psnr = map(float, torch.stack((lp, structure, cosine, psnr)).cpu())
        color = float(np.mean(deltaE_ciede2000(ref_lab, self.lab(y)), dtype=np.float64))
        loss = 0.35 * lp + 0.20 * (1 - structure) + 0.20 * color / 25 + 0.25 * (1 - cosine)
        return dict(loss=loss, psnr_db=psnr, lpips=lp, ms_ssim=structure, delta_e00=color, clip_cosine=cosine)
