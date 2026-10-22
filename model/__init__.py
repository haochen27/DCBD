"""Pixel-space DDPM priors (guided-diffusion U-Net with EDM's VP preconditioning), adapted from DAPS (MIT licence).

``load_prior(path, device, fp16)`` builds a prior from a YAML file in ``configs/model``.  A prior exposes
``tweedie(x, sigma)`` (the denoiser E[x0 | x_sigma]), ``score(x, sigma)`` and ``get_in_shape()``.
"""

import torch
import torch.nn as nn
import yaml

from .ddpm.unet import create_model
from .precond import VPPrecond


class DDPM(nn.Module):
    def __init__(self, model_config, device='cuda', requires_grad=False):
        super().__init__()
        self.model = VPPrecond(model=create_model(**model_config), learn_sigma=model_config['learn_sigma'],
                               conditional=model_config['class_cond']).to(device)
        self.model.eval()
        self.model.requires_grad_(requires_grad)
        self.image_size = model_config['image_size']
        self.in_channels = 1 if model_config.get('grayscale', False) else 3

    def tweedie(self, x, sigma):
        return self.model(x, torch.as_tensor(sigma).to(x.device))

    def score(self, x, sigma):
        return (self.tweedie(x, sigma) - x) / sigma ** 2

    def get_in_shape(self):
        return (self.in_channels, self.image_size, self.image_size)


def load_prior(path, device='cuda', fp16=False, root=None):
    """Prior from a model YAML; ``model_path`` is resolved against ``root`` (default: the YAML's code root).

    ``fp16``: guided-diffusion half-precision inference (U-Net torso in float16; input, output, norms and embeddings
    in float32), as used for the image priors in the paper.
    """
    from pathlib import Path
    path = Path(path)
    spec = yaml.safe_load(path.read_text())
    cfg = dict(spec['model_config'])
    root = Path(root) if root is not None else path.resolve().parents[2]
    cfg['model_path'] = str(root / cfg['model_path'])
    model = DDPM(cfg, device=device)
    if fp16:
        unet = model.model.model
        unet.convert_to_fp16()
        unet.dtype = torch.float16
    return model
