#!/usr/bin/env python3
"""Write a bank of blind-deconvolution measurements from a config in configs/obs.

    python scripts/make_observations.py --config configs/obs/demo.yaml [--out observations]

For each (dataset, kernel, noise level, measurement seed) setting ("cell") this writes

    <out>/<name>/<cell>/y.npy      measurement [B, 3, 256, 256] in [-1, 1] image units
    <out>/<name>/<cell>/gt.npz     clean images, true 64x64 kernel and image names (used for scoring only)
    <out>/<name>/manifest.json     settings

Gaussian noise: y = k (*) x + sigma_y n (circular convolution, kernel origin (32, 32) on the 64x64 canvas), cell
``<dataset>__<kernel>__n<sigma_y>__m<seed>``.  Poisson noise (``noise_model: poisson``): counts
c ~ Poisson(s (k (*) x + 1) / 2), y = 2 c / s - 1, cell ``<dataset>__<kernel>__p<s>__m<seed>``; the manifest's
``sigma`` is then the white-noise-equivalent std of y (for reference; the sampler estimates sigma_y from y).
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as transforms
import yaml
from PIL import Image

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from dcbd.kernels import kernel_label, make_kernel  # noqa: E402
from dcbd.ops import convolve  # noqa: E402

EXTENSIONS = ['*.jpg', '*.JPG', '*.jpeg', '*.JPEG', '*.png', '*.PNG']


def seed_of(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], 'little')


def load_images(root, resolution=256):
    """Images of a folder in sorted order as [N, 3, res, res] in [-1, 1] (resize + centre crop)."""
    files = sorted(f for ext in EXTENSIONS for f in Path(root).rglob(ext))
    trans = transforms.Compose([transforms.ToTensor(), transforms.Resize(resolution),
                                transforms.CenterCrop(resolution)])
    images = []
    for f in files:
        img = trans(Image.open(f)) * 2 - 1
        images.append(torch.cat([img] * 3, dim=0) if img.shape[0] == 1 else img)
    return torch.stack(images).double(), [f.name for f in files]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', required=True)
    parser.add_argument('--out', default=str(CODE / 'observations'))
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    root = Path(args.out) / cfg['name']
    poisson = cfg.get('noise_model', 'gaussian') == 'poisson'
    levels = cfg['scales'] if poisson else cfg['noise']
    root.mkdir(parents=True, exist_ok=True)
    manifest = dict(name=cfg['name'], boundary='circular', origin=cfg['origin'], canvas=cfg['canvas'], cells={})
    for dataset, dcfg in cfg['datasets'].items():
        images, names = load_images(CODE / dcfg['root'])
        for spec in dcfg['kernels']:
            kernel = make_kernel(spec, cfg['canvas'])
            clean = convolve(images, kernel.double(), tuple(cfg['origin']))
            for level in levels:
                for mseed in cfg['measurement_seeds']:
                    cell = f'{dataset}__{kernel_label(spec)}__{"p" if poisson else "n"}{level:g}__m{mseed}'
                    gen = torch.Generator().manual_seed(seed_of(cell))
                    extra = {}
                    if poisson:
                        counts = torch.poisson(level * ((clean + 1) / 2).clamp_min(0), generator=gen)
                        y64 = 2 * counts / level - 1
                        sigma = float((2 * (y64 + 1).flatten(1).mean(1) / level).mean().sqrt())
                        y = y64.float().numpy()
                        extra = dict(noise='poisson', scale=level)
                    else:
                        sigma = level
                        noise = torch.randn(clean.shape, generator=gen, dtype=torch.float64)
                        y = (clean + sigma * noise).float().numpy()
                    out = root / cell
                    out.mkdir(exist_ok=True)
                    np.save(out / 'y.npy', y)
                    np.savez(out / 'gt.npz', x=images.float().numpy(), k=kernel.numpy(), names=np.array(names))
                    manifest['cells'][cell] = dict(dataset=dataset, kernel=spec, kernel_label=kernel_label(spec),
                                                   sigma=sigma, measurement_seed=mseed, images=names, **extra)
                    print(cell, flush=True)
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=1))


if __name__ == '__main__':
    main()
