#!/usr/bin/env python3
"""Blind deblurring of your own images (no ground truth needed).

    python scripts/deblur.py --prior ffhq --input blurry.png [more.png ...] --out results/deblur [--sigma-y 0.05]

Each image is resized / centre-cropped to 256x256.  Writes <name>_dcbd.png (restored image) and <name>_kernel.png
(estimated kernel).  sigma_y is estimated by Eq. (1) unless ``--sigma-y`` is given (on the [-1, 1] scale).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from dcbd.pipeline import load_config, load_priors, restore, seed_of  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', nargs='+', required=True)
    parser.add_argument('--prior', choices=['ffhq', 'imagenet'], required=True, help='image prior (faces: ffhq)')
    parser.add_argument('--out', required=True)
    parser.add_argument('--sigma-y', type=float, help='noise std of y in [-1, 1] units (default: estimated)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--config', default=str(CODE / 'configs/dcbd.yaml'))
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    cfg = load_config(args.config)
    prior_x, prior_k = load_priors(cfg, args.prior, args.device)
    trans = transforms.Compose([transforms.ToTensor(), transforms.Resize(256), transforms.CenterCrop(256)])
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in map(Path, args.input):   # one image at a time (sigma_y per image)
        y = (trans(Image.open(path).convert('RGB')) * 2 - 1)[None].to(args.device)
        out, stats = restore(cfg, args.prior, prior_x, prior_k, y, seed_of('deblur', args.seed, path.name),
                             sigma_y=args.sigma_y)
        x = ((out['x'][0].clamp(-1, 1) * 0.5 + 0.5) * 255 + 0.5).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        k = out['k'][0, 0].float()
        Image.fromarray(x).save(out_dir / f'{path.stem}_dcbd.png')
        k_u8 = (k / k.max() * 255 + 0.5).to(torch.uint8).cpu().numpy()
        Image.fromarray(k_u8).save(out_dir / f'{path.stem}_kernel.png')
        np.save(out_dir / f'{path.stem}_kernel.npy', k.cpu().numpy())
        print(f"{path.name}: sigma_y {stats['sigma_y']:.4f}, {stats['image_nfe']} image-network calls, "
              f"{stats['seconds']:.1f} s", flush=True)


if __name__ == '__main__':
    main()
