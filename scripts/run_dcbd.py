#!/usr/bin/env python3
"""Run DCBD on every setting of an observation bank and score the results.

    python scripts/run_dcbd.py --bank observations/demo --out results/demo [--cells ...] [--batch-size 10] [--png]

Outputs (``--out``):
    <cell>/img<lo>-<hi>.npz   restored images x (float16, [-1, 1]) and kernels k (float32, 64x64)
    <cell>/png/               (--png) measurement | restored | ground truth per image, and the estimated kernel
    rows.jsonl                one row per image: PSNR, SSIM, LPIPS, kernel MNC, sigma_y used, network calls, seconds

The sampler only receives y.  Ground truth is read afterwards for scoring.  Images are processed in batches of
``--batch-size`` from one setting (the paper uses 10); sigma_y is estimated once per batch (median over its images).
Existing outputs are skipped, so an interrupted run can be resumed.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from dcbd.metrics import image_metrics, kernel_mnc  # noqa: E402
from dcbd.pipeline import load_config, load_priors, restore, seed_of  # noqa: E402


def save_png(path, array):
    """Write a uint8 array as PNG."""
    from PIL import Image
    Image.fromarray(array).save(path)


def to_u8(x):
    """[-1, 1] CHW image -> uint8 HWC."""
    return ((x.clamp(-1, 1) * 0.5 + 0.5) * 255 + 0.5).to(torch.uint8).permute(1, 2, 0).cpu().numpy()


def kernel_u8(k):
    """Kernel [1, h, w] -> uint8 image scaled to its peak."""
    k = k[0].float()
    return (k / k.max().clamp_min(1e-12) * 255 + 0.5).to(torch.uint8).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--bank', required=True, help='observation bank folder (scripts/make_observations.py)')
    parser.add_argument('--out', required=True)
    parser.add_argument('--config', default=str(CODE / 'configs/dcbd.yaml'))
    parser.add_argument('--cells', nargs='+', help='only these settings (default: all in the bank)')
    parser.add_argument('--datasets', nargs='+', help='only these datasets (ffhq, imagenet)')
    parser.add_argument('--batch-size', type=int, default=10)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--png', action='store_true', help='also write PNGs of the measurement, result and kernel')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    cfg = load_config(args.config)
    bank, out_root = Path(args.bank), Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((bank / 'manifest.json').read_text())
    # settings to run, grouped by dataset so each prior is loaded once
    cells = [c for c in manifest['cells'] if (not args.cells or c in args.cells)
             and (not args.datasets or manifest['cells'][c]['dataset'] in args.datasets)]
    gpu = torch.cuda.get_device_name() if args.device.startswith('cuda') else 'cpu'
    print(f'{len(cells)} settings on {gpu}', flush=True)
    priors, rows_path = {}, out_root / 'rows.jsonl'
    for cid in sorted(cells, key=lambda c: manifest['cells'][c]['dataset']):
        meta = manifest['cells'][cid]
        dataset = meta['dataset']
        if dataset not in priors:
            priors.clear()
            torch.cuda.empty_cache()
            priors[dataset] = load_priors(cfg, dataset, args.device)
        prior_x, prior_k = priors[dataset]
        y_cell = np.load(bank / cid / 'y.npy', mmap_mode='r')
        gt = np.load(bank / cid / 'gt.npz')
        for lo in range(0, len(y_cell), args.batch_size):
            hi = min(lo + args.batch_size, len(y_cell))
            target = out_root / cid / f'img{lo:03d}-{hi:03d}.npz'
            if target.exists():   # resume
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            y = torch.from_numpy(np.ascontiguousarray(y_cell[lo:hi])).to(args.device)
            out, stats = restore(cfg, dataset, prior_x, prior_k, y, seed_of('sampler', args.seed, cid, lo),
                                 canvas=manifest['canvas'], origin=manifest['origin'])
            x16 = out['x'].half()   # outputs are stored in float16, as in the paper
            np.savez_compressed(target, x=x16.cpu().numpy(), k=out['k'].float().cpu().numpy())
            # score the saved (float16) images, as the paper's tables
            gt_x = torch.from_numpy(gt['x'][lo:hi]).to(args.device)
            gt_k = torch.from_numpy(gt['k']).to(args.device)
            im = image_metrics(x16.float().clamp(-1, 1), gt_x)
            mnc = kernel_mnc(out['k'].float(), gt_k)
            with rows_path.open('a') as stream:
                for i in range(hi - lo):
                    row = dict(cell=cid, dataset=dataset, kernel=meta['kernel_label'], family=meta['kernel']['family'],
                               noise=meta.get('noise', 'gaussian'), level=meta.get('scale', meta['sigma']),
                               index=lo + i, image=str(gt['names'][lo + i]), psnr=float(im['psnr'][i]),
                               ssim=float(im['ssim'][i]), lpips=float(im['lpips'][i]), kernel_mnc=float(mnc[i]),
                               batch=hi - lo, **stats)
                    stream.write(json.dumps(row) + '\n')
            if args.png:
                png = target.parent / 'png'
                png.mkdir(exist_ok=True)
                for i in range(hi - lo):
                    name = Path(str(gt['names'][lo + i])).stem
                    save_png(png / f'{lo + i:03d}_{name}.png', np.concatenate(
                        [to_u8(y[i]), to_u8(x16[i].float()), to_u8(gt_x[i])], axis=1))
                    save_png(png / f'{lo + i:03d}_{name}_kernel.png', kernel_u8(out['k'][i]))
            print(json.dumps(dict(cell=cid, images=[lo, hi], sigma_y=round(stats['sigma_y'], 4),
                                  image_nfe=stats['image_nfe'], sec=round(stats['seconds'], 1),
                                  psnr=round(float(im['psnr'].mean()), 2), ssim=round(float(im['ssim'].mean()), 3),
                                  lpips=round(float(im['lpips'].mean()), 4), mnc=round(float(mnc.mean()), 3))),
                  flush=True)


if __name__ == '__main__':
    main()
