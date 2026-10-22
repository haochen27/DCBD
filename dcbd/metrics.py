"""Evaluation (never imported by the sampler).

Image metrics follow the DAPS evaluator: piq PSNR / SSIM on [0, 1] and piq LPIPS-VGG with ``replace_pooling=True``.
Kernel metric: MNC, the maximum normalised cross-correlation over shifts between estimated and true kernel (the
BlindDPS / Kernel-Diff convention; blind deconvolution is identifiable only up to a translation).
"""

import torch

_LPIPS = None


def _lpips():
    """LPIPS-VGG network, built once."""
    global _LPIPS
    if _LPIPS is None:
        from piq import LPIPS
        _LPIPS = LPIPS(replace_pooling=True, reduction='none')
    return _LPIPS


def to01(x):
    """[-1, 1] -> [0, 1], clipped."""
    return (x * 0.5 + 0.5).clamp(0, 1)


def image_metrics(x, gt):
    """Per-item PSNR, SSIM and LPIPS for images in [-1, 1]."""
    from piq import psnr, ssim
    a, b = to01(x).float(), to01(gt).float()
    out = dict(psnr=psnr(a, b, data_range=1.0, reduction='none'),
               ssim=ssim(a, b, data_range=1.0, reduction='none'),
               lpips=_lpips().to(a.device)(a, b))
    return {key: value.detach().float().cpu() for key, value in out.items()}


def kernel_mnc(k, gt):
    """Per-item MNC for kernels [B, 1, h, w] on the same canvas (full linear cross-correlation via FFT)."""
    k, gt = k.double(), gt.double().expand_as(k)
    h, w = k.shape[-2:]
    shape = (2 * h, 2 * w)
    corr = torch.fft.irfft2(torch.fft.rfft2(k, s=shape) * torch.fft.rfft2(gt, s=shape).conj(), s=shape)
    norms = k.flatten(1).norm(dim=1) * gt.flatten(1).norm(dim=1)
    return (corr.flatten(1).max(1).values / norms).float().cpu()
