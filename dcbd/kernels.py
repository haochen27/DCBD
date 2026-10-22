"""Deterministic blur-kernel bank on a fixed canvas (default 64x64, centre index 32).

gaussian     isotropic Gaussian on a centred odd ``size`` support
motion_line  uniform exposure along a centred segment of ``length`` px at ``angle`` degrees (0 = rightward,
             90 = downward), midpoint quadrature with bilinear deposition (exact sub-pixel weights)
trajectory   random camera-shake trajectory (``forward_operator/motionblur``, the generator used by DAPS / BlindDPS)
             with a fixed NumPy seed; ``size`` is its raster size
Every kernel is nonnegative with unit sum.
"""

import math

import numpy as np
import torch


def _embed(kernel, canvas):
    """Centre a size x size kernel on the canvas; returns a unit-sum float32 kernel [1, 1, canvas, canvas]."""
    size = kernel.shape[0]
    if size > canvas:
        raise ValueError('kernel larger than canvas')
    fixed = np.zeros((canvas, canvas), np.float64)
    offset = canvas // 2 - size // 2
    fixed[offset:offset + size, offset:offset + size] = kernel
    fixed = fixed.astype(np.float32)
    fixed /= fixed.sum()
    return torch.from_numpy(fixed)[None, None]


def gaussian(size, sigma):
    """Isotropic Gaussian of std ``sigma`` px on an odd size x size grid."""
    if size % 2 != 1 or sigma <= 0:
        raise ValueError('odd size and positive sigma required')
    yy, xx = np.mgrid[:size, :size].astype(np.float64) - size // 2
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    return kernel / kernel.sum()


def motion_line(size, length, angle):
    """Straight motion of ``length`` px at ``angle`` degrees, sampled densely and deposited bilinearly."""
    if size % 2 != 1 or not 0 < length <= size - 2:
        raise ValueError('odd size and 0 < length <= size - 2 required')
    count = max(256, math.ceil(32 * length))
    t = ((np.arange(count) + .5) / count - .5) * length
    theta = math.radians(angle)
    rows, cols = t * math.sin(theta) + size // 2, t * math.cos(theta) + size // 2
    kernel = np.zeros((size, size), np.float64)
    r0, c0 = np.floor(rows).astype(int), np.floor(cols).astype(int)
    for dr in (0, 1):
        for dc in (0, 1):
            weight = (1 - np.abs(rows - (r0 + dr))) * (1 - np.abs(cols - (c0 + dc)))
            np.add.at(kernel, (r0 + dr, c0 + dc), weight)
    return kernel / kernel.sum()


def trajectory(size, intensity, seed):
    """Camera-shake kernel of the given ``intensity`` (0 = straight, 1 = strongly non-linear); NumPy state restored."""
    from forward_operator.motionblur.motionblur import Kernel
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        kernel = np.asarray(Kernel(size=(size, size), intensity=intensity).kernelMatrix, np.float64)
    finally:
        np.random.set_state(state)
    return kernel / kernel.sum()


def make_kernel(spec, canvas=64):
    """Kernel [1, 1, canvas, canvas] from a spec dict, e.g. {family: gaussian, size: 61, sigma: 3.0}."""
    family = spec['family']
    if family == 'gaussian':
        kernel = gaussian(spec['size'], spec['sigma'])
    elif family == 'motion_line':
        kernel = motion_line(spec['size'], spec['length'], spec['angle'])
    elif family == 'trajectory':
        kernel = trajectory(spec.get('size', canvas), spec['intensity'], spec['seed'])
    else:
        raise ValueError(f'unknown kernel family {family}')
    return _embed(kernel, canvas)


def kernel_label(spec):
    """Short name of a kernel spec, used in setting (cell) names."""
    family = spec['family']
    if family == 'gaussian':
        return f"gauss_s{spec['size']}_w{spec['sigma']:g}"
    if family == 'motion_line':
        return f"line_s{spec['size']}_L{spec['length']:g}_a{spec['angle']:g}"
    return f"traj_s{spec.get('size', 64)}_i{spec['intensity']:g}_seed{spec['seed']}"
