"""DCBD: Dual-DeCoupled Blind Deconvolution.

Start reading at ``pipeline.restore`` (Algorithm 1).

Modules
-------
schedule   image and kernel noise schedules, kernel restart, merged events (Sec. 3.2)
updates    closed-form clean updates: collapsed kernel update, image update (Sec. 3.3)
graph      speed-up only: CUDA-graph replay of the kernel Langevin steps
sampler    event loop: references, clean update, gauge, kernel freezing, re-noising (Secs. 3.2-3.4)
pipeline   Algorithm 1: joint estimation + fixed-kernel image refinement, from configs/dcbd.yaml
ops        measurement model, kernel decoder D(v), Fourier terms of Eqs. (4)-(5), noise level Eq. (1)
kernels    Gaussian, linear-motion and camera-shake kernel bank (Sec. 4.1)
metrics    PSNR, SSIM, LPIPS and kernel MNC (evaluation only)
"""
