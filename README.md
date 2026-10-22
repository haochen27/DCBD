# DCBD: Decoupled Annealing of Image and Kernel with Diffusion Priors for Blind Deconvolution

### 📝 Paper (coming soon)

![img](assets/demo.png)



## 🚀 Introduction

Diffusion models offer expressive priors for inverse problems, with distinct priors capturing complementary information
about the latent image and the blur kernel in blind deconvolution.  The two unknowns, however, become identifiable at
different noise levels.  We propose **Dual-DeCoupled Blind Deconvolution (DCBD)**, which lets the image and kernel
diffusion priors run on independent noise schedules while coordinating their updates through each other's current
estimates.

- **Joint estimation.**  The image and kernel are annealed on separate schedules; at every event the clean kernel is
  sampled from a collapsed posterior with the image integrated out in closed form, and the clean image takes a few
  gradient steps on the data term.  The kernel schedule restarts once fine image detail emerges, and the kernel is
  frozen once the data stop adding information about it.
- **Fixed-kernel image refinement.**  The image schedule restarts with the recovered kernel fixed and takes the exact
  Gaussian posterior-mean update at every level, with matched re-noising.

DCBD uses at most 100 image-network evaluations per image, needs no backpropagation through the networks, estimates
the noise level from the measurement, and restores Poisson measurements with the same sampler.



## 💻 Local Setup

### 1. Prepare the environment

- python 3.12
- PyTorch 2.11 with CUDA 13.0 (other recent versions should work)

```bash
# in the repository folder
conda create -n dcbd python=3.12
conda activate dcbd

# install PyTorch for your CUDA version first: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

### 2. Prepare the pretrained checkpoints

```bash
bash download.sh
```

The script downloads the three priors into `checkpoints/` (2.5 GB) and verifies their sha256.

<details>
  <summary><strong>Manual download</strong></summary>

| file | prior | source |
| --- | --- | --- |
| `checkpoints/ffhq256.pt` | FFHQ 256 image prior (`ffhq_10m.pt` of DPS / BlindDPS) | [BlindDPS checkpoints](https://drive.google.com/drive/folders/1K_CG24xePSGeSdTGmcPfOAliHdY-nUsC) |
| `checkpoints/kernel_checkpoint.pt` | 64x64 blur-kernel prior of BlindDPS | [BlindDPS checkpoints](https://drive.google.com/drive/folders/1K_CG24xePSGeSdTGmcPfOAliHdY-nUsC) |
| `checkpoints/imagenet256.pt` | ImageNet 256 unconditional image prior (guided-diffusion) | [256x256_diffusion_uncond.pt](https://openaipublic.blob.core.windows.net/diffusion/jul-2021/256x256_diffusion_uncond.pt) |

</details>

Ten demo images per dataset are included in `data/ffhq` and `data/imagenet` (images 0-9 of the 100-image benchmark).

### 3. Blind deconvolution with DCBD

Blur the demo images (one kernel per family: Gaussian, linear motion, camera shake; Gaussian noise with
sigma_y = 0.05), restore them and summarize the scores:

```bash
python scripts/make_observations.py --config configs/obs/demo.yaml
python scripts/run_dcbd.py --bank observations/demo --out results/demo --png
python scripts/summarize.py results/demo
```

`results/demo/<setting>/png/` shows measurement | DCBD | ground truth for every image and the estimated kernel.
Expected summary on one NVIDIA A10:

| dataset | images | LPIPS | SSIM | PSNR | kernel MNC | image-network calls | s / batch of 10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FFHQ | 30 | 0.1966 | 0.774 | 25.44 | 0.838 | 100 | 26 |
| ImageNet | 30 | 0.3876 | 0.542 | 21.76 | 0.806 | 98 | 79 |

Deblur your own images (resized and centre-cropped to 256x256; the noise level is estimated unless `--sigma-y` is
given on the [-1, 1] scale):

```bash
python scripts/deblur.py --prior ffhq --input face1.png face2.png --out results/mine
python scripts/deblur.py --prior imagenet --input photo.png --out results/mine --sigma-y 0.05
```

### 4. Benchmarking and reproduction

The paper's benchmark settings on the images in `data/`:

```bash
# Gaussian noise: FFHQ 9 kernels, ImageNet 3 kernels, sigma_y in {0.01, 0.05, 0.1, 0.2, 0.25, 0.5} (72 settings)
python scripts/make_observations.py --config configs/obs/gaussian.yaml
python scripts/run_dcbd.py --bank observations/gaussian --out results/gaussian
python scripts/summarize.py results/gaussian

# Poisson noise: same kernels, 10, 20, 40, 100 and 255 photons (60 settings)
python scripts/make_observations.py --config configs/obs/poisson.yaml
python scripts/run_dcbd.py --bank observations/poisson --out results/poisson
python scripts/summarize.py results/poisson
```

For the demo images these are exactly the paper's measurements (same noise seeds), and `run_dcbd.py` uses the paper's
sampler seeds and batches of 10, so the per-image results match the paper's up to GPU arithmetic (the image networks
run in float16).  `--datasets ffhq` or `--cells <setting> ...` runs a subset; reruns skip finished batches.  One batch
of 10 images takes 27 s / 2.2 GB on FFHQ and 80 s / 5.3 GB on ImageNet (NVIDIA A10).

The sampler configuration is `configs/dcbd.yaml`; every DCBD result in the paper uses it unchanged.

### 5. Tests

```bash
python -m pytest -q   # 16 tests, about 1 min on CPU, no checkpoints needed
```



## 🧭 Reading the code

Start at `restore` in `dcbd/pipeline.py`:

```
restore(y)                                         pipeline.py
  sigma_y <- Eq. (1)                               ops.estimate_sigma_y
  joint estimation                                 sampler.DecoupledAnnealing.run(stop_at_freeze=True)
    for each event of the merged schedules         schedule.MergedSchedules
      x0_hat, v0_hat <- Eq. (2) if advanced        DecoupledAnnealing.reference
      v0 <- Langevin on Eq. (4)                    updates.CleanUpdates.kernel_update
      x0 <- gradient steps given D(v0)             CleanUpdates.image_update(fixed=False)
      fix the gauge                                step 3 of DecoupledAnnealing.run
      if Eq. (7): k_hat, x0~ <- D(v0), x0; stop    step 4
      re-noise the advancing states                step 5
  fixed-kernel image refinement                    DecoupledAnnealing.run(fixed_kernel=k_hat)
    x_t <- x0~ + sigma_r eps                       pipeline.restore
    for each image level
      x0_hat <- D_x(x_t, sigma_x)                  DecoupledAnnealing.reference
      x0 <- M of Eq. (5)                           CleanUpdates.image_update(fixed=True)
      re-noise by Eq. (6)                          DecoupledAnnealing._renoise_image
  return x0, k_hat
```

| folder | content |
| --- | --- |
| `dcbd/` | the method: `schedule.py`, `updates.py`, `sampler.py`, `pipeline.py`, `ops.py`; `graph.py` (CUDA-graph speed-up); `kernels.py`, `metrics.py` |
| `configs/` | `dcbd.yaml` (sampler), `obs/` (benchmark settings), `model/` (priors) |
| `scripts/` | measurements, runs, summaries, deblurring your own images |
| `model/`, `cores/`, `forward_operator/` | U-Net and preconditioning, EDM schedule and ODE, camera-shake kernel generator |



## Acknowledgements

This code builds on [DAPS](https://github.com/zhangbingliang2019/DAPS) (decoupled annealing, model and schedule code),
uses the kernel prior and checkpoints of [BlindDPS](https://github.com/BlindDPS/blind-dps), the U-Net and ImageNet
model of [guided-diffusion](https://github.com/openai/guided-diffusion), the preconditioning of
[EDM](https://github.com/NVlabs/edm) and the camera-shake generator of
[motionblur](https://github.com/LeviBorodenko/motionblur).



## Citation

Coming soon.
