#!/usr/bin/env bash
# Download the three pretrained priors into ./checkpoints and verify them (sha256 of the files used in the paper).
#   image priors: FFHQ 256 DDPM (DPS / BlindDPS release), ImageNet 256 unconditional (guided-diffusion release)
#   kernel prior: 64x64 blur-kernel DDPM (BlindDPS release)
# The 10 demo images per dataset are included in ./data (no download needed).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p checkpoints

fetch_gdrive() {  # file id, output path
  [ -f "$2" ] || gdown "$1" -O "$2"
}
fetch_url() {     # url, output path
  [ -f "$2" ] || { curl -L --fail -o "$2.part" "$1" && mv "$2.part" "$2"; }
}

fetch_gdrive 1nAhgjU8C6DCkOLmWTuPIzA6PMNkNmE5Z checkpoints/ffhq256.pt              # 357 MB
fetch_gdrive 11Xn8tsisCCIrv3aFyitmj55Sc13Wwb8j checkpoints/kernel_checkpoint.pt    # 65 MB
fetch_url https://openaipublic.blob.core.windows.net/diffusion/jul-2021/256x256_diffusion_uncond.pt \
  checkpoints/imagenet256.pt                                                       # 2.1 GB

sha256sum -c <<'SUMS'
81d535743156ec6be34d8668e6920da94f0614074d7793a16c8fa9e306237faa  checkpoints/ffhq256.pt
a37c32fffd316cd494cf3f35b339936debdc1576dad13fe57c42399a5dbc78b1  checkpoints/imagenet256.pt
dac2f1cfe8ba38e5b0275eed0fab2f99a3e946050afe25153009451f81d894ad  checkpoints/kernel_checkpoint.pt
SUMS
