"""DCBD end to end (Algorithm 1), built from ``configs/dcbd.yaml``.

Joint estimation: image and kernel on independent schedules (kernel restart at 70%), stopped at the freeze event,
which returns the kernel k-hat and the clean image x0-tilde.  Fixed-kernel image refinement: x0-tilde re-noised to
sigma_r, then the image schedule descends again with k-hat fixed and the exact update (Eq. (5)) at every level.
"""

import hashlib
from pathlib import Path

import torch
import yaml

from .ops import ConvProblem, KernelDecoder, estimate_sigma_y
from .sampler import DecoupledAnnealing
from .schedule import MergedSchedules, Schedule
from .updates import CleanUpdates

CODE_ROOT = Path(__file__).resolve().parents[1]


def load_config(path=CODE_ROOT / 'configs/dcbd.yaml'):
    """The sampler configuration (default: configs/dcbd.yaml)."""
    return yaml.safe_load(Path(path).read_text())


def seed_of(*parts):
    """Deterministic 32-bit seed from a tuple of labels."""
    return int.from_bytes(hashlib.sha256('|'.join(map(str, parts)).encode()).digest()[:4], 'little')


def load_priors(cfg, dataset, device='cuda'):
    """(image prior D_x, kernel prior D_k) for ``dataset`` ('ffhq' or 'imagenet')."""
    from model import load_prior
    return (load_prior(CODE_ROOT / cfg['priors'][dataset], device, fp16=cfg.get('image_fp16', False)),
            load_prior(CODE_ROOT / cfg['priors']['kernel'], device))


def build_stage(cfg, stage, dataset, sigma_y):
    """The event loop of one stage ('joint' or 'refine') for one image prior; noise-dependent settings use sigma_y."""
    def pick(value):   # {ffhq: a, imagenet: b} -> the dataset's value
        return value[dataset] if isinstance(value, dict) else value

    stage_cfg, sched, ref = cfg[stage], cfg['schedule'], cfg['reference']
    image = Schedule(num_levels=pick(stage_cfg['levels_x']),
                     sigma_max=stage_cfg['sigma_r'] if stage == 'refine' else stage_cfg['sigma_max_x'],
                     sigma_min=sched['image']['sigma_min'])
    kc = sched['kernel']
    kernel = Schedule(num_levels=kc['levels'], sigma_max=kc['sigma_max'], sigma_min=kc['sigma_min'],
                      restart_at=kc['restart_at'], restart_sigma=kc['restart_sigma'],
                      restart_levels=kc['restart_levels'])
    upd = dict(cfg['updates'])
    upd.update({key: stage_cfg[key] for key in ('curvature_iters', 'image_noise') if key in stage_cfg})
    # joint-estimation image step budget grows with sigma_y: image_steps sigma_y / ref_sigma, in [image_steps, max]
    ref_sigma, steps_max = upd.pop('image_steps_ref_sigma'), upd.pop('image_steps_max')
    upd['image_steps'] = int(min(max(round(upd['image_steps'] * sigma_y / ref_sigma), upd['image_steps']), steps_max))
    updates = CleanUpdates(sigma_y=sigma_y, **upd)
    freeze = cfg['freeze']
    renoise = 'white' if sigma_y >= cfg['matched_renoise_below'] - 1e-12 else 'matched'
    return DecoupledAnnealing(MergedSchedules(image, kernel), updates, sigma_bar_x=pick(stage_cfg['sigma_bar']),
                              ode_solver_x=ref['solver_x'], ode_solver_k=ref['solver_k'],
                              ode_sigma_min=ref['sigma_min'],
                              recenter=cfg['recenter'], freeze_floor=freeze['floor'], freeze_rel=freeze['rel'],
                              freeze_after_restart=freeze['after_restart'], renoise_x=renoise)


def make_problem(cfg, y, canvas=64, origin=(32, 32)):
    """Measurement model for y: circular convolution with a kernel on a canvas x canvas grid, origin ``origin``."""
    decoder = KernelDecoder(canvas, None, y.device, deadzone=cfg['deadzone'])
    return ConvProblem(tuple(y.shape[1:]), decoder, tuple(origin))


def noise_level(cfg, y):
    """sigma_y used by the sampler: the config's value, or (``sigma_y: estimate``) the batch median of Eq. (1)."""
    if cfg['sigma_y'] == 'estimate':
        return float(estimate_sigma_y(y).median())
    return float(cfg['sigma_y'])


def handoff_kernel(k):
    """k-hat as the refinement receives it: float32, nonnegative, unit sum (a non-finite kernel becomes a delta)."""
    k = k.float().double()
    ok = torch.isfinite(k).flatten(1).all(1)
    h, w = k.shape[-2:]
    k = torch.where(ok[:, None, None, None], k.nan_to_num(0).clamp_min(0), torch.zeros_like(k))
    k[~ok, :, h // 2, w // 2] = 1.0
    return (k / k.sum(dim=(-2, -1), keepdim=True)).float()


def restore(cfg, dataset, prior_x, prior_k, y, seed, sigma_y=None, canvas=64, origin=(32, 32)):
    """Algorithm 1 on a batch y [B, 3, H, W] in [-1, 1].  Returns (dict(x=restored images, k=kernels k-hat), stats)."""
    sigma_y = noise_level(cfg, y) if sigma_y is None else sigma_y
    problem = make_problem(cfg, y, canvas, origin)
    joint, refine = build_stage(cfg, 'joint', dataset, sigma_y), build_stage(cfg, 'refine', dataset, sigma_y)
    torch.manual_seed(seed)
    est = joint.run(prior_x, prior_k, problem, y, stop_at_freeze=True)        # joint estimation
    k_hat = handoff_kernel(est['k'])
    torch.manual_seed(seed)   # the refinement is seeded like a separate run
    sigma_r = refine.schedules.events[0].sigma_x
    start = (est['x'] + sigma_r * torch.randn_like(est['x']),   # x_t = x0-tilde + sigma_r eps
             torch.zeros(y.shape[0], *prior_k.get_in_shape(), device=y.device))
    out = refine.run(prior_x, prior_k, problem, y, start=start, fixed_kernel=k_hat)   # fixed-kernel image refinement
    a, b = joint.stats, refine.stats
    stats = dict(sigma_y=sigma_y, image_nfe=a['image_nfe'] + b['image_nfe'],
                 kernel_nfe=a['kernel_nfe'] + b['kernel_nfe'],
                 joint_image_nfe=a['image_nfe'], refine_image_nfe=b['image_nfe'], freeze_event=a['freeze_event'],
                 seconds=a['seconds'] + b['seconds'])
    return dict(x=out['x'], k=out['k']), stats
