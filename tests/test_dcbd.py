"""Unit tests for DCBD (CPU, no checkpoints needed): python -m pytest -q"""

import math

import pytest
import torch

from cores.scheduler import EDMScheduler
from dcbd.schedule import MergedSchedules, Schedule
from dcbd.kernels import make_kernel
from dcbd.ops import ConvProblem, KernelDecoder, convolve, estimate_sigma_y
from dcbd.pipeline import build_stage, load_config, restore
from dcbd.sampler import DecoupledAnnealing

torch.set_default_dtype(torch.float64)


def small_problem(canvas=8, size=16, support=None):
    decoder = KernelDecoder(canvas=canvas, support=support)
    return ConvProblem((3, size, size), decoder, origin=(canvas // 2, canvas // 2))


def random_state(problem, batch=2):
    c = problem.decoder.canvas
    return problem.decoder.project(torch.rand(batch, 1, c, c) * 2 - 1)


class GaussPrior(torch.nn.Module):
    """x ~ N(0, s^2 I): its exact denoiser stands in for a diffusion prior."""

    def __init__(self, shape, s=0.5):
        super().__init__()
        self.shape, self.s = shape, s

    def get_in_shape(self):
        return self.shape

    def tweedie(self, x, sigma):
        return x * self.s ** 2 / (self.s ** 2 + sigma ** 2)

    def score(self, x, sigma):
        return (self.tweedie(x, sigma) - x) / sigma ** 2


# ---------------------------------------------------------------------- forward model
def test_delta_kernel_is_identity_and_shift_convention():
    x = torch.randn(2, 3, 16, 16)
    k = torch.zeros(2, 1, 8, 8)
    k[:, :, 4, 4] = 1
    assert torch.allclose(convolve(x, k, (4, 4)), x, atol=1e-10)
    k2 = torch.zeros(1, 1, 8, 8)
    k2[..., 4, 5] = 1  # one pixel right of the origin => y[i, j] = x[i, j - 1]
    assert torch.allclose(convolve(x[:1], k2, (4, 4)), torch.roll(x[:1], 1, dims=-1), atol=1e-10)


def test_data_gradient_matches_autograd():
    problem = small_problem()
    x, y = torch.randn(2, 3, 16, 16), torch.randn(2, 3, 16, 16)
    k = problem.decoder.decode(random_state(problem))
    gx = problem.data_grad(x, problem.kfft(k), y, tau=0.3)
    with torch.enable_grad():
        xs = x.clone().requires_grad_()
        loss = (convolve(xs, k, problem.origin) - y).square().sum() / (2 * 0.3 ** 2)
        ref, = torch.autograd.grad(loss, xs)
    assert torch.allclose(gx, ref, atol=1e-8)


@pytest.mark.parametrize('deadzone', [0.0, 0.1])
def test_decoder_jvp_vjp_are_adjoint_and_constraints_hold(deadzone):
    dec = KernelDecoder(canvas=8, support=5, deadzone=deadzone)
    v = dec.project(torch.rand(3, 1, 8, 8) * 2 - 1)
    k, total = dec.decode(v, return_mass=True)
    assert torch.allclose(k.sum((-2, -1)), torch.ones(3, 1))
    assert (k >= 0).all() and (k * (1 - dec.mask)).abs().max() == 0
    du, gk = torch.randn_like(v), torch.randn_like(v)
    assert torch.allclose((dec.jvp(v, du, k, total) * gk).sum(), (du * dec.vjp(v, gk, k, total)).sum())
    assert torch.allclose(dec.decode(dec.encode(k)), k, atol=1e-12)


@pytest.mark.parametrize('family,params', [('gaussian', dict(size=31, sigma=2.0)),
                                           ('motion_line', dict(size=31, length=15.0, angle=30.0)),
                                           ('trajectory', dict(size=64, intensity=0.5, seed=3))])
def test_kernel_bank_is_valid_and_deterministic(family, params):
    k = make_kernel(dict(family=family, **params), canvas=64)
    assert k.shape == (1, 1, 64, 64)
    assert torch.isclose(k.sum().double(), torch.tensor(1.0), atol=1e-5) and (k >= 0).all()
    assert torch.equal(k, make_kernel(dict(family=family, **params), canvas=64))


def test_noise_level_estimate():
    torch.manual_seed(0)
    x = torch.rand(4, 3, 256, 256) * 2 - 1
    k = make_kernel(dict(family='gaussian', size=31, sigma=3.0)).double()
    for sigma in (0.01, 0.1, 0.5):
        y = convolve(x, k) + sigma * torch.randn_like(x)
        est = estimate_sigma_y(y)
        assert ((est / sigma - 1).abs() < 0.03).all(), (sigma, est)


# ---------------------------------------------------------------------- closed-form steps
def test_exact_image_update_is_the_posterior_mean():
    problem = small_problem()
    k = problem.decoder.decode(random_state(problem, 1))
    y, a = torch.randn(1, 3, 16, 16), torch.randn(1, 3, 16, 16)
    x, post_var = problem.exact_image_update(k, y, a, sd=0.7, sigma_y=0.2)
    # zero gradient of ||k (*) x - y||^2 / (2 tau^2) + ||x - a||^2 / (2 r^2)
    assert (problem.data_grad(x, problem.kfft(k), y, 0.2) + (x - a) / 0.7 ** 2).abs().max() < 1e-8
    assert (post_var > 0).all() and (post_var <= 0.7 ** 2 + 1e-12).all()


def test_collapsed_kernel_energy_matches_dense_gaussian_and_its_gradient():
    torch.manual_seed(1)
    problem = small_problem(canvas=4, size=8)
    v = random_state(problem, 1)
    y, a = torch.randn(1, 3, 8, 8), torch.randn(1, 3, 8, 8)
    r, tau = 0.7, 0.3
    pre = problem.collapsed_precompute(y, a)
    g, e = problem.collapsed_energy_grad(v, r, tau, pre)
    k = problem.decoder.decode(v)
    basis = torch.eye(64).view(64, 1, 8, 8)   # dense circulant matrix of the operator for one channel
    A = convolve(basis, k.expand(64, -1, -1, -1), problem.origin).view(64, 64).T
    cov = tau ** 2 * torch.eye(64) + r ** 2 * A @ A.T
    ref = 0.0
    for c in range(3):
        res = (y[0, c] - (A @ a[0, c].flatten()).view(8, 8)).flatten()
        ref = ref + 0.5 * res @ torch.linalg.solve(cov, res) + 0.5 * torch.logdet(cov)
    assert torch.allclose(e[0], ref, rtol=1e-8)
    d = torch.randn_like(v) * (v > -1)
    eps = 1e-6
    _, ep = problem.collapsed_energy_grad(v + eps * d, r, tau, pre)
    _, em = problem.collapsed_energy_grad(v - eps * d, r, tau, pre)
    assert torch.allclose((ep - em) / (2 * eps), (g * d).sum(), rtol=1e-5)


def test_curvature_bounds_rayleigh_quotients():
    torch.manual_seed(2)
    problem = small_problem()
    a = torch.randn(1, 3, 16, 16)
    v = random_state(problem, 1)
    r, tau = 0.4, 0.2
    lam = problem.collapsed_curvature(a, v, r, tau, iters=60)
    k, total = problem.decoder.decode(v, return_mass=True)
    w = 1 / (tau ** 2 + r ** 2 * (problem.kfft(k).abs() ** 2))
    for _ in range(5):
        u = torch.randn_like(v)
        ax = convolve(a, problem.decoder.jvp(v, u, k, total), problem.origin)
        quad = (ax * torch.fft.irfft2(torch.fft.rfft2(ax) * w, s=(16, 16))).sum()
        assert quad <= lam * u.square().sum() * (1 + 1e-6)


# ---------------------------------------------------------------------- schedules and event loop
def test_equal_schedules_reproduce_the_daps_grid():
    events = MergedSchedules(Schedule(num_levels=10), Schedule(num_levels=10))
    daps = EDMScheduler(num_steps=10, sigma_max=100, sigma_min=0.1).sigma_steps
    assert len(events) == 10
    for i, ev in enumerate(events.events):
        assert ev.advance_x and ev.advance_k
        assert math.isclose(ev.sigma_x, float(daps[i])) and math.isclose(ev.sigma_k, float(daps[i]))
        assert math.isclose(ev.next_x, float(daps[i + 1]), abs_tol=1e-12)
    assert events.events[-1].next_x == 0 and events.events[-1].next_k == 0


def test_kernel_schedule_restart_and_interleaving():
    spec = Schedule(num_levels=6, sigma_max=10, sigma_min=0.1, restart_at=0.6, restart_sigma=2.0, restart_levels=4)
    events = MergedSchedules(Schedule(num_levels=10, sigma_max=10, sigma_min=0.1), spec)
    sig = [ev.sigma_k for ev in events.events]
    assert sum(ev.advance_k for ev in events.events) == 10 and sum(ev.advance_x for ev in events.events) == 10
    jump = [i for i, (a, b) in enumerate(zip(sig, sig[1:])) if b > a]
    assert len(jump) == 1 and math.isclose(sig[jump[0] + 1], 2.0)
    assert events.events[-1].next_k == 0 and math.isclose(min(sig), spec.levels()[-1])


def test_recenter_gauge_move_keeps_the_measurement():
    problem = small_problem(canvas=8, size=16)
    v = torch.full((1, 1, 8, 8), -1.0)
    v[..., 5, 6] = 1.0
    v[..., 6, 6] = 0.5
    x = torch.randn(1, 3, 16, 16)
    y = problem.forward(x, problem.decoder.decode(v))
    shift = DecoupledAnnealing._com_shift(problem, v)
    assert shift.tolist() == [[1, 2]]
    v2, x2 = DecoupledAnnealing._roll(v, -shift, fill=-1.0), DecoupledAnnealing._roll(x, shift)
    assert torch.allclose(problem.forward(x2, problem.decoder.decode(v2)), y, atol=1e-10)
    assert DecoupledAnnealing._com_shift(problem, v2).abs().sum() == 0


@pytest.mark.parametrize('dataset,budget', [('ffhq', 100), ('imagenet', 98)])
def test_algorithm_1_end_to_end(dataset, budget):
    """The default config with stand-in Gaussian priors: network-call budget, freezing rule Eq. (7), valid output."""
    cfg = load_config()
    torch.manual_seed(0)
    x = torch.rand(1, 3, 64, 64) * 2 - 1
    y = convolve(x, make_kernel(dict(family='motion_line', size=61, length=9.0, angle=30.0)).double())
    y = y + 0.05 * torch.randn_like(y)
    prior_x, prior_k = GaussPrior((3, 64, 64)), GaussPrior((1, 64, 64))
    out, stats = restore(cfg, dataset, prior_x, prior_k, y, seed=0)
    assert torch.isfinite(out['x']).all() and out['x'].shape == y.shape
    assert torch.allclose(out['k'].sum((-2, -1)), torch.ones(1, 1)) and (out['k'] >= 0).all()
    assert stats['image_nfe'] <= budget and stats['kernel_nfe'] > 0
    joint = build_stage(cfg, 'joint', dataset, stats['sigma_y'])
    ev = joint.schedules.events[stats['freeze_event']]
    assert ev.sigma_x <= max(0.25, 2 * stats['sigma_y']) and ev.time > cfg['schedule']['kernel']['restart_at']
    again, _ = restore(cfg, dataset, prior_x, prior_k, y, seed=0)
    assert torch.equal(out['x'], again['x']) and torch.equal(out['k'], again['k'])
