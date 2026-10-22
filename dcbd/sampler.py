"""Decoupled image and kernel annealing: the event loop of one stage of Algorithm 1 (Secs. 3.2-3.4).

Read ``DecoupledAnnealing.run``; it follows these steps:

1. refresh the denoised references of the schedules that advanced, Eq. (2): x0_hat = D_x(x_t, sigma_x),
   v0_hat = D_k(v_t, sigma_k) (one Tweedie step above sigma_bar, else one probability-flow ODE step);
2. clean update (x0, v0) given both references (``updates.CleanUpdates``);
3. fix the translation gauge: k(. - s) (*) x(. + s) = k (*) x, so the kernel's centre of mass is moved to the canvas
   centre and the image shifted accordingly;
4. freeze the kernel once sigma_x <= max(0.25, 2 sigma_y) after the kernel restart, Eq. (7);
5. re-noise the states of the advancing schedules, x_t' = x0 + sigma_x' eps, v_t' = v0 + sigma_k' eps; after an exact
   image update the image noise is matched to its error spectrum, Eq. (6).

The sampler only sees the measurement y; ground truth is never used.
"""

import time

import torch
from torch import nn

from cores.scheduler import DiffusionPFODE, EDMScheduler


class CountedPrior(nn.Module):
    """Counts network evaluations (NFEs) of a prior."""

    def __init__(self, prior):
        super().__init__()
        self.prior = prior
        self.nfe = 0

    def score(self, x, sigma):
        self.nfe += 1
        return self.prior.score(x, sigma)

    def tweedie(self, x, sigma):
        self.nfe += 1
        return self.prior.tweedie(x, sigma)

    def get_in_shape(self):
        return self.prior.get_in_shape()


class DecoupledAnnealing:
    """Event loop of one stage.  ``schedules``: MergedSchedules; ``updates``: CleanUpdates; ``sigma_bar_*``: Tweedie
    above, one ODE step (``ode_solver_*``) below; ``freeze_*``: Eq. (7); ``renoise_x``: 'white' or 'matched',
    Eq. (6)."""

    def __init__(self, schedules, updates, sigma_bar_x=None, sigma_bar_k=None, ode_solver_x='euler',
                 ode_solver_k='euler', ode_sigma_min=0.01, recenter=True, freeze_floor=None, freeze_rel=None,
                 freeze_after_restart=False, renoise_x='white'):
        self.schedules, self.updates = schedules, updates
        self.ode = {'x': (ode_sigma_min, sigma_bar_x, ode_solver_x), 'k': (ode_sigma_min, sigma_bar_k, ode_solver_k)}
        self.recenter = recenter
        self.freeze_floor, self.freeze_rel, self.freeze_after_restart = freeze_floor, freeze_rel, freeze_after_restart
        if renoise_x not in ('white', 'matched'):
            raise ValueError('renoise_x must be white or matched')
        self.renoise_x = renoise_x

    @staticmethod
    def reference(model, state, sigma, sigma_min, sigma_bar=None, solver='euler'):
        """Denoised reference, Eq. (2): one Tweedie step above sigma_bar (or at sigma <= sigma_min), else one step of
        the probability-flow ODE from sigma to sigma_min (euler: 1 network call, rk4: 4)."""
        with torch.no_grad():
            if sigma <= sigma_min or (sigma_bar is not None and sigma > sigma_bar):
                return model.tweedie(state, torch.as_tensor(sigma, device=state.device))
            scheduler = EDMScheduler(num_steps=1, sigma_max=sigma, sigma_min=sigma_min)
            return DiffusionPFODE(model, scheduler, solver=solver).sample(state)

    @staticmethod
    def _com_shift(problem, v):
        """Integer offset of each kernel's centre of mass from the canvas centre."""
        k = problem.decoder.decode(v)
        h, w = k.shape[-2:]
        yy = torch.arange(h, device=k.device, dtype=k.dtype).view(1, 1, h, 1)
        xx = torch.arange(w, device=k.device, dtype=k.dtype).view(1, 1, 1, w)
        com = torch.stack([(k * yy).flatten(1).sum(1), (k * xx).flatten(1).sum(1)], 1)
        offset = com - torch.tensor([h // 2, w // 2], device=k.device, dtype=k.dtype)
        return torch.round(offset).long()

    @staticmethod
    def _roll(t, shift, fill=None):
        """Per-item integer shift; circular for images, background-filled for kernel states."""
        out = []
        for item, (sy, sx) in zip(t, shift.tolist()):
            moved = torch.roll(item, (sy, sx), dims=(-2, -1))
            if fill is not None:
                mask = torch.ones_like(item, dtype=torch.bool)
                if sy > 0: mask[..., :sy, :] = False
                if sy < 0: mask[..., sy:, :] = False
                if sx > 0: mask[..., :, :sx] = False
                if sx < 0: mask[..., :, sx:] = False
                moved = torch.where(mask, moved, torch.full_like(moved, fill))
            out.append(moved)
        return torch.stack(out)

    def initial_states(self, batch_size, prior_x, prior_k, device):
        """x_t, v_t ~ N(0, sigma_max^2 I) at the first levels of both schedules."""
        first = self.schedules.events[0]
        return (torch.randn(batch_size, *prior_x.get_in_shape(), device=device) * first.sigma_x,
                torch.randn(batch_size, *prior_k.get_in_shape(), device=device) * first.sigma_k)

    def freeze_threshold(self):
        """sigma_x at or below which the kernel freezes, max(floor, rel sigma_y) of Eq. (7) (None: never)."""
        freeze_at = self.freeze_floor
        if self.freeze_rel is not None:
            freeze_at = max(freeze_at or 0.0, self.freeze_rel * self.updates.sigma_y)
        return freeze_at

    def _freeze_due(self, ev, freeze_at):
        """Eq. (7) at this event: sigma_x <= freeze_at and, if required, after the kernel restart."""
        if freeze_at is None or ev.sigma_x > freeze_at:
            return False
        restart = self.schedules.specs['k'].restart_at
        return not (self.freeze_after_restart and restart is not None and ev.time <= float(restart) + 1e-9)

    def _renoise_image(self, x0, sigma_next):
        """x_t' = x0 + noise at sigma_next: white, or matched to the exact update's error spectrum, Eq. (6)."""
        sigma_post = self.updates.last_sigma
        if self.renoise_x == 'matched' and sigma_post is not None:
            h, w = x0.shape[-2:]
            colour = (sigma_next ** 2 - sigma_post).clamp_min(0).sqrt()   # per-frequency noise std
            return x0 + torch.fft.irfft2(torch.fft.rfft2(torch.randn_like(x0)) * colour, s=(h, w))
        return x0 + sigma_next * torch.randn_like(x0)

    def run(self, prior_x, prior_k, problem, y, start=None, fixed_kernel=None, stop_at_freeze=False):
        """Run the events on y [B, C, H, W].

        ``start``: initial noisy states (x_t, v_t) (default: pure noise).
        ``fixed_kernel``: kernels [B, 1, h, w] fixed from the first event (fixed-kernel image refinement).
        ``stop_at_freeze``: return at the freeze event (joint estimation); x is then the clean image x0-tilde of that
        event and k the frozen kernel k-hat.
        Returns dict(x, v, k) and sets ``self.stats`` (network calls, freeze event, seconds).
        """
        priors = {'x': CountedPrior(prior_x), 'k': CountedPrior(prior_k)}
        xt, vt = start if start is not None else self.initial_states(y.shape[0], prior_x, prior_k, y.device)
        fixed_v = None   # kernel state, once fixed
        if fixed_kernel is not None:
            fixed_v = problem.decoder.encode(fixed_kernel.expand(y.shape[0], *fixed_kernel.shape[1:]).to(y.device))
            vt = fixed_v
        dirty = {'x': True, 'k': fixed_kernel is None}   # which references need a refresh
        x0_hat = v0_hat = x0 = v0 = None
        started = time.perf_counter()
        events = self.schedules.events
        freeze_at = self.freeze_threshold()
        self.freeze_event = None
        for i, ev in enumerate(events):
            freeze_now = fixed_v is None and v0 is not None and self._freeze_due(ev, freeze_at)

            # 1. denoised references, Eq. (2), refreshed only for states that changed
            if dirty['x']:
                x0_hat = self.reference(priors['x'], xt, ev.sigma_x, *self.ode['x'])
                dirty['x'] = False
            if dirty['k']:
                v0_hat = self.reference(priors['k'], vt, ev.sigma_k, *self.ode['k'])
                dirty['k'] = False
            elif fixed_v is not None:
                v0_hat = fixed_v

            # 2. clean update; the freeze event and the last event run without noise
            noise = not (freeze_now or i == len(events) - 1)
            x0, v0 = self.updates.clean_update(problem, y, x0_hat, v0_hat, ev.sigma_x, ev.sigma_k,
                                               ratio=i / len(events), noise=noise, fixed_v=fixed_v)

            # 3. translation gauge: kernel centre of mass to the canvas centre, image shifted the opposite way
            if self.recenter and fixed_v is None:
                shift = self._com_shift(problem, v0)
                if shift.abs().sum() > 0:
                    x0, xt, x0_hat = (self._roll(t, shift) for t in (x0, xt, x0_hat))
                    v0, vt, v0_hat = (self._roll(t, -shift, fill=-1.0) for t in (v0, vt, v0_hat))

            # 4. kernel freezing, Eq. (7)
            if freeze_now:
                fixed_v = problem.decoder.project(v0.detach().clone())
                v0_hat, vt, dirty['k'] = fixed_v, fixed_v, False
                self.freeze_event = i
                if stop_at_freeze:
                    v0 = fixed_v
                    break

            # 5. re-noise the states of the advancing schedules
            if ev.advance_x:
                xt, dirty['x'] = self._renoise_image(x0, ev.next_x), True
            if ev.advance_k and fixed_v is None:
                vt, dirty['k'] = v0 + ev.next_k * torch.randn_like(v0), True
        if y.is_cuda:
            torch.cuda.synchronize()
        self.stats = dict(image_nfe=priors['x'].nfe, kernel_nfe=priors['k'].nfe, events=len(events),
                          freeze_event=self.freeze_event, seconds=time.perf_counter() - started)
        return dict(x=x0.detach(), v=v0.detach(), k=problem.decoder.decode(v0).detach())
