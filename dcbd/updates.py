"""Closed-form clean updates of one event (Sec. 3.3), given the denoised references x0_hat and v0_hat:

    p(x0, v0 | x_t, v_t, y) ∝ N(x0; x0_hat, R) N(v0; v0_hat, r_k^2 I) N(y; D(v0) (*) x0, sigma_y^2 I)      Eq. (3)

Kernel update: Langevin dynamics on the collapsed kernel posterior, Eq. (4) (x0 integrated out), with the
image-reference error spectrum capped at the image power, R_k(f) = r_x^2 P_X / (P_X + r_x^2), r_x = 0.35 sigma_x.

Image update:
* joint estimation: a few gradient steps on the data term ||k (*) x - y||^2 / (2 tau^2) from x0_hat, with a step budget
  and temperature tau that grow with sigma_y.  This keeps the image under-fitted so the kernel stays correctable
  (Remark 1).
* kernel fixed (refinement): the exact posterior mean M(f) of Eq. (5), R(f) = rho^2 P_X sigma_x^2 / (P_X + sigma_x^2).
"""

import torch

from .graph import replay_kernel_steps


class CleanUpdates:
    """Kernel and image updates of one event.  ``sigma_y``: the (estimated) noise level; the other arguments are the
    ``updates`` section of configs/dcbd.yaml."""

    def __init__(self, sigma_y, kernel_steps=200, kernel_steps_late=50, late_below=1.0, rho_x=0.35, rho_k=2.0,
                 rho_k_late=1.0, step_k=0.5, min_ratio=0.01, curvature_iters=8, tau_k_min=0.1, tau_k_above=1.0,
                 image_steps=8, eta_x=1e-4, tau_x=0.007071, tau_x_ratio=0.1414, image_noise=1.0, rho=0.5,
                 kernel_graph=True):
        self.sigma_y = float(sigma_y)
        # kernel: Langevin steps per event; fewer steps and r_k = rho_k_late sigma_k once sigma_x <= late_below
        self.kernel_steps, self.kernel_steps_late = int(kernel_steps), int(kernel_steps_late)
        self.late_below = late_below
        self.rho_x, self.rho_k, self.rho_k_late = rho_x, rho_k, rho_k_late
        self.step_k, self.min_ratio, self.curvature_iters = step_k, min_ratio, int(curvature_iters)
        # kernel-likelihood floor: tau_k = max(sigma_y, tau_k_min) while sigma_x > tau_k_above (a sharp likelihood early
        # on traps thin kernels in local modes), then sigma_y
        self.tau_k_min, self.tau_k_above, self.tau_k = tau_k_min, tau_k_above, self.sigma_y
        # image: gradient steps during joint estimation, rho of the exact update
        self.image_steps, self.eta_x, self.tau_x, self.tau_x_ratio = int(image_steps), eta_x, tau_x, tau_x_ratio
        self.image_noise, self.rho = float(image_noise), float(rho)
        self.kernel_graph, self._graphs = bool(kernel_graph), {}   # CUDA-graph replay (dcbd/graph.py)
        self._px = (None, None)
        self.last_sigma = None   # Sigma(f) of the last exact image update, for matched re-noising (Eq. (6))

    # ------------------------------------------------------------------ the clean update of one event
    def clean_update(self, problem, y, x0_hat, v0_hat, sigma_x, sigma_k, ratio, noise=True, fixed_v=None):
        """(x0, v0) of one event.  ``ratio``: event index / number of events (step-size decay).
        ``noise=False``: deterministic kernel update.  ``fixed_v``: kernel state fixed (from the freeze event on and
        during refinement); only x0 is updated."""
        self._noise_on = noise
        self.tau_k = max(self.sigma_y, float(self.tau_k_min)) if sigma_x > self.tau_k_above else self.sigma_y
        if fixed_v is not None:
            v = fixed_v
            x = self.image_update(problem, y, x0_hat, problem.decoder.decode(v), sigma_x, ratio, fixed=True)
        else:
            v = self.kernel_update(problem, y, x0_hat, v0_hat, sigma_x, sigma_k, ratio)
            x = self.image_update(problem, y, x0_hat, problem.decoder.decode(v), sigma_x, ratio, fixed=False)
        if not (torch.isfinite(x).all() and torch.isfinite(v).all()):
            raise FloatingPointError('non-finite clean update')
        return x, v

    def kernel_update(self, problem, y, x0_hat, v0_hat, sigma_x, sigma_k, ratio):
        """v0 by Langevin dynamics on the collapsed kernel posterior, Eq. (4), started at v0_hat."""
        r_x, r_k = self.reference_scales(sigma_x, sigma_k)
        v = problem.decoder.project(v0_hat.clone())
        sd = self._kernel_error(problem, y, r_x)                    # sqrt(R_k(f))
        # step size: step_k / (top curvature of Eq. (4) + 1 / r_k^2), decaying over the events
        lk = problem.collapsed_curvature(x0_hat, v, sd, self.tau_k, self.curvature_iters) + 1 / r_k ** 2
        eta = (self.step_k * self.decay(ratio) / lk).view(-1, 1, 1, 1)
        pre = problem.collapsed_precompute(y, x0_hat)              # channel sums, fixed within the event
        n_k = self.kernel_steps_late if self._late(sigma_x) else self.kernel_steps
        if self.kernel_graph and v.is_cuda:                         # same steps, replayed from a CUDA graph
            return replay_kernel_steps(self, problem, v, v0_hat, sd, r_k, eta, pre, n_k)
        for _ in range(n_k):
            gv, _ = problem.collapsed_energy_grad(v, sd, self.tau_k, pre)
            v = self._k_step(problem, v, gv, v0_hat, r_k, eta)
        return v

    def image_update(self, problem, y, x0_hat, k, sigma_x, ratio, fixed):
        """x0 from x0_hat: the exact update, Eq. (5), if ``fixed``; else the joint-estimation gradient steps."""
        self.last_sigma = None
        if fixed:
            sd = self._image_error(problem, y, sigma_x)             # sqrt(R(f))
            x, self.last_sigma = problem.exact_image_update(k, y, x0_hat, sd, self.sigma_y)
            return x
        x = x0_hat.clone()
        tau = max(self.tau_x, self.tau_x_ratio * self.sigma_y)
        eta = torch.full((x.shape[0], 1, 1, 1), self.eta_x * self.decay(ratio), device=x.device, dtype=x.dtype)
        k_hat = problem.kfft(k)
        for _ in range(self.image_steps):
            gx = problem.data_grad(x, k_hat, y, tau)
            # image_noise = 0 during joint estimation (deterministic steps); the noise is still drawn so that the
            # random stream, and with it every result, matches the paper's runs
            noise = self._noise(x, eta)
            if self.image_noise != 1.0:
                noise = self.image_noise * noise
            x = x - eta * gx + noise
        return x

    # ------------------------------------------------------------------ helpers
    def reference_scales(self, sigma_x, sigma_k):
        """(r_x, r_k): std of the image- and kernel-reference errors."""
        rho_k = self.rho_k_late if self._late(sigma_x) else self.rho_k
        return self.rho_x * sigma_x, rho_k * sigma_k

    def decay(self, ratio):
        """Linear step-size decay from 1 (first event) to min_ratio (last)."""
        return 1 + ratio * (self.min_ratio - 1)

    def _late(self, sigma_x):
        """Late kernel phase: the image reference resolves fine detail."""
        return self.late_below is not None and sigma_x <= self.late_below

    def _image_power(self, problem, y):
        """P_X(f) fitted on y (cached per measurement)."""
        key = (y.data_ptr(), tuple(y.shape))
        if self._px[0] != key:
            self._px = (key, problem.image_power(y))
        return self._px[1]

    def _kernel_error(self, problem, y, r_x):
        """sqrt(R_k(f)) = sqrt(r_x^2 P_X / (P_X + r_x^2)): image-reference error seen by the kernel update."""
        px = self._image_power(problem, y)
        return (r_x ** 2 * px / (px + r_x ** 2)).sqrt()

    def _image_error(self, problem, y, sigma_x):
        """sqrt(R(f)) = sqrt(rho^2 P_X sigma_x^2 / (P_X + sigma_x^2)): image-reference error of the exact update."""
        px, s2 = self._image_power(problem, y), self.rho ** 2
        sx2 = sigma_x ** 2
        return (s2 * px * sx2 / (px + sx2)).sqrt()

    def _noise(self, t, eta):
        """Langevin noise sqrt(2 eta) N(0, I), or 0 for a deterministic step."""
        return torch.sqrt(2 * eta) * torch.randn_like(t) if self._noise_on else 0.0

    def _k_step(self, problem, v, gv, v0_hat, r_k, eta):
        """One projected Langevin step on Eq. (4) + ||v - v0_hat||^2 / (2 r_k^2)."""
        return problem.decoder.project(v - eta * (gv + (v - v0_hat) / r_k ** 2) + self._noise(v, eta))
