"""EDM noise schedule and probability-flow ODE (adapted from DAPS, MIT licence).

Only the parts DCBD uses: the EDM 'poly-7' noise levels and a fixed-grid PF-ODE solve for the denoiser references.
"""

import numpy as np
import torch
from torchdiffeq import odeint


class EDMScheduler:
    """EDM schedule sigma(t) = t, s(t) = 1, with ``num_steps`` levels from sigma_max towards sigma_min, then 0.

    ``sigma_steps`` holds the N + 1 grid points with the last one (sigma_min) replaced by 0, as in DAPS.
    """

    def __init__(self, num_steps, sigma_max=100, sigma_min=1e-2, timestep='poly-7'):
        self.num_steps = num_steps + 1   # include the initial step
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        p = int(timestep.split('-')[1])
        self.time_steps_fn = lambda r: (sigma_max ** (1 / p) + r * (sigma_min ** (1 / p) - sigma_max ** (1 / p))) ** p
        time_steps = self.get_discrete_time_steps(self.num_steps)
        sigma_steps = self.get_sigma(time_steps[:-1])
        self.sigma_steps = torch.cat([sigma_steps, torch.zeros_like(sigma_steps[:1])])

    @staticmethod
    def tensorize(data):
        """float32 tensor of a number, list, array or tensor."""
        if isinstance(data, (int, float, list)):
            return torch.tensor(data).float()
        if isinstance(data, np.ndarray):
            return torch.from_numpy(data).float()
        if isinstance(data, torch.Tensor):
            return data.float()
        raise ValueError(f'Data type {type(data)} is not supported.')

    # EDM: sigma(t) = t, scaling s(t) = 1
    def get_sigma(self, t):
        return self.tensorize(t)

    def get_scaling(self, t):
        return torch.ones_like(self.tensorize(t))

    def get_sigma_derivative(self, t):
        return torch.ones_like(self.tensorize(t))

    def get_scaling_derivative(self, t):
        return torch.zeros_like(self.tensorize(t))

    def get_discrete_time_steps(self, num_steps):
        """num_steps time points from sigma_max to sigma_min (float64)."""
        steps = np.linspace(0, 1, num_steps)
        return torch.from_numpy(np.array([self.time_steps_fn(s) for s in steps]))


class DiffusionPFODE:
    """Reverse probability-flow ODE (EDM eq. 4) solved on the scheduler's grid with a torchdiffeq fixed-grid method."""

    def __init__(self, model, scheduler, solver='euler'):
        self.model = model
        self.scheduler = scheduler
        self.solver = solver

    def derivative(self, xt, t):
        """dx/dt of the PF-ODE."""
        st = self.scheduler.get_scaling(t)
        dst = self.scheduler.get_scaling_derivative(t)
        sigma_t = self.scheduler.get_sigma(t)
        dsigma_t = self.scheduler.get_sigma_derivative(t)
        return dst / st * xt - st * dsigma_t * sigma_t * self.model.score(xt / st, sigma=sigma_t)

    def sample(self, xT):
        """Integrate from sigma_max to sigma_min; returns the end state."""
        num_steps = self.scheduler.num_steps
        shape = xT.shape

        def _derivative_wrapper(t, xt):
            return self.derivative(xt.view(*shape), t).flatten(1)

        time_steps = self.scheduler.get_discrete_time_steps(num_steps).to(xT.device)
        traj = odeint(_derivative_wrapper, xT.flatten(1), time_steps, rtol=1e-3, atol=1e-3, method=self.solver)
        return traj.view(num_steps, *shape)[-1]
