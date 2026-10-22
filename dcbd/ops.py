"""Measurement model, kernel decoder and the closed-form Fourier quantities of the clean updates (Secs. 3.1, 3.3).

Conventions:
* Images x live in [-1, 1], shape [B, C, H, W].
* The kernel state v (the BlindDPS kernel prior's coordinates) lives in [-1, 1], shape [B, 1, 64, 64].
* The kernel is k = D(v) = m / sum(m), m = max((v + 1) / 2 - delta, 0) on the fixed support: nonnegative, unit sum.
* y = k (*) x + n with circular convolution and the kernel origin at ``origin``:
  y[i] = sum_a k[a] x[i - (a - origin)].  Capital letters in the comments denote Fourier coefficients,
  Y(f) = K(f) X(f) + N(f) per colour channel.
"""

import math

import torch
import torch.nn.functional as F


def abs2(z):
    """|z|^2 without complex abs (avoids an NVRTC-jitted kernel on CUDA)."""
    return z.real.square() + z.imag.square()


def kernel_fft(kernel, shape, origin):
    """rfft2 of the kernel zero-padded to ``shape`` with its origin moved to (0, 0)."""
    height, width = shape
    kh, kw = kernel.shape[-2:]
    padded = F.pad(kernel, (0, width - kw, 0, height - kh))
    padded = torch.roll(padded, (-origin[0], -origin[1]), dims=(-2, -1))
    return torch.fft.rfft2(padded)


def convolve(image, kernel, origin=None):
    """Circular convolution k (*) x of BCHW images with B1KK kernels (one kernel per item, or one shared)."""
    if image.ndim != 4 or kernel.ndim != 4 or kernel.shape[1] != 1:
        raise ValueError('Expected BCHW image and B1KK kernel')
    batch, _, height, width = image.shape
    kh, kw = kernel.shape[-2:]
    if kh > height or kw > width or kernel.shape[0] not in (1, batch):
        raise ValueError('Kernel canvas/batch incompatible with image')
    kernel = kernel.expand(batch, -1, -1, -1)
    origin = origin or (kh // 2, kw // 2)
    return torch.fft.irfft2(torch.fft.rfft2(image) * kernel_fft(kernel, (height, width), origin), s=(height, width))


def estimate_sigma_y(y, frac=0.75):
    """Noise level of each measurement, Eq. (1): median of |Y(f)|^2 / (HW) over |f| > 0.75 f_N, divided by ln 2
    (exponential with mean sigma_y^2 for white Gaussian noise); returns sigma_y-hat per item."""
    h, w = y.shape[-2:]
    power = abs2(torch.fft.fft2(y.double())) / (h * w)
    fy = torch.fft.fftfreq(h, device=y.device, dtype=torch.float64).view(-1, 1)
    fx = torch.fft.fftfreq(w, device=y.device, dtype=torch.float64).view(1, -1)
    outer = (fy.square() + fx.square()).sqrt() / 0.5 > frac
    return (power[..., outer].flatten(1).median(dim=1).values / math.log(2)).sqrt().float()


class KernelDecoder:
    """Decoder k = D(v) from the kernel state to a nonnegative, unit-sum kernel (Sec. 3.1).

    The dead zone delta suppresses the near-zero background of kernel-prior samples; ``project`` keeps v in the
    prior's box [-1, 1] and at background (-1) outside the support.
    """

    def __init__(self, canvas=64, support=None, device='cpu', eps=1e-8, deadzone=0.0):
        self.canvas = canvas
        self.deadzone = float(deadzone)   # delta
        mask = torch.zeros(1, 1, canvas, canvas)
        if support is None or support >= canvas:
            mask[:] = 1
        else:   # centred window around the canvas centre canvas // 2
            lo = canvas // 2 - support // 2
            mask[..., lo:lo + support, lo:lo + support] = 1
        self.mask = mask.to(device)
        self.eps = eps

    def decode(self, v, return_mass=False):
        """k = D(v) (and the unnormalised mass sum(m))."""
        m = ((v + 1) / 2 - self.deadzone).clamp_min(0) * self.mask
        total = m.sum(dim=(-2, -1), keepdim=True)
        empty = total <= self.eps   # an all-background state has no kernel: uniform on the support
        uniform = self.mask / self.mask.sum()
        k = torch.where(empty, uniform.expand_as(m), m / total.clamp_min(self.eps))
        return (k, total) if return_mass else k

    def active(self, v):
        """Active support: pixels above the dead zone (the only ones with a nonzero likelihood gradient)."""
        return (((v + 1) / 2 > self.deadzone).to(v.dtype)) * self.mask

    def jvp(self, v, dv, k, total):
        """dk for a perturbation dv of the state (Jacobian-vector product of D)."""
        dm = 0.5 * self.active(v) * dv
        return (dm - k * dm.sum(dim=(-2, -1), keepdim=True)) / total.clamp_min(self.eps)

    def vjp(self, v, grad_k, k, total):
        """Gradient w.r.t. v from a gradient w.r.t. k (vector-Jacobian product of D)."""
        centred = (grad_k - (grad_k * k).sum(dim=(-2, -1), keepdim=True)) / total.clamp_min(self.eps)
        return 0.5 * self.active(v) * centred

    def project(self, v):
        """Clamp to [-1, 1] and set the state to background (-1) outside the support."""
        v = v.clamp(-1, 1)
        return torch.where(self.mask > 0, v, torch.full_like(v, -1.0))

    def encode(self, k):
        """Kernel state of a given kernel (peak-normalised kernel image, the prior's training convention)."""
        peak = k.amax(dim=(-2, -1), keepdim=True).clamp_min(self.eps)
        level = torch.where(k > 0, k / peak * (1 - self.deadzone) + self.deadzone, torch.zeros_like(k))
        return self.project(2 * level - 1)


class ConvProblem:
    """Measurement model y = D(v) (*) x + n with circular convolution on the image grid."""

    def __init__(self, image_shape, decoder, origin=(32, 32)):
        self.image_shape = tuple(image_shape)
        self.decoder = decoder
        self.origin = tuple(origin)
        self.kernel_shape = (1, decoder.canvas, decoder.canvas)

    @property
    def fft_shape(self):
        """Image grid (H, W) of the FFTs."""
        return self.image_shape[-2:]

    def kfft(self, k):
        """K(f): rfft2 of a kernel on the image grid."""
        return kernel_fft(k, self.fft_shape, self.origin)

    def forward(self, x, k):
        """Noise-free measurement k (*) x."""
        return convolve(x, k, self.origin)

    def _adjoint_k(self, r_hat, x_hat):
        """Adjoint of k -> k (*) x on a residual (rfft2 inputs): summed over channels, cropped to the canvas."""
        height, width = self.fft_shape
        g = torch.fft.irfft2((r_hat * x_hat.conj()).sum(dim=1, keepdim=True), s=(height, width))
        g = torch.roll(g, self.origin, dims=(-2, -1))
        return g[..., :self.kernel_shape[-2], :self.kernel_shape[-1]]

    @staticmethod
    def _sd(r, ref):
        """Error std as a tensor: scalar / per-item, or a per-frequency map [B, 1, H, W] on the full FFT grid."""
        r = torch.as_tensor(r, device=ref.device, dtype=ref.dtype)
        return r if r.ndim == 4 else r.view(-1, 1, 1, 1)

    def image_power(self, y, band=(1.0, 3.0), alpha=2.0):
        """Image power spectrum P_X(f) = c / |f|^2 (per-pixel variance units, full FFT grid), with c fitted per image
        on the lowest frequencies of y (1-3 cycles per image), which blur preserves."""
        height, width = y.shape[-2:]
        power = abs2(torch.fft.fft2(y)).mean(1, keepdim=True) / (height * width)
        fy = torch.fft.fftfreq(height, device=y.device, dtype=y.dtype) * height
        fx = torch.fft.fftfreq(width, device=y.device, dtype=y.dtype) * width
        f = (fy[:, None].square() + fx[None, :].square()).sqrt()
        sel = (f >= band[0]) & (f <= band[1])
        c = (power[..., sel] * f[sel] ** alpha).median(-1).values           # [B, 1]
        return c.view(-1, 1, 1, 1) / f.clamp_min(0.5) ** alpha

    # ------------------------------------------------------------------ image update
    def data_grad(self, x, k_hat, y, tau):
        """Gradient of the data term ||k (*) x - y||^2 / (2 tau^2) w.r.t. x (k_hat = K(f) precomputed)."""
        height, width = self.fft_shape
        r = torch.fft.irfft2(torch.fft.rfft2(x) * k_hat, s=(height, width)) - y          # residual k (*) x - y
        return torch.fft.irfft2(torch.fft.rfft2(r) * k_hat.conj(), s=(height, width)) / tau ** 2   # K^T r / tau^2

    def exact_image_update(self, k, y, x0_hat, sd, sigma_y):
        """Exact image update, Eq. (5): posterior mean M(f) = (conj(K) Y / sigma_y^2 + X0_hat / R) /
        (|K|^2 / sigma_y^2 + 1 / R) and variance Sigma(f) = 1 / (|K|^2 / sigma_y^2 + 1 / R) of x0 given k.
        ``sd`` = sqrt(R): scalar / per-item, or a per-frequency map [B, 1, H, W] on the full FFT grid.
        Returns (mean image, Sigma on the rfft grid)."""
        height, width = self.fft_shape
        sd = self._sd(sd, y)
        r2 = sd.square()[..., :width // 2 + 1] if sd.ndim == 4 and sd.shape[-1] == width else sd.square()
        t2 = sigma_y ** 2
        k_hat = self.kfft(k)
        # numerator conj(K) Y / sigma_y^2 + X0_hat / R and precision 1 / Sigma(f)
        num = k_hat.conj() * torch.fft.rfft2(y) / t2 + torch.fft.rfft2(x0_hat) / r2
        den = abs2(k_hat) / t2 + 1 / r2
        return torch.fft.irfft2(num / den, s=(height, width)), 1 / den

    # ------------------------------------------------------------------ collapsed kernel update
    def collapsed_precompute(self, y, x0_hat):
        """Channel sums fixed within one event (rfft grid): S_yy = sum_c |Y_c|^2, S_ya = sum_c Y_c conj(X0_hat_c),
        S_aa = sum_c |X0_hat_c|^2."""
        y_hat, a_hat = torch.fft.rfft2(y), torch.fft.rfft2(x0_hat)
        return (abs2(y_hat).sum(1, keepdim=True), (y_hat * a_hat.conj()).sum(1, keepdim=True),
                abs2(a_hat).sum(1, keepdim=True), y.shape[1])

    def _half_weights(self, width, device, dtype):
        """Hermitian weights of the rfft grid (2, except 1 at f = 0 and Nyquist), built once (no host write per step,
        so the step can be captured in a CUDA graph)."""
        key = (width, str(device), dtype)
        cached = getattr(self, '_wts', None)
        if cached is None or cached[0] != key:
            wts = torch.full((width // 2 + 1,), 2.0, device=device, dtype=dtype)
            wts[0] = 1.0
            if width % 2 == 0:
                wts[-1] = 1.0
            self._wts = (key, wts)
        return self._wts[1]

    def collapsed_energy_grad(self, v, sd, tau, pre):
        """Negative log-likelihood of the collapsed kernel posterior, Eq. (4), and its gradient w.r.t. v:
        prod_f N(Y(f); K(f) X0_hat(f), tau^2 + |K(f)|^2 R(f)), the image integrated out (Prop. 1).

        Per frequency, sum_c |Y - K X0_hat|^2 = S_yy - 2 Re(conj(K) S_ya) + |K|^2 S_aa and d = tau^2 + |K|^2 R:
        energy = sum_f |Y - K X0_hat|^2 / (2 HW d) + C / 2 sum_f log d.  One step costs two small FFTs and no network
        evaluation.  ``sd`` = sqrt(R); ``pre`` from ``collapsed_precompute``.
        """
        s_yy, s_ya, s_aa, channels = pre
        height, width = self.fft_shape
        n = height * width
        k, total = self.decoder.decode(v, return_mass=True)          # k = D(v)
        kk = self.kfft(k)                                             # K(f)
        sd = self._sd(sd, v)
        if sd.shape[-1] > 1:
            sd = sd[..., :width // 2 + 1]
        e = sd.square()                                               # R(f)
        k2 = abs2(kk)                                                 # |K|^2
        d = tau ** 2 + e * k2                                         # variance of Y - K X0_hat
        num = s_yy - 2 * (kk.conj() * s_ya).real + k2 * s_aa          # sum_c |Y - K X0_hat|^2
        wts = self._half_weights(width, v.device, v.dtype)            # rfft grid counts like the full grid
        energy = (wts * num / d).flatten(1).sum(1) / (2 * n) + 0.5 * channels * (wts * torch.log(d)).flatten(1).sum(1)
        g = ((kk * s_aa - s_ya) / d - num * e * kk / d.square()) / (2 * n) + 0.5 * channels * e * kk / d   # dE/dconj(K)
        gk = 2 * n * torch.fft.irfft2(g, s=(height, width))           # dE/dk on the image grid
        gk = torch.roll(gk, self.origin, dims=(-2, -1))[..., :self.kernel_shape[-2], :self.kernel_shape[-1]]
        return self.decoder.vjp(v, gk, k, total), energy              # chain rule through D(v)

    def collapsed_curvature(self, x0_hat, v, sd, tau, iters=8):
        """Top eigenvalue of the Gauss-Newton curvature J^T A^T W A J of Eq. (4), W = 1 / (tau^2 + |K|^2 R), by power
        iteration from a random start (sets the kernel step size)."""
        k, total = self.decoder.decode(v, return_mass=True)
        width = self.fft_shape[1]
        a_hat = torch.fft.rfft2(x0_hat)
        rr = self._sd(sd, v)
        if rr.shape[-1] > 1:   # per-frequency map on the full grid -> rfft grid
            rr = rr[..., :width // 2 + 1]
        w = 1 / (tau ** 2 + rr.square() * abs2(self.kfft(k)))
        u = torch.randn_like(v) * self.decoder.mask
        lam = torch.zeros(v.shape[0], device=v.device)
        for _ in range(iters):
            u = u / u.flatten(1).norm(dim=1).clamp_min(1e-30).view(-1, 1, 1, 1)
            dk = self.decoder.jvp(v, u, k, total)
            proj = a_hat * self.kfft(dk) * w
            gk = self._adjoint_k(proj, a_hat)
            u = self.decoder.vjp(v, gk, k, total)
            lam = u.flatten(1).norm(dim=1)
        return lam
