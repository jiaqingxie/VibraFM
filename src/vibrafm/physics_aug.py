"""Physics-informed Sim-to-Real vibrational spectroscopy measurement operator (PhysAug)
and composite multi-scale spectral fidelity loss (MSSpecLoss).

All operations run fully vectorized on GPU (float32) for zero dataloader overhead.
"""
import math
from typing import Optional

import torch
from torch.nn import functional as F


def norm01_batch(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    mn = x.amin(dim=-1, keepdim=True)
    mx = x.amax(dim=-1, keepdim=True)
    return (x - mn) / (mx - mn + eps)


def gaussian_smooth_1d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0.0:
        return x
    radius = max(1, int(math.ceil(3.0 * sigma)))
    grid = torch.arange(-radius, radius + 1, device=x.device, dtype=torch.float32)
    kernel = torch.exp(-0.5 * (grid / sigma) ** 2)
    kernel = (kernel / kernel.sum()).view(1, 1, -1)
    y = F.pad(x.float().unsqueeze(1), (radius, radius), mode="reflect")
    return F.conv1d(y, kernel).squeeze(1)


@torch.no_grad()
def apply_phys_aug_gpu(
    x: torch.Tensor,
    modality: str = "ir",
    strength: float = 1.0,
) -> torch.Tensor:
    """Apply stochastic physical experimental acquisition operator to clean DFT spectra.

    Models five documented laboratory measurement effects:
      1. Anharmonic / spectrometer frequency scaling & local warp (alpha in [0.95, 1.03], shift +-25 cm-1)
      2. Instrument slit & condensed-phase broadening (Gaussian/Lorentzian mixture)
      3. Beer-Lambert transmittance/absorptance optical saturation (strong on IR) or power compression
      4. Smooth wavenumber-dependent detector/excitation response envelope
      5. Fluorescence / scattering baseline drift + detector shot/thermal noise
    """
    B, L = x.shape
    device = x.device
    y = norm01_batch(x.float())

    # 1. Frequency warp (symmetric zero-mean scaling + shift + smooth local anharmonic warp)
    u = torch.linspace(-1.0, 1.0, L, device=device).view(1, L).expand(B, L)
    # Zero-mean symmetric scaling [0.965, 1.035] avoids systematic wavenumber drift on experimental targets
    alpha = 1.0 + (torch.rand(B, 1, device=device) * 0.070 - 0.035) * strength  # mean=1.000, [0.965, 1.035]
    shift = (torch.rand(B, 1, device=device) * 0.024 - 0.012) * strength        # mean=0.000, ~+-21 cm^-1 on 3600 span
    # Smooth local anharmonic warp (8 random knots -> cubic/linear interpolation)
    knots = (torch.randn(B, 1, 8, device=device) * 0.004 * strength)
    local_warp = F.interpolate(knots, size=L, mode="linear", align_corners=True).squeeze(1)
    # Scaling centered at low wavenumber (left edge u=-1 corresponds to ~400 cm^-1, where nu_0 is small)
    u_phys = (u + 1.0) * 0.5  # [0, 1]
    u_warped = (u_phys / alpha.clamp(0.92, 1.08)) * 2.0 - 1.0 + shift + local_warp
    grid = torch.stack([u_warped, torch.zeros_like(u_warped)], dim=-1).unsqueeze(1)  # (B, 1, L, 2)
    y = F.grid_sample(
        y.view(B, 1, 1, L), grid, mode="bilinear", padding_mode="border", align_corners=True
    ).view(B, L)

    # 2. Variable instrument & condensed-phase broadening (mixture of 3 sigmas per sample)
    # Fast vectorized random blend of sigma in {0.8, 1.8, 3.5} bins (on 1024-bin ~ 3, 6.5, 12.5 cm^-1)
    s1 = gaussian_smooth_1d(y, 0.9 * strength)
    s2 = gaussian_smooth_1d(y, 2.0 * strength)
    s3 = gaussian_smooth_1d(y, 3.8 * strength)
    w_br = torch.rand(B, 4, device=device)
    w_br[:, 0] *= 0.6  # allow keeping sharp spectra too
    w_br = w_br / (w_br.sum(dim=1, keepdim=True) + 1e-8)
    y = (
        w_br[:, 0:1] * y
        + w_br[:, 1:2] * s1
        + w_br[:, 2:3] * s2
        + w_br[:, 3:4] * s3
    )

    # 3. Beer-Lambert optical saturation (1 - exp(-beta * y)) / (1 - exp(-beta)) & power compression
    y = norm01_batch(y)
    if modality == "ir":
        # IR strongly exhibits transmittance->absorptance saturation (beta up to 10)
        apply_sat = (torch.rand(B, 1, device=device) < 0.85).float()
        beta = torch.exp(torch.rand(B, 1, device=device) * math.log(12.0 / 0.5) + math.log(0.5)) * strength
        y_sat = (1.0 - torch.exp(-beta * y)) / (1.0 - torch.exp(-beta) + 1e-6)
        gamma = (0.45 + 0.55 * torch.rand(B, 1, device=device))
        y_pow = y.clamp_min(1e-6).pow(gamma)
        pick_pow = (torch.rand(B, 1, device=device) < 0.35).float()
        y_nl = pick_pow * y_pow + (1.0 - pick_pow) * y_sat
        y = apply_sat * y_nl + (1.0 - apply_sat) * y
    else:
        # Raman has milder dynamic-range compression & occasional peak redistribution
        apply_sat = (torch.rand(B, 1, device=device) < 0.55).float()
        gamma = 0.60 + 0.60 * torch.rand(B, 1, device=device)
        y = apply_sat * y.clamp_min(1e-6).pow(gamma) + (1.0 - apply_sat) * y

    # 4. Wavenumber-dependent excitation/detector response envelope + smooth intensity redistribution
    a1 = (torch.randn(B, 1, device=device) * 0.55 * strength).clamp(-1.2, 1.2)
    a2 = (torch.randn(B, 1, device=device) * 0.35 * strength).clamp(-0.8, 0.8)
    env_knots = torch.randn(B, 1, 6, device=device) * 0.25 * strength
    env_local = F.interpolate(env_knots, size=L, mode="linear", align_corners=True).squeeze(1)
    envelope = torch.exp((a1 * u + a2 * (u ** 2 - 0.33) + env_local).clamp(-1.5, 1.5))
    y = norm01_batch(y * envelope)

    # 5. Smooth fluorescence/scattering baseline drift + elevated floor + detector noise
    has_base = (torch.rand(B, 1, device=device) < 0.75).float()
    base_amp = (torch.rand(B, 1, device=device) * 0.14 * strength) * has_base
    c0 = torch.rand(B, 1, device=device)
    c1 = torch.randn(B, 1, device=device) * 0.5
    center = torch.rand(B, 1, device=device) * 2.0 - 1.0
    width = 0.25 + torch.rand(B, 1, device=device) * 0.65
    hump = torch.exp(-0.5 * ((u - center) / width) ** 2)
    baseline = F.relu(c0 * 0.3 + c1 * 0.2 * u + hump)
    baseline = baseline / (baseline.amax(dim=-1, keepdim=True) + 1e-6) * base_amp

    noise_std = torch.rand(B, 1, device=device) * 0.022 * strength
    noise = torch.randn_like(y) * noise_std
    y = (y + baseline + noise).clamp(0.0, 1.5)
    return norm01_batch(y)


def derivatives_1d(x: torch.Tensor):
    d1 = F.pad(x[:, 1:] - x[:, :-1], (1, 0))
    d2 = F.pad(x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2], (1, 1))
    return d1, d2


def peak_importance_weights(target: torch.Tensor) -> torch.Tensor:
    d1, d2 = derivatives_1d(target)
    def nrm(a):
        return a.abs() / (a.abs().amax(dim=-1, keepdim=True) + 1e-8)
    return 1.0 + nrm(target) + 0.5 * nrm(d1) + 0.5 * nrm(d2)


def masked_pearson_loss(pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    if mask is None:
        px = pred - pred.mean(dim=-1, keepdim=True)
        tx = target - target.mean(dim=-1, keepdim=True)
        num = (px * tx).sum(dim=-1)
        den = torch.sqrt((px.square().sum(dim=-1) + 1e-8) * (tx.square().sum(dim=-1) + 1e-8))
        return 1.0 - (num / den)
    m = mask.float()
    cnt = m.sum(dim=-1, keepdim=True).clamp_min(1.0)
    pm = (pred * m).sum(dim=-1, keepdim=True) / cnt
    tm = (target * m).sum(dim=-1, keepdim=True) / cnt
    px = (pred - pm) * m
    tx = (target - tm) * m
    num = (px * tx).sum(dim=-1)
    den = torch.sqrt((px.square().sum(dim=-1) + 1e-8) * (tx.square().sum(dim=-1) + 1e-8))
    return 1.0 - (num / den)


def composite_spectral_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    l1_frac: float = 0.6,
    r2_weight: float = 0.005,
    shape_weight: float = 0.02,
    corr_weight: float = 0.0,
    ms_weight: float = 0.0,
    ms_sigmas: tuple = (2.0, 5.0),
) -> torch.Tensor:
    """Composite spectral reconstruction loss supporting optional masks & multi-scale peak alignment."""
    p = pred.float()
    y = target.float()
    err = p - y
    elastic = l1_frac * err.abs() + (1.0 - l1_frac) * err.square()

    if mask is not None:
        m = mask.float()
        cnt = m.sum(dim=-1).clamp_min(1.0)
        loss = (elastic * m).sum(dim=-1) / cnt
        if r2_weight > 0:
            ym = (y * m).sum(dim=-1, keepdim=True) / cnt.unsqueeze(-1)
            yvar = (((y - ym) * m).square().sum(dim=-1) / cnt).clamp_min(1e-5)
            mse = ((err.square()) * m).sum(dim=-1) / cnt
            loss = loss + r2_weight * (mse / yvar)
    else:
        loss = elastic.mean(dim=-1)
        if r2_weight > 0:
            yvar = y.var(dim=-1, unbiased=False).clamp_min(1e-5)
            loss = loss + r2_weight * (err.square().mean(dim=-1) / yvar)

    if shape_weight > 0:
        dp, d2p = derivatives_1d(p)
        dy, d2y = derivatives_1d(y)
        if mask is not None:
            m = mask.float()
            cnt = m.sum(dim=-1).clamp_min(1.0)
            sh = (((dp - dy).abs() + 0.5 * (d2p - d2y).abs()) * m).sum(dim=-1) / cnt
        else:
            sh = (dp - dy).abs().mean(dim=-1) + 0.5 * (d2p - d2y).abs().mean(dim=-1)
        loss = loss + shape_weight * sh

    if corr_weight > 0:
        loss = loss + corr_weight * masked_pearson_loss(p, y, mask=mask)

    if ms_weight > 0:
        ms_acc = 0.0
        for s in ms_sigmas:
            sp = gaussian_smooth_1d(p, s)
            sy = gaussian_smooth_1d(y, s)
            if mask is not None:
                m = mask.float()
                ms_acc = ms_acc + ((sp - sy).abs() * m).sum(dim=-1) / m.sum(dim=-1).clamp_min(1.0)
            else:
                ms_acc = ms_acc + (sp - sy).abs().mean(dim=-1)
        loss = loss + ms_weight * (ms_acc / len(ms_sigmas))

    return loss.mean()
