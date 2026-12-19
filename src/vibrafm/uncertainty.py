"""Uncertainty quantification, fixed-point idempotence, and split-conformal calibration for VibraFM."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch


@torch.no_grad()
def compute_fixed_point_uncertainty(
    model_fwd: torch.nn.Module,
    model_bwd: torch.nn.Module,
    source: torch.Tensor,
    fwd_mode: int = 2,
    bwd_mode: int = 0,
    domain_id: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute forward prediction y_hat and target-manifold fixed-point residual u_FP.

    u_FP(x) = || T_fwd(T_bwd(y_hat)) - y_hat ||_1  (mean over wavenumber bins),
    together with the per-wavenumber residual |T_fwd(T_bwd(y_hat)) - y_hat|.
    """
    B = source.shape[0]
    dom_src = torch.full((B,), int(domain_id), dtype=torch.long, device=source.device)
    dom_clean = torch.zeros((B,), dtype=torch.long, device=source.device)

    y_hat = model_fwd.predict(source, target_mode=fwd_mode, domain_id=dom_src, clamp_output=True)
    x_cyc = model_bwd.predict(y_hat, target_mode=bwd_mode, domain_id=dom_clean, clamp_output=True)
    y_fp = model_fwd.predict(x_cyc, target_mode=fwd_mode, domain_id=dom_clean, clamp_output=True)

    u_fp_bin = torch.abs(y_fp - y_hat)
    u_fp = u_fp_bin.mean(dim=-1)
    return y_hat, u_fp, u_fp_bin


def split_conformal_mae(
    true_mae: np.ndarray,
    uncertainty: np.ndarray,
    alpha: float = 0.05,
    n_splits: int = 200,
    seed: int = 42,
    eps: float = 1e-8,
) -> Dict[str, float]:
    """Distribution-free split-conformal calibration for spectrum-level MAE upper bounds."""
    err = np.asarray(true_mae, dtype=np.float64)
    u = np.asarray(uncertainty, dtype=np.float64)
    n = len(err)
    n_cal = n // 2
    rng = np.random.default_rng(seed)

    covs, bounds = [], []
    q_level = min(1.0, np.ceil((1.0 - alpha) * (n_cal + 1)) / n_cal)
    for _ in range(n_splits):
        perm = rng.permutation(n)
        cal, ev = perm[:n_cal], perm[n_cal:]
        scores = err[cal] / (u[cal] + eps)
        q_hat = float(np.quantile(scores, q_level))
        upper = q_hat * (u[ev] + eps)
        covs.append(float(np.mean(err[ev] <= upper)))
        bounds.append(float(np.mean(upper)))

    return {
        "nominal_coverage": float(1.0 - alpha),
        "empirical_coverage_mean": float(np.mean(covs)),
        "empirical_coverage_sd": float(np.std(covs, ddof=1)),
        "mean_upper_bound": float(np.mean(bounds)),
    }


def pointwise_conformal_envelope(
    pred: np.ndarray,
    target: np.ndarray,
    u_fp_bin: np.ndarray,
    alpha: float = 0.05,
    seed: int = 7,
    smooth_window: int = 11,
    cap: float = 0.55,
) -> Dict[str, np.ndarray | float]:
    """Wavenumber-resolved locally adaptive marginal split-conformal envelope (Fig. 6e).

    Local per-bin scale: s_i(v) = 0.45 * u_FP(i) + 0.55 * smooth_11(u_FP_bin(i, v)) + 1e-4,
    half-width: min(cap, q_bin * s_i(v)), targeting marginal per-bin coverage (distinct from
    spectrum-level MAE coverage in `split_conformal_mae`).
    """
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    u_bin = np.asarray(u_fp_bin, dtype=np.float64)
    u_global = u_bin.mean(axis=1)

    kern = np.ones(smooth_window, dtype=np.float64) / float(smooth_window)
    u_smooth = np.apply_along_axis(lambda a: np.convolve(a, kern, mode="same"), 1, u_bin)
    scale_bin = 0.45 * u_global[:, None] + 0.55 * u_smooth + 1e-4

    n = len(pred)
    perm = np.random.default_rng(seed).permutation(n)
    cal_i, eval_i = perm[: n // 2], perm[n // 2 :]

    cal_scores = np.abs(pred[cal_i] - target[cal_i]) / scale_bin[cal_i]
    q_bin = float(np.quantile(cal_scores, 1.0 - alpha))
    halfwidth = np.clip(q_bin * scale_bin, 0.0, cap)
    pooled_bin_cov = float(np.mean(np.abs(pred[eval_i] - target[eval_i]) <= halfwidth[eval_i]))

    return {
        "q_bin": q_bin,
        "halfwidth": halfwidth,
        "eval_indices": eval_i,
        "pooled_bin_coverage": pooled_bin_cov,
    }


def confidence_gate_weight(
    u_fp: np.ndarray,
    tau_95: float,
    lam_star: float = 0.35,
    scale: float | None = None,
) -> np.ndarray:
    """Monotonic sigmoid confidence gate calibrated solely on in-domain calibration u_FP."""
    u = np.asarray(u_fp, dtype=np.float64)
    s = float(scale) if scale is not None else max(0.25 * float(tau_95), 1e-6)
    z = np.clip((float(tau_95) - u) / s, -40.0, 40.0)
    gate = 1.0 / (1.0 + np.exp(-z))
    return float(lam_star) * gate
