"""Unit tests for the VibraFM package (CPU-safe, deterministic)."""
from pathlib import Path

import numpy as np
import torch

from vibrafm import (
    VibraFM,
    VibraTransV3,
    apply_phys_aug_gpu,
    composite_spectral_loss_v3,
    compute_fixed_point_uncertainty,
    confidence_gate_weight,
    count_parameters,
    default_wavenumbers,
    peak_region_r2,
    pointwise_conformal_envelope,
    split_conformal_mae,
)
from vibrafm.cli import run_demo


def test_vibrafm_alias_and_parameter_budget():
    assert VibraFM is VibraTransV3
    wn = default_wavenumbers(1024)
    m = VibraFM(
        source_length=1024,
        target_length=1024,
        src_wavenumbers=wn,
        tgt_wavenumbers=wn,
        width=384,
        depth=8,
        heads=6,
        patch_size=8,
        stem_dim=64,
        ffn_hidden=800,
        spec_dim=192,
        spec_groups=6,
        spec_modes=32,
        adaln_rank=64,
    )
    tot, _ = count_parameters(m)
    assert tot == 22_413_186


def test_same_grid_and_cross_grid_forward_and_velocity():
    torch.manual_seed(0)
    wn = default_wavenumbers(128)
    m = VibraFM(
        128, 128, wn, wn,
        width=64, depth=2, heads=4, patch_size=8,
        stem_dim=32, ffn_hidden=128, spec_dim=32, spec_groups=2, spec_modes=8, adaln_rank=16,
    ).eval()
    x = torch.rand(4, 128)
    y_hat = m.predict(x, target_mode=2)
    assert y_hat.shape == (4, 128)
    vel, _ = m.forward_velocity(x, torch.zeros(4), x, target_mode=2)
    assert vel.shape == (4, 128)
    loss = composite_spectral_loss_v3(y_hat, torch.rand(4, 128))
    assert torch.isfinite(loss)

    wn_s = np.linspace(150.0, 1500.0, 96, dtype=np.float32)
    wn_t = np.linspace(400.0, 4000.0, 160, dtype=np.float32)
    cg = VibraFM(
        96, 160, wn_s, wn_t,
        width=64, depth=2, heads=4, patch_size=4,
        stem_dim=32, ffn_hidden=128, spec_dim=32, spec_groups=2, spec_modes=8, adaln_rank=16,
    ).eval()
    y_cg = cg.predict(torch.rand(3, 96), target_mode=0)
    assert y_cg.shape == (3, 160)


def test_phys_aug_and_peak_region_r2_threshold():
    x = torch.rand(6, 256)
    x_aug = apply_phys_aug_gpu(x, modality="ir", strength=1.0)
    assert x_aug.shape == x.shape
    assert torch.isfinite(x_aug).all()
    assert float(x_aug.min()) >= 0.0 and float(x_aug.max()) <= 1.0 + 1e-5

    # Exact verification of peak_region_r2 threshold y >= 0.05
    y = np.array([[0.0, 0.04, 0.06, 0.50, 1.00]], dtype=np.float64)
    p = np.array([[0.9, 0.90, 0.06, 0.50, 1.00]], dtype=np.float64)
    # Errors strictly below 0.05 must be excluded -> R^2 == 1.0
    assert np.isclose(peak_region_r2(p, y), 1.0)


def test_ufp_and_split_conformal_and_gate():
    torch.manual_seed(1)
    wn = default_wavenumbers(128)
    m = VibraFM(
        128, 128, wn, wn,
        width=64, depth=2, heads=4, patch_size=8,
        stem_dim=32, ffn_hidden=128, spec_dim=32, spec_groups=2, spec_modes=8, adaln_rank=16,
    ).eval()
    x = torch.rand(24, 128)
    y_hat, u_fp, u_bin = compute_fixed_point_uncertainty(m, m, x)
    assert y_hat.shape == (24, 128)
    assert u_fp.shape == (24,)
    assert u_bin.shape == (24, 128)

    rng = np.random.default_rng(0)
    u = rng.uniform(0.01, 0.1, size=200)
    err = u * rng.uniform(0.5, 2.0, size=200)
    res = split_conformal_mae(err, u, alpha=0.05, n_splits=50, seed=0)
    assert 0.92 <= res["empirical_coverage_mean"] <= 0.98

    pred = rng.uniform(0, 1, size=(120, 64))
    tgt = pred + rng.normal(0, 0.05, size=(120, 64))
    env = pointwise_conformal_envelope(pred, tgt, np.abs(pred - tgt) + 0.02, alpha=0.05, cap=0.55)
    assert float(env["halfwidth"].max()) <= 0.55 + 1e-9
    assert 0.90 <= env["pooled_bin_coverage"] <= 0.99

    g_in = confidence_gate_weight(np.array([0.005]), tau_95=0.02, lam_star=0.35)[0]
    g_ood = confidence_gate_weight(np.array([0.08]), tau_95=0.02, lam_star=0.35)[0]
    assert g_in > g_ood


def test_cli_demo_smoke(tmp_path: Path):
    rep = run_demo(tmp_path / "demo", device="cpu")
    assert rep["status"] == "ok"
    assert (tmp_path / "demo/demo_report.json").exists()
