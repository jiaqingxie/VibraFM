"""Command-line interface for VibraFM."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .metrics import norm01_np, per_sample_spectral_metrics, summarize_metrics
from .model import VibraFM, composite_spectral_loss_v3, count_parameters, default_wavenumbers
from .physics_aug import apply_phys_aug_gpu
from .uncertainty import compute_fixed_point_uncertainty, pointwise_conformal_envelope, split_conformal_mae


def _synthetic_spectra(n: int, length: int = 256, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    grid = np.linspace(0.0, 1.0, length, dtype=np.float32)
    ir = np.zeros((n, length), dtype=np.float32)
    ra = np.zeros((n, length), dtype=np.float32)
    for i in range(n):
        n_peaks = int(rng.integers(3, 7))
        centers = rng.uniform(0.08, 0.92, size=n_peaks)
        widths = rng.uniform(0.015, 0.035, size=n_peaks)
        amp_ir = rng.uniform(0.25, 1.0, size=n_peaks)
        amp_ra = np.clip(0.35 * amp_ir + rng.uniform(0.1, 0.7, size=n_peaks), 0.1, 1.0)
        for c, w, a1, a2 in zip(centers, widths, amp_ir, amp_ra):
            prof = np.exp(-0.5 * ((grid - c) / w) ** 2)
            ir[i] += a1 * prof
            ra[i] += a2 * prof
    return norm01_np(ir), norm01_np(ra)


def run_demo(output_dir: Path, device: str = "cpu") -> dict:
    """Offline synthetic CPU smoke test verifying VibraFM, PhysAug, SpecAdapt, u_FP, and conformal calibration."""
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    np.random.seed(0)

    length = 256
    wn = default_wavenumbers(length)
    ir_np, ra_np = _synthetic_spectra(48, length=length, seed=42)
    x_tr = torch.from_numpy(ir_np[:32]).to(device)
    y_tr = torch.from_numpy(ra_np[:32]).to(device)
    x_ev = torch.from_numpy(ir_np[32:]).to(device)
    y_ev_np = ra_np[32:]

    model = VibraFM(
        source_length=length,
        target_length=length,
        src_wavenumbers=wn,
        tgt_wavenumbers=wn,
        width=96,
        depth=2,
        heads=4,
        patch_size=8,
        stem_dim=32,
        ffn_hidden=192,
        spec_dim=48,
        spec_groups=3,
        spec_modes=12,
        adaln_rank=16,
        dropout=0.0,
    ).to(device)
    tot_params, _ = count_parameters(model)

    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    model.train()
    for step in range(4):
        x_aug = apply_phys_aug_gpu(x_tr, modality="ir", strength=0.6) if step % 2 == 1 else x_tr
        dom = torch.full((len(x_tr),), step % 2, dtype=torch.long, device=device)
        pred = model.predict(x_aug, target_mode=2, domain_id=dom, clamp_output=False)
        loss = composite_spectral_loss_v3(pred, y_tr)
        opt.zero_grad()
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        pred_ev, u_fp, u_fp_bin = compute_fixed_point_uncertainty(model, model, x_ev, fwd_mode=2, bwd_mode=0, domain_id=0)

    pred_np = pred_ev.cpu().numpy()
    u_np = u_fp.cpu().numpy()
    u_bin_np = u_fp_bin.cpu().numpy()
    metrics = summarize_metrics(per_sample_spectral_metrics(pred_np, y_ev_np), pred_np, y_ev_np)
    mae_per_sample = np.abs(pred_np - y_ev_np).mean(axis=1)
    conf_mae = split_conformal_mae(mae_per_sample, u_np, alpha=0.05, n_splits=20, seed=0)
    conf_bin = pointwise_conformal_envelope(pred_np, y_ev_np, u_bin_np, alpha=0.05, seed=0)

    # Verify asymmetric Cross-Grid Physical Wavenumber Decoder forward pass
    wn_src = np.linspace(150.0, 1500.0, 128, dtype=np.float32)
    wn_tgt = np.linspace(400.0, 4000.0, 192, dtype=np.float32)
    cg_model = VibraFM(
        source_length=128,
        target_length=192,
        src_wavenumbers=wn_src,
        tgt_wavenumbers=wn_tgt,
        width=64,
        depth=2,
        heads=4,
        patch_size=4,
        stem_dim=32,
        ffn_hidden=128,
        spec_dim=32,
        spec_groups=2,
        spec_modes=8,
        adaln_rank=16,
    ).to(device).eval()
    with torch.no_grad():
        cg_out = cg_model.predict(torch.rand(4, 128, device=device), target_mode=0)

    report = {
        "status": "ok",
        "device": device,
        "demo_params": int(tot_params),
        "pred_shape": list(pred_np.shape),
        "cross_grid_output_shape": list(cg_out.shape),
        "synthetic_metrics": {k: float(v) for k, v in metrics.items()},
        "split_conformal_mae": conf_mae,
        "pointwise_bin_coverage": float(conf_bin["pooled_bin_coverage"]),
        "note": "Offline synthetic workflow verification only; scores are not paper benchmarks.",
    }
    (output_dir / "demo_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(prog="vibrafm", description="VibraFM command-line interface")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_demo = sub.add_parser("demo", help="Run a fast offline CPU workflow verification demo")
    p_demo.add_argument("--output-dir", type=Path, default=Path("outputs/synthetic-demo"))
    p_demo.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.cmd == "demo":
        run_demo(args.output_dir, device=args.device)


if __name__ == "__main__":
    main()
