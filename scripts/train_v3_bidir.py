"""Probe A3: Unified Bidirectional VibraTrans-v3 (SF-DiT, ONE single 22.4M model for BOTH IR->Raman & Raman->IR)
with Domain-Conditioned PhysAug + Cycle-Consistency Regularization!

Tests whether a single bidirectional operator (half the deployment footprint of separate IR/Raman models):
  1. Matches or surpasses separate directional models on ViBench-Full (IR->Ra & Ra->IR), NIST-481 Zero-Shot,
     and SDBS-Strict SpecAdapt.
  2. Delivers sharper single-model bidirectional cycle-consistency conformal uncertainty (Spearman rho & 95% coverage).
"""
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from torch.utils.data import DataLoader

V3_CODE = Path(__file__).resolve().parent
V3_CAMP = V3_CODE.parent
ROOT = V3_CAMP.parent.parent
V2_CAMP = ROOT / "campaigns/vibratrans_v2_experimental_20261210"
sys.path.insert(0, str(V3_CODE))
sys.path.insert(0, str(V2_CAMP / "code"))

from metrics_v2 import norm01_np, optimal_peak_matching_f1, per_sample_spectral_metrics, summarize_metrics
from model_v3 import VibraTransV3, composite_spectral_loss_v3, count_parameters, default_wavenumbers
from physics_aug import apply_phys_aug_gpu, peak_importance_weights
from train_v2 import PairedSpectralDataset, configure_runtime, load_dataset_spec, predict_dataset, update_ema
from train_v3 import eval_experimental_suite


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--cyc-weight", type=float, default=0.04)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    configure_runtime()
    device = args.device
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    spec = load_dataset_spec("vibench_full")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ir_raw = np.load(spec["data_dir"] / "ir.npy", mmap_mode="r")
    ra_raw = np.load(spec["data_dir"] / "raman.npy", mmap_mode="r")
    parts = np.load(spec["split_file"])
    tr_idx, va_idx, te_idx = parts["train"], parts["val"], parts["test"]

    train_ds = PairedSpectralDataset(ir_raw, ra_raw, tr_idx)
    val_ir, val_ra = norm01_np(ir_raw[va_idx]), norm01_np(ra_raw[va_idx])
    test_ir, test_ra = norm01_np(ir_raw[te_idx]), norm01_np(ra_raw[te_idx])

    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=(device == "cuda"))
    wn = default_wavenumbers(1024)

    model = VibraTransV3(
        source_length=1024, target_length=1024, src_wavenumbers=wn, tgt_wavenumbers=wn,
        width=384, depth=8, heads=6, patch_size=8, stem_dim=64,
        ffn_hidden=800, spec_dim=192, spec_groups=6, spec_modes=32, adaln_rank=64,
        dropout=0.02,
    ).to(device)
    tot_p, _ = count_parameters(model)
    print(f"[Bidir-VibraTransV3 SF-DiT] seed={args.seed} epochs={args.epochs} cyc={args.cyc_weight} | TOTAL params (BOTH dirs)={tot_p:,}", flush=True)

    ema_model = copy.deepcopy(model).eval()
    for prm in ema_model.parameters():
        prm.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lr_lambda=lambda e: (e + 1) / 5.0 if e < 5 else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (e - 5) / max(args.epochs - 5, 1))),
    )

    best_score = -1e9
    best_meta = {}
    t_start = time.time()

    for epoch in range(args.epochs):
        model.train()
        ep_losses = []
        ep_tic = time.time()
        use_cyc = (args.cyc_weight > 0) and (epoch >= 15)

        for x_ir, x_ra in loader:
            x_ir = x_ir.to(device, non_blocking=True)
            x_ra = x_ra.to(device, non_blocking=True)
            B = len(x_ir)
            half = B // 2
            dom = torch.zeros(B, dtype=torch.long, device=device)
            dom[half:] = 1

            ir_in = x_ir.clone()
            ra_in = x_ra.clone()
            if half > 0:
                ir_in[half:] = apply_phys_aug_gpu(x_ir[half:], modality="ir", strength=1.0)
                ra_in[half:] = apply_phys_aug_gpu(x_ra[half:], modality="raman", strength=1.0)

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                # Direction 1: IR -> Raman (target_mode = 2)
                pred_ra = model.predict(ir_in, target_mode=2, domain_id=dom, clamp_output=False)
                loss_i2r = composite_spectral_loss_v3(
                    pred_ra, x_ra, l1_frac=0.60, r2_weight=0.005, shape_weight=0.02,
                    corr_weight=0.02, ms_weight=0.04, fft_weight=0.025,
                )
                # Direction 2: Raman -> IR (target_mode = 0)
                pred_ir = model.predict(ra_in, target_mode=0, domain_id=dom, clamp_output=False)
                loss_r2i = composite_spectral_loss_v3(
                    pred_ir, x_ir, l1_frac=0.65, r2_weight=0.005, shape_weight=0.02,
                    corr_weight=0.02, ms_weight=0.04, fft_weight=0.025,
                )
                loss = 0.5 * (loss_i2r + loss_r2i)

                # Auxiliary CFM velocity on clean subset (both directions!)
                if half > 0:
                    dom0 = torch.zeros(half, dtype=torch.long, device=device)
                    t1 = torch.rand(half, device=device)
                    xt1 = (1.0 - t1[:, None]) * x_ir[:half] + t1[:, None] * x_ra[:half]
                    v1, _ = model.forward_velocity(xt1, t1, x_ir[:half], target_mode=2, domain_id=dom0)
                    ev1 = v1.float() - (x_ra[:half] - x_ir[:half]).float()
                    vl1 = ((0.6 * ev1.abs() + 0.4 * ev1.square()) * peak_importance_weights(x_ra[:half])).mean()

                    t2 = torch.rand(half, device=device)
                    xt2 = (1.0 - t2[:, None]) * x_ra[:half] + t2[:, None] * x_ir[:half]
                    v2, _ = model.forward_velocity(xt2, t2, x_ra[:half], target_mode=0, domain_id=dom0)
                    ev2 = v2.float() - (x_ir[:half] - x_ra[:half]).float()
                    vl2 = ((0.6 * ev2.abs() + 0.4 * ev2.square()) * peak_importance_weights(x_ir[:half])).mean()
                    loss = loss + 0.05 * (vl1 + vl2)

                    # Self-supervised cycle consistency on a 128-sample slice (backprop through cycle!)
                    nc = min(128, half)
                    if use_cyc and nc > 0:
                        dom_c = torch.zeros(nc, dtype=torch.long, device=device)
                        cyc_ir = model.predict(pred_ra[:nc].clamp(0.0, 1.0), target_mode=0, domain_id=dom_c, clamp_output=False)
                        cyc_ra = model.predict(pred_ir[:nc].clamp(0.0, 1.0), target_mode=2, domain_id=dom_c, clamp_output=False)
                        l_cyc = 0.5 * ((cyc_ir - x_ir[:nc]).abs().mean() + (cyc_ra - x_ra[:nc]).abs().mean())
                        loss = loss + args.cyc_weight * l_cyc

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            update_ema(ema_model, model, decay=0.9995)
            ep_losses.append(float(loss.detach()))

        sched.step()
        if (epoch + 1) == 1 or (epoch + 1) % 5 == 0 or (epoch + 1) == args.epochs:
            for kind, m_eval in [("raw", model), ("ema", ema_model)]:
                vp_r = predict_dataset(m_eval, val_ir, target_mode=2, domain_id=0, device=device)
                vp_i = predict_dataset(m_eval, val_ra, target_mode=0, domain_id=0, device=device)
                mr = summarize_metrics(per_sample_spectral_metrics(vp_r, val_ra), vp_r, val_ra)
                mi = summarize_metrics(per_sample_spectral_metrics(vp_i, val_ir), vp_i, val_ir)
                sc = 0.5 * (mr["r2"] + mi["r2"]) - 5.0 * (mr["mae"] + mi["mae"])
                if sc > best_score:
                    best_score = sc
                    best_meta = {"epoch": epoch + 1, "kind": kind, "val_ir2ra": mr, "val_ra2ir": mi}
                    torch.save({"model_state_dict": {k: v.cpu() for k, v in m_eval.state_dict().items()}, "params": tot_p, "best": best_meta}, out_dir / "best.pt")
            print(
                f"Ep {epoch+1:3d}/{args.epochs} | loss={np.mean(ep_losses):.5f} | best={best_meta['kind']}@{best_meta['epoch']} "
                f"IR->Ra R2={best_meta['val_ir2ra']['r2']:.4f} MAE={best_meta['val_ir2ra']['mae']:.5f} | "
                f"Ra->IR R2={best_meta['val_ra2ir']['r2']:.4f} MAE={best_meta['val_ra2ir']['mae']:.5f} ({time.time()-ep_tic:.1f}s)",
                flush=True,
            )

    ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    tp_r = predict_dataset(model, test_ir, target_mode=2, domain_id=0, device=device)
    tp_i = predict_dataset(model, test_ra, target_mode=0, domain_id=0, device=device)
    tr_sum = summarize_metrics(per_sample_spectral_metrics(tp_r, test_ra), tp_r, test_ra)
    ti_sum = summarize_metrics(per_sample_spectral_metrics(tp_i, test_ir), tp_i, test_ir)
    print(f"[TEST BIDIR] IR->Ra R2={tr_sum['r2']:.4f} peakR2={tr_sum['peak_region_r2']:.4f} MAE={tr_sum['mae']:.5f}", flush=True)
    print(f"[TEST BIDIR] Ra->IR R2={ti_sum['r2']:.4f} peakR2={ti_sum['peak_region_r2']:.4f} MAE={ti_sum['mae']:.5f}", flush=True)

    # Single-model cycle uncertainty audit!
    cyc_ir = predict_dataset(model, tp_r, target_mode=0, domain_id=0, device=device)
    cyc_ra = predict_dataset(model, tp_i, target_mode=2, domain_id=0, device=device)
    rho_i2r = float(spearmanr(np.abs(cyc_ir - test_ir).mean(axis=1), np.abs(tp_r - test_ra).mean(axis=1))[0])
    rho_r2i = float(spearmanr(np.abs(cyc_ra - test_ra).mean(axis=1), np.abs(tp_i - test_ir).mean(axis=1))[0])
    print(f"[BIDIR 1-MODEL CYCLE UNC] Spearman rho: IR->Ra={rho_i2r:.4f} | Ra->IR={rho_r2i:.4f}", flush=True)

    exp_ir = eval_experimental_suite(model, "ir", args.seed, device, out_dir / "exp_ir")
    exp_ra = eval_experimental_suite(model, "raman", args.seed, device, out_dir / "exp_ra")

    summary = {
        "arch": "Bidir_VibraTransV3_SFDiT",
        "params": tot_p,
        "best_selection": best_meta,
        "test_ir2ra": tr_sum,
        "test_ra2ir": ti_sum,
        "cycle_unc_rho": {"ir2ra": rho_i2r, "ra2ir": rho_r2i},
        "experimental_ir": exp_ir,
        "experimental_raman": exp_ra,
        "total_seconds": time.time() - t_start,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[DONE] Saved {out_dir / 'summary.json'} in {summary['total_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
