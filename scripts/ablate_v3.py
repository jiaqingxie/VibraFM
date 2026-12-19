"""Architectural Component Ablation Engine for VibraTrans-v3 (SF-DiT).

Isolates the exact marginal contribution of each architectural innovation on:
  1. ViBench-Full (seed=0, 65 epochs covering Ep 50-60 EMA peak, PhysAug=True, + NIST-481 zero-shot):
       - no_rfft_branch (parameter-matched ~22.4M by increasing ffn_hidden to 1184, disables SpectralFourierBranch1D)
       - no_phys_wn     (disables Continuous Physical nu-RoPE + WavenumberFourierEmbed -> discrete index RoPE)
       - no_fft_loss    (sets fft_weight=0.0, keeping full SF-DiT architecture)
  2. RRUFF-Processed (specimen + species, IR->Ra & Ra->IR, 2 seeds):
       - no_overlap_prior (disables physical overlap resampling prior while keeping Cross-Grid Attention + SF-DiT)
       - no_rfft_branch   (disables 1D Spectral-Fourier branch while keeping Cross-Grid Attention + Overlap Prior)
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
from rruff_v3_4seed import predict_v3_np, spectral_augment_asymmetric
from train_v2 import PairedSpectralDataset, configure_runtime, load_dataset_spec, predict_dataset, update_ema


def run_vibench_ablation(source: str, variant: str, device: str, epochs: int = 65, seed: int = 0):
    configure_runtime()
    torch.manual_seed(seed); np.random.seed(seed)
    if device == "cuda": torch.cuda.manual_seed_all(seed)

    spec = load_dataset_spec("vibench_full")
    target = "raman" if source == "ir" else "ir"
    target_mode = 2 if source == "ir" else 0
    dropout = 0.0 if source == "ir" else 0.05
    l1_frac = 0.60 if source == "ir" else 0.65

    src_raw = np.load(spec["data_dir"] / f"{source}.npy", mmap_mode="r")
    tgt_raw = np.load(spec["data_dir"] / f"{target}.npy", mmap_mode="r")
    parts = np.load(spec["split_file"])
    tr_idx, va_idx, te_idx = parts["train"], parts["val"], parts["test"]
    wn = default_wavenumbers(1024)

    train_ds = PairedSpectralDataset(src_raw, tgt_raw, tr_idx)
    val_src, val_tgt = norm01_np(src_raw[va_idx]), norm01_np(tgt_raw[va_idx])
    test_src, test_tgt = norm01_np(src_raw[te_idx]), norm01_np(tgt_raw[te_idx])
    loader = DataLoader(train_ds, batch_size=512, shuffle=True, num_workers=4, pin_memory=(device == "cuda"))

    use_spec = (variant != "no_rfft_branch")
    use_phys_wn = (variant != "no_phys_wn")
    fft_weight = 0.0 if variant == "no_fft_loss" else 0.025
    # Parameter-compensate FFN when removing the rFFT branch so total params stay matched ~22.4M!
    ffn_hidden = 1184 if not use_spec else 800

    model = VibraTransV3(
        1024, 1024, wn, wn, width=384, depth=8, heads=6, patch_size=8, stem_dim=64,
        ffn_hidden=ffn_hidden, spec_dim=192, spec_groups=6, spec_modes=32, adaln_rank=64,
        dropout=dropout, use_spec_branch=use_spec, use_phys_wn=use_phys_wn,
    ).to(device)
    tot_p, _ = count_parameters(model)
    print(f"\n[ABLATE VB {source} | {variant}] params={tot_p:,} use_spec={use_spec} use_phys_wn={use_phys_wn} fft={fft_weight}", flush=True)

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-4, weight_decay=1e-4)
    # Use exact same 100-ep cosine schedule evaluated up to `epochs` (so Ep 1..65 match full run identically!)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda e: (e + 1) / 5.0 if e < 5 else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (e - 5) / 95.0))
    )

    base_tasks = json.loads((ROOT / "campaigns/vibratrans_upgrade_20261030/base_tasks.json").read_text())
    sel_ref = base_tasks[f"vibench_full_vibradit_{source}_seed{seed}"]["selection_reference"]
    best_sc, best_st, best_meta = float("inf"), None, {}
    t0 = time.time()

    for ep in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            B = len(xb); half = B // 2
            dom = torch.zeros(B, dtype=torch.long, device=device)
            dom[half:] = 1
            xb_in = xb.clone()
            xb_in[half:] = apply_phys_aug_gpu(xb[half:], modality=source, strength=1.0)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                pred = model.predict(xb_in, target_mode=target_mode, domain_id=dom, clamp_output=False)
                loss = composite_spectral_loss_v3(
                    pred, yb, l1_frac=l1_frac, r2_weight=0.005, shape_weight=0.02,
                    corr_weight=0.02, ms_weight=0.04, fft_weight=fft_weight,
                )
                t_rnd = torch.rand(half, device=device)
                xc, yc = xb[:half], yb[:half]
                xt = (1.0 - t_rnd[:, None]) * xc + t_rnd[:, None] * yc
                vel, _ = model.forward_velocity(xt, t_rnd, xc, target_mode=target_mode, domain_id=torch.zeros(half, dtype=torch.long, device=device))
                ev = vel.float() - (yc - xc).float()
                loss = loss + 0.1 * ((0.6 * ev.abs() + 0.4 * ev.square()) * peak_importance_weights(yc)).mean()
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            update_ema(ema_model, model, 0.9995)
        sched.step()
        if (ep + 1) % 5 == 0 or (ep + 1) == epochs:
            for kind, me in [("raw", model), ("ema", ema_model)]:
                vp = predict_dataset(me, val_src, target_mode, domain_id=0, device=device)
                vm = summarize_metrics(per_sample_spectral_metrics(vp, val_tgt), vp, val_tgt)
                sc = max(vm["mae"] / sel_ref["mae"], (1.0 - vm["r2"]) / max(1.0 - sel_ref["r2"], 1e-10))
                if sc < best_sc:
                    best_sc, best_meta = sc, {"epoch": ep + 1, "kind": kind, "val": vm}
                    best_st = copy.deepcopy({k: v.cpu() for k, v in me.state_dict().items()})
            if (ep + 1) in (25, 45, 50, 55, 60, epochs):
                print(f"  Ep {ep+1:2d}/{epochs} | best={best_meta['kind']}@{best_meta['epoch']} val R2={best_meta['val']['r2']:.4f} MAE={best_meta['val']['mae']:.5f}", flush=True)

    model.load_state_dict({k: v.to(device) for k, v in best_st.items()}); model.eval()
    tp = predict_dataset(model, test_src, target_mode, domain_id=0, device=device)
    ts = summarize_metrics(per_sample_spectral_metrics(tp, test_tgt), tp, test_tgt)

    nist_s = None
    if source == "ir":
        dn = V2_CAMP / "data/nist_exp_ir"
        eir = norm01_np(np.load(dn / "exp_ir.npy")); dra = norm01_np(np.load(dn / "dft_raman.npy"))
        wn_n = np.load(dn / "wavenumbers_nominal.npy"); u_idx = np.load(dn / "splits.npz")["unseen_test"]
        pn = predict_dataset(model, eir[u_idx], target_mode=2, domain_id=1, device=device)
        nist_s = summarize_metrics(per_sample_spectral_metrics(pn, dra[u_idx]), pn, dra[u_idx])
        _, _, f1 = optimal_peak_matching_f1(pn, dra[u_idx], wn_n, tol_cm1=20.0)
        nist_s["peak_f1_20"] = float(np.nanmean(f1))

    print(f"  [DONE {source} {variant}] TEST R2={ts['r2']:.4f} peakR2={ts['peak_region_r2']:.4f} MAE={ts['mae']:.5f}" + (f" | NIST R2={nist_s['r2']:+.4f} F1={nist_s['peak_f1_20']:.4f}" if nist_s else ""), flush=True)
    return {"variant": variant, "source": source, "params": tot_p, "best": best_meta, "test": ts, "nist_481_dom1": nist_s, "seconds": time.time() - t0}


def run_rruff_ablation(device: str):
    print("\n================ RRUFF CROSS-GRID & FOURIER COMPONENT ABLATION ================", flush=True)
    d_rp = V2_CAMP / "data/rruff_processed"
    r_ir = np.load(d_rp / "ir_native.npy").astype(np.float32)
    r_ra = np.load(d_rp / "raman_native.npy").astype(np.float32)
    wn_ir = np.load(d_rp / "ir_wavenumbers.npy").astype(np.float32)
    wn_ra = np.load(d_rp / "raman_wavenumbers.npy").astype(np.float32)
    sp_rp = np.load(d_rp / "splits.npz")

    out = {}
    for variant, use_spec, use_ov, use_pwn in [
        ("no_overlap_prior", True, False, True),
        ("no_rfft_branch", False, True, True),
        ("no_phys_wn", True, True, False),
    ]:
        out[variant] = {}
        for sk in ["specimen", "species"]:
            tr, va, te = sp_rp[f"{sk}_train"], sp_rp[f"{sk}_val"], sp_rp[f"{sk}_test"]
            out[variant][sk] = {}
            for src, X, Y, wns, wnt in [("ir", r_ir, r_ra, wn_ir, wn_ra), ("raman", r_ra, r_ir, wn_ra, wn_ir)]:
                tmode = 2 if src == "ir" else 0
                seed_res = []
                for seed in range(2):
                    configure_runtime()
                    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
                    model = VibraTransV3(
                        X.shape[1], Y.shape[1], wns, wnt, width=256, depth=6, heads=4, patch_size=4,
                        stem_dim=64, ffn_hidden=448, spec_dim=96, spec_groups=4, spec_modes=24, adaln_rank=32,
                        dropout=0.10, use_spec_branch=use_spec, use_phys_wn=use_pwn, use_overlap_prior=use_ov,
                    ).to(device)
                    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=2e-3)
                    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=250, eta_min=8e-6)
                    Xtr_t, Ytr_t = torch.from_numpy(X[tr]).to(device), torch.from_numpy(Y[tr]).to(device)
                    best_sc, best_st = -1e9, copy.deepcopy(model.state_dict())
                    rng = np.random.default_rng(seed + 1337)
                    for ep in range(250):
                        model.train()
                        ord_ = rng.permutation(len(tr))
                        for st in range(0, len(ord_), 32):
                            ids = ord_[st:st+32]
                            xb, yb, _, _ = spectral_augment_asymmetric(Xtr_t[ids], Ytr_t[ids])
                            dom = torch.ones(len(xb), dtype=torch.long, device=device)
                            opt.zero_grad(set_to_none=True)
                            with torch.autocast(device_type=device, dtype=torch.bfloat16):
                                pred = model.predict(xb, target_mode=tmode, domain_id=dom, clamp_output=False)
                                loss = composite_spectral_loss_v3(pred, yb, l1_frac=0.5, r2_weight=0.05, shape_weight=0.02, corr_weight=0.20, ms_weight=0.20, fft_weight=0.04, ms_sigmas=(2.0, 5.0, 10.0))
                            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
                        sched.step()
                        if (ep + 1) % 5 == 0:
                            pv = predict_v3_np(model, X[va], tmode, 1, device)
                            mv = summarize_metrics(per_sample_spectral_metrics(pv, Y[va]), pv, Y[va])
                            if mv["r2"] + 0.5 * mv["pearson"] > best_sc:
                                best_sc = mv["r2"] + 0.5 * mv["pearson"]
                                best_st = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
                    model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
                    pt = predict_v3_np(model, X[te], tmode, 1, device)
                    mt = summarize_metrics(per_sample_spectral_metrics(pt, Y[te]), pt, Y[te])
                    seed_res.append(mt)
                out[variant][sk][src] = {"seeds": seed_res, "mean_r2": float(np.mean([r["r2"] for r in seed_res])), "mean_pearson": float(np.mean([r["pearson"] for r in seed_res]))}
                print(f"  [RRUFF ABL {variant:17s} {sk:8s} {src:5s}] 2-seed R2={out[variant][sk][src]['mean_r2']:+.4f} r={out[variant][sk][src]['mean_pearson']:.4f}", flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, choices=["ir", "raman"])
    p.add_argument("--with-rruff", action="store_true")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    out = {"source": args.source, "vibench": {}}
    for variant in ["no_rfft_branch", "no_phys_wn", "no_fft_loss"]:
        out["vibench"][variant] = run_vibench_ablation(args.source, variant, args.device, epochs=65, seed=0)
    if args.with_rruff:
        out["rruff"] = run_rruff_ablation(args.device)
    out_p = V3_CAMP / f"analysis/ABLATION_V3_{args.source.upper()}.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"[DONE] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
