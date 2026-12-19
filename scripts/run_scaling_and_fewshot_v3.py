"""NMI Incremental Benchmarks:
  1. Data Scaling Law on ViBench-Full (10%, 25%, 50% training data, IR->Raman, 60 epochs):
     Compares VibraTrans-v3 (SF-DiT, 22.4M) vs VibraTrans-v2 (22.6M) vs SpectralFNO1D (22.2M).
  2. SDBS-Strict Few-Shot Learning Curve (N = 0, 22, 44, 89 training molecules, IR->Ra & Ra->IR,
     using all available completed vt3_vb_phys_{ir,raman}_s0..3 checkpoints) + Full-FT vs SpecAdapt (0.50M).
"""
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

from baselines_extra import SpectralFNO1D
from metrics_v2 import norm01_np, optimal_peak_matching_f1, per_sample_spectral_metrics, summarize_metrics
from model_v2 import VibraTransV2
from model_v3 import VibraTransV3, composite_spectral_loss_v3, default_wavenumbers
from physics_aug import apply_phys_aug_gpu, composite_spectral_loss, peak_importance_weights
from retrieve_v3 import load_v3_checkpoint
from train_v2 import PairedSpectralDataset, configure_runtime, load_dataset_spec, predict_dataset, update_ema
from train_v3 import spec_adapt_v3


def run_scaling_law(device: str):
    print("\n================ 1. DATA SCALING LAW (10%, 25%, 50% ViBench-Full IR->Raman) ================", flush=True)
    spec = load_dataset_spec("vibench_full")
    src_raw = np.load(spec["data_dir"] / "ir.npy", mmap_mode="r")
    tgt_raw = np.load(spec["data_dir"] / "raman.npy", mmap_mode="r")
    parts = np.load(spec["split_file"])
    tr_full, va_idx, te_idx = parts["train"], parts["val"], parts["test"]
    val_src, val_tgt = norm01_np(src_raw[va_idx]), norm01_np(tgt_raw[va_idx])
    test_src, test_tgt = norm01_np(src_raw[te_idx]), norm01_np(tgt_raw[te_idx])
    wn = default_wavenumbers(1024)

    dn = V2_CAMP / "data/nist_exp_ir"
    eir = norm01_np(np.load(dn / "exp_ir.npy"))
    dra = norm01_np(np.load(dn / "dft_raman.npy"))
    u_idx = np.load(dn / "splits.npz")["unseen_test"]

    out = {}
    rng_sub = np.random.default_rng(2026)
    perm_tr = rng_sub.permutation(tr_full)

    for frac in [0.10, 0.25, 0.50]:
        n_sub = int(len(tr_full) * frac)
        tr_sub = perm_tr[:n_sub]
        out[str(frac)] = {"n_train": n_sub}
        ds = PairedSpectralDataset(src_raw, tgt_raw, tr_sub)
        bs = min(512, max(64, n_sub // 20))
        loader = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=4, pin_memory=True)
        epochs = 65

        for arch in ["vt3_sfdit", "vt2", "fno1d"]:
            configure_runtime()
            torch.manual_seed(0); np.random.seed(0); torch.cuda.manual_seed_all(0)
            if arch == "vt3_sfdit":
                model = VibraTransV3(1024, 1024, wn, wn, patch_size=8, dropout=0.05).to(device)
                lr = 2.5e-4
            elif arch == "vt2":
                model = VibraTransV2(1024, 1024, patch_size=8, dropout=0.05).to(device)
                lr = 2.0e-4
            else:
                model = SpectralFNO1D(1024, 1024, width=192, modes=36, depth=8, dropout=0.05).to(device)
                lr = 3.0e-4

            ema = copy.deepcopy(model).eval()
            for p in ema.parameters(): p.requires_grad_(False)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

            @torch.no_grad()
            def pred_any(m, arr, dom=0):
                if arch == "fno1d":
                    m.eval(); ps = []
                    for st in range(0, len(arr), 256):
                        ps.append(m(torch.from_numpy(arr[st:st+256]).to(device)).float().clamp(0, 1).cpu().numpy())
                    return np.concatenate(ps)
                return predict_dataset(m, arr, target_mode=2, domain_id=dom, device=device)

            best_r2, best_st = -1e9, None
            t0 = time.time()
            for ep in range(epochs):
                model.train()
                for xb, yb in loader:
                    xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                    B = len(xb); half = B // 2
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device, dtype=torch.bfloat16):
                        if arch == "fno1d":
                            p = model(xb)
                            loss = composite_spectral_loss(p, yb, l1_frac=0.6, r2_weight=0.005, shape_weight=0.02, corr_weight=0.02, ms_weight=0.04)
                        else:
                            dom = torch.zeros(B, dtype=torch.long, device=device); dom[half:] = 1
                            xb_in = xb.clone()
                            xb_in[half:] = apply_phys_aug_gpu(xb[half:], modality="ir", strength=1.0)
                            p = model.predict(xb_in, target_mode=2, domain_id=dom, clamp_output=False)
                            if arch == "vt3_sfdit":
                                loss = composite_spectral_loss_v3(p, yb, l1_frac=0.6, r2_weight=0.005, shape_weight=0.02, corr_weight=0.02, ms_weight=0.04, fft_weight=0.025)
                            else:
                                loss = composite_spectral_loss(p, yb, l1_frac=0.6, r2_weight=0.005, shape_weight=0.02, corr_weight=0.02, ms_weight=0.04)
                            if half > 0:
                                t_rnd = torch.rand(half, device=device)
                                xt = (1.0 - t_rnd[:, None]) * xb[:half] + t_rnd[:, None] * yb[:half]
                                vel, _ = model.forward_velocity(xt, t_rnd, xb[:half], target_mode=2, domain_id=torch.zeros(half, dtype=torch.long, device=device))
                                ev = vel.float() - (yb[:half] - xb[:half]).float()
                                loss = loss + 0.1 * ((0.6 * ev.abs() + 0.4 * ev.square()) * peak_importance_weights(yb[:half])).mean()
                    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
                    update_ema(ema, model, 0.999)
                sched.step()
                if (ep + 1) % 5 == 0 or (ep + 1) == epochs:
                    for me in (model, ema):
                        vp = pred_any(me, val_src, dom=0)
                        vr2 = summarize_metrics(per_sample_spectral_metrics(vp, val_tgt), vp, val_tgt)["r2"]
                        if vr2 > best_r2:
                            best_r2 = vr2
                            best_st = copy.deepcopy({k: v.cpu() for k, v in me.state_dict().items()})

            model.load_state_dict({k: v.to(device) for k, v in best_st.items()}); model.eval()
            tp = pred_any(model, test_src, dom=0)
            ts = summarize_metrics(per_sample_spectral_metrics(tp, test_tgt), tp, test_tgt)
            pn = pred_any(model, eir[u_idx], dom=1 if arch != "fno1d" else 0)
            ns = summarize_metrics(per_sample_spectral_metrics(pn, dra[u_idx]), pn, dra[u_idx])
            out[str(frac)][arch] = {"test": ts, "nist_481": ns, "seconds": time.time() - t0}
            print(f"  [SCALING frac={frac:.2f} n={n_sub:5d} {arch:9s}] VB R2={ts['r2']:.4f} MAE={ts['mae']:.5f} | NIST R2={ns['r2']:+.4f} ({time.time()-t0:.0f}s)", flush=True)
    return out


def run_sdbs_fewshot_v3(device: str):
    print("\n================ 2. SDBS-STRICT FEW-SHOT LEARNING CURVE (VibraTrans-v3 SpecAdapt) ================", flush=True)
    ds = V2_CAMP / "data/sdbs_strict"
    sir = norm01_np(np.load(ds / "ir_all.npy"))
    sra = norm01_np(np.load(ds / "raman_all.npy"))
    wn = np.load(ds / "wavenumbers_nominal.npy")
    sp = np.load(ds / "splits.npz")
    tr_full, va, te = sp["train"], sp["val"], sp["test"]

    out = {}
    for src, X, Y in [("ir", sir, sra), ("raman", sra, sir)]:
        tmode = 2 if src == "ir" else 0
        tag = "ir" if src == "ir" else "ra"
        avail_seeds = [s for s in range(4) if (V3_CAMP / f"runs/vt3_vb_phys_{tag}_s{s}/best.pt").exists()]
        print(f"  SDBS Few-Shot {src}: found v3 seeds {avail_seeds}", flush=True)
        out[src] = {}
        for n_shot in [0, 22, 44, 89]:
            seed_res, preds = [], []
            for s in avail_seeds:
                ckpt_m, _ = load_v3_checkpoint(str(V3_CAMP / f"runs/vt3_vb_phys_{tag}_s{s}/best.pt"), device)
                if n_shot == 0:
                    pt = predict_dataset(ckpt_m, X[te], target_mode=tmode, domain_id=1, device=device)
                    mt = summarize_metrics(per_sample_spectral_metrics(pt, Y[te]), pt, Y[te])
                    _, _, f1 = optimal_peak_matching_f1(pt, Y[te], wn, tol_cm1=20.0)
                    mt["peak_f1_20"] = float(np.nanmean(f1))
                else:
                    r = spec_adapt_v3(ckpt_m, X[tr_full[:n_shot]], Y[tr_full[:n_shot]], X[va], Y[va], X[te], Y[te], tmode, device, s, wn)
                    pt, mt = r["pred_test"], r["test"]
                seed_res.append({"seed": s, **mt})
                preds.append(pt)
                del ckpt_m; torch.cuda.empty_cache()
            ens_p = np.mean(preds, axis=0)
            ens_m = summarize_metrics(per_sample_spectral_metrics(ens_p, Y[te]), ens_p, Y[te])
            _, _, ef1 = optimal_peak_matching_f1(ens_p, Y[te], wn, tol_cm1=20.0)
            ens_m["peak_f1_20"] = float(np.nanmean(ef1))
            out[src][f"N{n_shot}"] = {"seeds": seed_res, "ensemble": ens_m}
            print(f"  [SDBS-v3 {src:5s} N={n_shot:2d}] {len(avail_seeds)}-seed R2={np.mean([x['r2'] for x in seed_res]):+.4f} | Ens R2={ens_m['r2']:+.4f} r={ens_m['pearson']:.4f} F1@20={ens_m['peak_f1_20']:.4f}", flush=True)
    return out


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    res = {
        "scaling_law": run_scaling_law(device),
        "sdbs_fewshot": run_sdbs_fewshot_v3(device),
        "seconds": time.time() - t0,
    }
    p = V3_CAMP / "analysis/SCALING_AND_FEWSHOT_V3.json"
    p.write_text(json.dumps(res, indent=2))
    print(f"\n[DONE] Saved {p} in {res['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
