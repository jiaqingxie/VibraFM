"""Training & comprehensive evaluation of VibraTrans-v3 (SF-DiT, <=22.6M params) on computed datasets
(ViBench-Full, QM9S, QMe14S, scaffold splits) with optional PhysAug and automatic real-experimental
evaluation (NIST-481 Zero-Shot, SDBS-54/178 Zero-Shot + SpecAdapt + 5-fold CV, OpenSpecy Polymers).
"""
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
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


def spec_adapt_v3(
    ckpt_model: VibraTransV3,
    X_tr, Y_tr, X_va, Y_va, X_te, Y_te,
    target_mode: int, device: str, seed: int, wn: np.ndarray,
    epochs: int = 250, batch_size: int = 32, lr: float = 1e-3, lora_rank: int = 16,
):
    from exp_adapt import spectral_augment_batch

    torch.manual_seed(seed)
    np.random.seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = copy.deepcopy(ckpt_model).to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    model.attach_spec_adapt(lora_rank=lora_rank, lora_alpha=lora_rank * 2.0, lora_dropout=0.10)
    fast_params = []
    for n, p in model.named_parameters():
        if any(k in n for k in ["lora_", "in_adapter", "out_adapter", "skip_gate", "refiner.out_conv", "refiner.film", "domain_embed", "adaLN_table"]):
            p.requires_grad_(True)
            fast_params.append(p)
    tot_p, trn_p = count_parameters(model)

    opt = torch.optim.AdamW(fast_params, lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)

    Xtr_t = torch.from_numpy(X_tr.astype(np.float32)).to(device)
    Ytr_t = torch.from_numpy(Y_tr.astype(np.float32)).to(device)
    best_sc, best_st = -1e9, copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
    rng = np.random.default_rng(seed + 1337)

    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(X_tr))
        for st in range(0, len(order), batch_size):
            ids = order[st : st + batch_size]
            xb, yb, _, _ = spectral_augment_batch(Xtr_t[ids], Ytr_t[ids], mixup_prob=0.5, jitter_bins=2, noise_std=0.008)
            dom = torch.full((len(xb),), 1, dtype=torch.long, device=device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                pred = model.predict(xb, target_mode=target_mode, domain_id=dom, clamp_output=False)
                loss = composite_spectral_loss_v3(
                    pred, yb, l1_frac=0.5, r2_weight=0.05, shape_weight=0.02,
                    corr_weight=0.15, ms_weight=0.15, fft_weight=0.03, ms_sigmas=(2.0, 5.0, 10.0),
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fast_params, 1.0)
            opt.step()
        sched.step()

        if (ep + 1) % 5 == 0 or (ep + 1) == epochs:
            pv = predict_dataset(model, X_va, target_mode, domain_id=1, device=device, batch_size=128)
            mv = summarize_metrics(per_sample_spectral_metrics(pv, Y_va), pv, Y_va)
            sc = mv["r2"] + 0.5 * mv["pearson"]
            if sc > best_sc:
                best_sc = sc
                best_st = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})

    model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    model.eval()
    pt = predict_dataset(model, X_te, target_mode, domain_id=1, device=device, batch_size=128)
    mt = summarize_metrics(per_sample_spectral_metrics(pt, Y_te), pt, Y_te)
    _, _, f1 = optimal_peak_matching_f1(pt, Y_te, wn, tol_cm1=20.0)
    mt["peak_f1_20"] = float(np.nanmean(f1))
    return dict(test=mt, pred_test=pt, total_params=tot_p, trainable_params=trn_p)


def eval_experimental_suite(model: VibraTransV3, source: str, seed: int, device: str, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    target_mode = 2 if source == "ir" else 0
    exp_out = {}

    # 1. NIST Experimental FT-IR Zero-Shot (if source == "ir")
    if source == "ir":
        dn = V2_CAMP / "data/nist_exp_ir"
        eir = norm01_np(np.load(dn / "exp_ir.npy"))
        dra = norm01_np(np.load(dn / "dft_raman.npy"))
        wn = np.load(dn / "wavenumbers_nominal.npy")
        u_idx = np.load(dn / "splits.npz")["unseen_test"]
        exp_out["nist_unseen_481"] = {}
        for dom_id in [1, 0]:
            p, _ = predict_dataset(model, eir[u_idx], target_mode=2, domain_id=dom_id, device=device, return_features=True)
            s = summarize_metrics(per_sample_spectral_metrics(p, dra[u_idx]), p, dra[u_idx])
            _, _, f1 = optimal_peak_matching_f1(p, dra[u_idx], wn, tol_cm1=20.0)
            s["peak_f1_20"] = float(np.nanmean(f1))
            exp_out["nist_unseen_481"][f"dom{dom_id}"] = s
            if dom_id == 1:
                np.save(out_dir / "nist_unseen_pred.npy", p.astype(np.float32))
                _, all_f = predict_dataset(model, eir, target_mode=2, domain_id=1, device=device, return_features=True)
                np.save(out_dir / "nist_all_exp_ir_features.npy", all_f.astype(np.float32))
        s1 = exp_out["nist_unseen_481"]["dom1"]
        print(f"  [EXP NIST-481 ZS dom=1] R2={s1['r2']:+.4f} r={s1['pearson']:.4f} MAE={s1['mae']:.5f} F1@20={s1['peak_f1_20']:.4f}", flush=True)

    # 2. SDBS-Strict Zero-Shot + Canonical SpecAdapt (n=89 -> n=54) + 5-fold CV (n=178)
    ds = V2_CAMP / "data/sdbs_strict"
    sir = norm01_np(np.load(ds / "ir_all.npy"))
    sra = norm01_np(np.load(ds / "raman_all.npy"))
    wn = np.load(ds / "wavenumbers_nominal.npy")
    sp = np.load(ds / "splits.npz")
    X, Y = (sir, sra) if source == "ir" else (sra, sir)
    tr, va, te, s178 = sp["train"], sp["val"], sp["test"], sp["all_strict"]

    p_zs = predict_dataset(model, X[te], target_mode=target_mode, domain_id=1, device=device)
    s_zs = summarize_metrics(per_sample_spectral_metrics(p_zs, Y[te]), p_zs, Y[te])
    r_sa = spec_adapt_v3(model, X[tr], Y[tr], X[va], Y[va], X[te], Y[te], target_mode, device, seed, wn)
    np.save(out_dir / "sdbs_canon_sa_pred.npy", r_sa["pred_test"].astype(np.float32))

    oof_p, oof_r = [], []
    for f in range(5):
        ftr, fva, fte = sp[f"fold{f}_train"], sp[f"fold{f}_val"], sp[f"fold{f}_test"]
        rf = spec_adapt_v3(model, X[ftr], Y[ftr], X[fva], Y[fva], X[fte], Y[fte], target_mode, device, seed * 10 + f, wn)
        oof_p.append(rf["pred_test"])
        oof_r.append(fte)
    oof_p = np.concatenate(oof_p, axis=0)
    oof_r = np.concatenate(oof_r, axis=0)
    ord_ = np.argsort(oof_r)
    oof_p, oof_r = oof_p[ord_], oof_r[ord_]
    s_cv = summarize_metrics(per_sample_spectral_metrics(oof_p, Y[oof_r]), oof_p, Y[oof_r])
    _, _, f1_cv = optimal_peak_matching_f1(oof_p, Y[oof_r], wn, tol_cm1=20.0)
    s_cv["peak_f1_20"] = float(np.nanmean(f1_cv))
    np.save(out_dir / "sdbs_cv_oof_pred.npy", oof_p.astype(np.float32))
    np.save(out_dir / "sdbs_cv_oof_rows.npy", oof_r)

    exp_out["sdbs_strict"] = {
        "canon_n54_zeroshot_dom1": s_zs,
        "canon_n54_specadapt": r_sa["test"],
        "specadapt_trainable_params": r_sa["trainable_params"],
        "cv5_n178_specadapt": s_cv,
    }
    print(
        f"  [EXP SDBS-Strict {source}] ZS-54 R2={s_zs['r2']:+.4f} | SA-54 R2={r_sa['test']['r2']:+.4f} r={r_sa['test']['pearson']:.4f} F1={r_sa['test']['peak_f1_20']:.4f} ({r_sa['trainable_params']/1e6:.2f}M trn) | "
        f"SA-CV178 R2={s_cv['r2']:+.4f} r={s_cv['pearson']:.4f} F1={s_cv['peak_f1_20']:.4f}",
        flush=True,
    )

    # 3. OpenSpecy Multi-Lab Polymers Zero-Shot (1,311 FTIR / 267 Raman 9-class probe)
    dp = V2_CAMP / "data/openspecy_polymers"
    p_spec = norm01_np(np.load(dp / "spectra_1024.npy"))
    p_meta = pd.read_csv(dp / "metadata.csv")
    mod_want = "ftir" if source == "ir" else "raman"
    mod_col = "spectrum_type" if "spectrum_type" in p_meta.columns else "modality"
    sub = p_meta[mod_col].str.lower() == mod_want
    X_p = p_spec[sub.to_numpy()]
    y_p = p_meta.loc[sub, "polymer_class"].to_numpy()
    _, f_p = predict_dataset(model, X_p, target_mode=target_mode, domain_id=1, device=device, return_features=True)
    np.save(out_dir / f"openspecy_{mod_want}_dom1_features.npy", f_p.astype(np.float32))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_cls = np.empty_like(y_p)
    for tr_i, te_i in skf.split(f_p, y_p):
        sc = StandardScaler().fit(f_p[tr_i])
        clf = LogisticRegression(C=5.0, max_iter=1000).fit(sc.transform(f_p[tr_i]), y_p[tr_i])
        oof_cls[te_i] = clf.predict(sc.transform(f_p[te_i]))
    exp_out[f"openspecy_{mod_want}_dom1"] = {
        "n": int(len(y_p)),
        "accuracy": float(accuracy_score(y_p, oof_cls)),
        "macro_f1": float(f1_score(y_p, oof_cls, average="macro")),
    }
    print(f"  [EXP OpenSpecy {mod_want.upper()} n={len(y_p)}] Acc={exp_out[f'openspecy_{mod_want}_dom1']['accuracy']:.4f} Macro-F1={exp_out[f'openspecy_{mod_want}_dom1']['macro_f1']:.4f}", flush=True)
    return exp_out


def train_computed_v3(args):
    configure_runtime()
    device = args.device
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    spec = load_dataset_spec(args.dataset)
    if args.epochs is not None:
        spec["epochs"] = args.epochs
    if args.batch_size is not None:
        spec["batch_size"] = args.batch_size
    if args.patch_size is not None:
        spec["patch_size"] = args.patch_size

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    source = args.source
    target = "raman" if source == "ir" else "ir"
    target_mode = 2 if source == "ir" else 0
    dropout = 0.0 if source == "ir" else 0.05
    l1_frac = args.l1_frac if args.l1_frac is not None else (0.60 if source == "ir" else 0.65)

    src_raw = np.load(spec["data_dir"] / f"{source}.npy", mmap_mode="r")
    tgt_raw = np.load(spec["data_dir"] / f"{target}.npy", mmap_mode="r")
    parts = np.load(spec["split_file"])
    tr_idx, va_idx, te_idx = parts["train"], parts["val"], parts["test"]

    wn_path = spec["data_dir"] / "wavenumbers.npy"
    wn = np.load(wn_path).astype(np.float32) if wn_path.exists() else default_wavenumbers(spec["length"])

    train_ds = PairedSpectralDataset(src_raw, tgt_raw, tr_idx)
    val_src, val_tgt = norm01_np(src_raw[va_idx]), norm01_np(tgt_raw[va_idx])
    test_src, test_tgt = norm01_np(src_raw[te_idx]), norm01_np(tgt_raw[te_idx])

    loader = DataLoader(train_ds, batch_size=spec["batch_size"], shuffle=True, num_workers=4, pin_memory=(device == "cuda"))

    model = VibraTransV3(
        source_length=spec["length"],
        target_length=spec["length"],
        src_wavenumbers=wn,
        tgt_wavenumbers=wn,
        width=args.width,
        depth=args.depth,
        heads=args.heads,
        patch_size=spec["patch_size"],
        stem_dim=64,
        ffn_hidden=args.ffn_hidden,
        spec_dim=args.spec_dim,
        spec_groups=args.spec_groups,
        spec_modes=args.spec_modes,
        adaln_rank=args.adaln_rank,
        dropout=dropout,
    ).to(device)
    tot_p, _ = count_parameters(model)
    print(f"[VibraTransV3 SF-DiT] {args.dataset} {source}->{target} s={args.seed} phys_aug={args.phys_aug} | params={tot_p:,} patch={spec['patch_size']} l1={l1_frac} fft={args.fft_weight}", flush=True)

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    epochs = spec["epochs"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lr_lambda=lambda e: (e + 1) / 5.0 if e < 5 else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (e - 5) / max(epochs - 5, 1))),
    )

    base_tasks = json.loads((ROOT / "campaigns/vibratrans_upgrade_20261030/base_tasks.json").read_text())
    ref_key = f"{args.dataset}_vibradit_{source}_seed{args.seed}"
    sel_ref = base_tasks[ref_key]["selection_reference"] if ref_key in base_tasks else None

    def val_score(m_summary):
        if sel_ref is not None:
            return max(m_summary["mae"] / sel_ref["mae"], (1.0 - m_summary["r2"]) / max(1.0 - sel_ref["r2"], 1e-10))
        return (1.0 - m_summary["r2"]) + 10.0 * m_summary["mae"]

    best_score = float("inf")
    best_meta = {}
    history = []
    t_start = time.time()

    for epoch in range(epochs):
        model.train()
        ep_losses = []
        ep_tic = time.time()
        for xb, yb in loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            B = len(xb)
            if args.phys_aug:
                half = B // 2
                dom = torch.zeros(B, dtype=torch.long, device=device)
                if half > 0:
                    dom[half:] = 1
                    xb_in = xb.clone()
                    xb_in[half:] = apply_phys_aug_gpu(xb[half:], modality=source, strength=args.phys_strength)
                else:
                    xb_in = xb
            else:
                dom = torch.zeros(B, dtype=torch.long, device=device)
                xb_in = xb

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                pred = model.predict(xb_in, target_mode=target_mode, domain_id=dom, clamp_output=False)
                loss = composite_spectral_loss_v3(
                    pred, yb, l1_frac=l1_frac, r2_weight=0.005, shape_weight=0.02,
                    corr_weight=args.corr_weight, ms_weight=args.ms_weight, fft_weight=args.fft_weight,
                    ms_sigmas=(2.0, 5.0),
                )
                if args.vel_weight > 0:
                    n_clean = (B // 2) if args.phys_aug else B
                    if n_clean > 0:
                        t_rnd = torch.rand(n_clean, device=device)
                        xc, yc = xb[:n_clean], yb[:n_clean]
                        xt = (1.0 - t_rnd[:, None]) * xc + t_rnd[:, None] * yc
                        vel, _ = model.forward_velocity(
                            xt, t_rnd, xc, target_mode=target_mode,
                            domain_id=torch.zeros(n_clean, dtype=torch.long, device=device),
                        )
                        w_imp = peak_importance_weights(yc)
                        ev = vel.float() - (yc - xc).float()
                        loss = loss + args.vel_weight * ((0.6 * ev.abs() + 0.4 * ev.square()) * w_imp).mean()

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch+1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            update_ema(ema_model, model, decay=0.9995)
            ep_losses.append(float(loss.detach()))

        sched.step()
        rec = {"epoch": epoch + 1, "train_loss": float(np.mean(ep_losses)), "lr": float(sched.get_last_lr()[0]), "seconds": time.time() - ep_tic}
        if (epoch + 1) == 1 or (epoch + 1) % 5 == 0 or (epoch + 1) == epochs:
            cand_out = {}
            for kind, m_eval in [("raw", model), ("ema", ema_model)]:
                vp = predict_dataset(m_eval, val_src, target_mode, domain_id=0, device=device)
                vm = summarize_metrics(per_sample_spectral_metrics(vp, val_tgt), vp, val_tgt)
                sc = val_score(vm)
                cand_out[kind] = {"val": vm, "score": sc}
                if sc < best_score:
                    best_score = sc
                    best_meta = {"epoch": epoch + 1, "kind": kind, "score": sc, "val": vm}
                    torch.save(
                        {
                            "model_state_dict": {k: v.cpu() for k, v in m_eval.state_dict().items()},
                            "args": vars(args),
                            "spec": {k: str(v) if isinstance(v, Path) else v for k, v in spec.items()},
                            "params": tot_p,
                            "best": best_meta,
                        },
                        out_dir / "best.pt",
                    )
            rec["candidates"] = cand_out
            print(
                f"Epoch {epoch+1:3d}/{epochs} | loss={rec['train_loss']:.5f} | "
                f"raw R2={cand_out['raw']['val']['r2']:.4f} MAE={cand_out['raw']['val']['mae']:.5f} | "
                f"ema R2={cand_out['ema']['val']['r2']:.4f} MAE={cand_out['ema']['val']['mae']:.5f} | "
                f"best={best_meta['kind']}@{best_meta['epoch']} ({rec['seconds']:.1f}s)",
                flush=True,
            )
        history.append(rec)

    ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    test_pred, test_feat = predict_dataset(model, test_src, target_mode, domain_id=0, device=device, return_features=True)
    test_sum = summarize_metrics(per_sample_spectral_metrics(test_pred, test_tgt), test_pred, test_tgt)
    if args.save_predictions:
        np.save(out_dir / "test_predictions.npy", test_pred.astype(np.float32))
        np.save(out_dir / "test_features.npy", test_feat.astype(np.float32))

    print(f"[TEST VT3] {args.dataset} {source}->{target} s={args.seed} | R2={test_sum['r2']:.4f} peakR2={test_sum['peak_region_r2']:.4f} MAE={test_sum['mae']:.5f} r={test_sum['pearson']:.4f}", flush=True)

    exp_res = None
    if args.eval_exp and args.dataset == "vibench_full":
        exp_res = eval_experimental_suite(model, source, args.seed, device, out_dir)

    summary = {
        "arch": "VibraTransV3_SFDiT",
        "args": vars(args),
        "params": tot_p,
        "best_selection": best_meta,
        "test": test_sum,
        "experimental": exp_res,
        "total_seconds": time.time() - t_start,
    }
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[DONE] Saved {out_dir / 'summary.json'} in {summary['total_seconds']:.1f}s", flush=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["vibench_full", "qm9s", "qme14s", "qm9s_scaffold", "qme14s_scaffold"])
    p.add_argument("--source", required=True, choices=["ir", "raman"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--width", type=int, default=384)
    p.add_argument("--depth", type=int, default=8)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--ffn-hidden", type=int, default=800)
    p.add_argument("--spec-dim", type=int, default=192)
    p.add_argument("--spec-groups", type=int, default=6)
    p.add_argument("--spec-modes", type=int, default=32)
    p.add_argument("--adaln-rank", type=int, default=64)
    p.add_argument("--patch-size", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--l1-frac", type=float, default=None)
    p.add_argument("--vel-weight", type=float, default=0.1)
    p.add_argument("--corr-weight", type=float, default=0.02)
    p.add_argument("--ms-weight", type=float, default=0.04)
    p.add_argument("--fft-weight", type=float, default=0.025)
    p.add_argument("--phys-aug", action="store_true")
    p.add_argument("--phys-strength", type=float, default=1.0)
    p.add_argument("--save-predictions", action="store_true")
    p.add_argument("--eval-exp", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train_computed_v3(parse_args())
