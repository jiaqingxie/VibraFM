"""Probe A1: Full 4-seed VibraTrans-v3 (SF-DiT + Physical nu-RoPE + Cross-Grid Wavenumber Decoder)
on RRUFF-Processed (463 specimens, specimen & unseen mineral-species splits, IR<->Raman + Mineral Probes)
AND SpectroGen-Aligned RRUFF (319 masked pairs, exact 223/49/47 split, IR<->Raman).
"""
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

V3_CODE = Path(__file__).resolve().parent
V3_CAMP = V3_CODE.parent
ROOT = V3_CAMP.parent.parent
V2_CAMP = ROOT / "campaigns/vibratrans_v2_experimental_20261210"
sys.path.insert(0, str(V3_CODE))
sys.path.insert(0, str(V2_CAMP / "code"))

from metrics_v2 import norm01_np, optimal_peak_matching_f1, per_sample_spectral_metrics, summarize_metrics
from model_v3 import VibraTransV3, composite_spectral_loss_v3, count_parameters


def configure_runtime():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


@torch.no_grad()
def predict_v3_np(model, src: np.ndarray, target_mode: int, domain_id: int, device: str,
                  src_mask: Optional[np.ndarray] = None, batch_size: int = 128, return_features: bool = False):
    model.eval()
    preds, feats = [], []
    for st in range(0, len(src), batch_size):
        x = torch.from_numpy(src[st : st + batch_size].astype(np.float32)).to(device)
        m = torch.from_numpy(src_mask[st : st + batch_size].astype(np.float32)).to(device) if src_mask is not None else None
        dom = torch.full((len(x),), domain_id, dtype=torch.long, device=device)
        if return_features:
            p, f = model.predict(x, target_mode=target_mode, domain_id=dom, source_mask=m, clamp_output=True, return_features=True)
            preds.append(p.cpu().numpy())
            feats.append(f.cpu().numpy())
        else:
            p = model.predict(x, target_mode=target_mode, domain_id=dom, source_mask=m, clamp_output=True, return_features=False)
            preds.append(p.cpu().numpy())
    if return_features:
        return np.concatenate(preds, axis=0), np.concatenate(feats, axis=0)
    return np.concatenate(preds, axis=0)


def spectral_augment_asymmetric(x: torch.Tensor, y: torch.Tensor, mixup_prob: float = 0.5, jitter_bins: int = 2,
                                noise_std: float = 0.008, xm: Optional[torch.Tensor] = None, ym: Optional[torch.Tensor] = None):
    """Physics-consistent Spectral Mixup + mild source-only wavenumber jitter (safe for asymmetric physical grids!)."""
    B = x.shape[0]
    x_out, y_out = x.clone(), y.clone()
    xm_out = xm.clone() if xm is not None else None
    ym_out = ym.clone() if ym is not None else None

    if jitter_bins > 0:
        shifts = torch.randint(-jitter_bins, jitter_bins + 1, (B,), device=x.device)
        for i in range(B):
            s = int(shifts[i].item())
            if s != 0:
                x_out[i] = torch.roll(x_out[i], shifts=s, dims=0)
                if xm_out is not None:
                    xm_out[i] = torch.roll(xm_out[i], shifts=s, dims=0)

    if mixup_prob > 0 and B >= 2:
        do_mix = torch.rand(B, device=x.device) < mixup_prob
        if do_mix.any():
            perm = torch.randperm(B, device=x.device)
            lam = torch.distributions.Beta(0.4, 0.4).sample((B, 1)).to(x.device)
            lam = torch.where(do_mix[:, None], lam, torch.ones_like(lam))
            x_out = lam * x_out + (1.0 - lam) * x_out[perm]
            y_out = lam * y_out + (1.0 - lam) * y_out[perm]
            if xm_out is not None:
                xm_out = xm_out * xm_out[perm]
            if ym_out is not None:
                ym_out = ym_out * ym_out[perm]
            if xm_out is None:
                x_out = (x_out - x_out.amin(dim=-1, keepdim=True)) / (x_out.amax(dim=-1, keepdim=True) - x_out.amin(dim=-1, keepdim=True) + 1e-8)
                y_out = (y_out - y_out.amin(dim=-1, keepdim=True)) / (y_out.amax(dim=-1, keepdim=True) - y_out.amin(dim=-1, keepdim=True) + 1e-8)

    if noise_std > 0:
        x_out = (x_out + torch.randn_like(x_out) * noise_std).clamp(0.0, 1.0)
        if xm_out is not None:
            x_out = x_out * xm_out
    return x_out, y_out, xm_out, ym_out


def train_rruff_v3(
    X_tr, Y_tr, X_va, Y_va, X_te, Y_te,
    wn_src, wn_tgt, target_mode: int, device: str, seed: int,
    M_src_tr=None, M_tgt_tr=None, M_src_va=None, M_tgt_va=None, M_src_te=None, M_tgt_te=None,
    epochs: int = 350, batch_size: int = 32, lr: float = 4e-4,
):
    configure_runtime()
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)

    use_mask = (M_src_tr is not None)
    model = VibraTransV3(
        source_length=X_tr.shape[1],
        target_length=Y_tr.shape[1],
        src_wavenumbers=wn_src,
        tgt_wavenumbers=wn_tgt,
        width=256,
        depth=6,
        heads=4,
        patch_size=4,
        stem_dim=64,
        ffn_hidden=448,
        spec_dim=96,
        spec_groups=4,
        spec_modes=24,
        adaln_rank=32,
        dropout=0.10,
        use_mask_channel=use_mask,
    ).to(device)
    tot_p, _ = count_parameters(model)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)

    Xtr_t = torch.from_numpy(X_tr.astype(np.float32)).to(device)
    Ytr_t = torch.from_numpy(Y_tr.astype(np.float32)).to(device)
    Mstr_t = torch.from_numpy(M_src_tr.astype(np.float32)).to(device) if use_mask else None
    Mttr_t = torch.from_numpy(M_tgt_tr.astype(np.float32)).to(device) if use_mask else None

    best_score = -1e9
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    rng = np.random.default_rng(seed + 1337)

    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(X_tr))
        for st in range(0, len(order), batch_size):
            ids = order[st : st + batch_size]
            xb, yb = Xtr_t[ids], Ytr_t[ids]
            xmb = Mstr_t[ids] if use_mask else None
            ymb = Mttr_t[ids] if use_mask else None
            xb, yb, xmb, ymb = spectral_augment_asymmetric(xb, yb, mixup_prob=0.5, jitter_bins=2, noise_std=0.008, xm=xmb, ym=ymb)
            dom = torch.full((len(xb),), 1, dtype=torch.long, device=device)

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                pred = model.predict(xb, target_mode=target_mode, domain_id=dom, source_mask=xmb, clamp_output=False)
                loss = composite_spectral_loss_v3(
                    pred, yb, mask=ymb, l1_frac=0.5, r2_weight=0.05, shape_weight=0.02,
                    corr_weight=0.20, ms_weight=0.20, fft_weight=0.04, ms_sigmas=(2.0, 5.0, 10.0),
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        if (ep + 1) % 5 == 0 or (ep + 1) == epochs:
            pv = predict_v3_np(model, X_va, target_mode, domain_id=1, device=device, src_mask=M_src_va)
            mv = summarize_metrics(per_sample_spectral_metrics(pv, Y_va, M_tgt_va), pv, Y_va)
            sc = mv["r2"] + 0.5 * mv["pearson"]
            if sc > best_score:
                best_score = sc
                best_epoch = ep + 1
                best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    p_va = predict_v3_np(model, X_va, target_mode, domain_id=1, device=device, src_mask=M_src_va)
    p_te, f_te = predict_v3_np(model, X_te, target_mode, domain_id=1, device=device, src_mask=M_src_te, return_features=True)
    v_sum = summarize_metrics(per_sample_spectral_metrics(p_va, Y_va, M_tgt_va), p_va, Y_va)
    t_sum = summarize_metrics(per_sample_spectral_metrics(p_te, Y_te, M_tgt_te), p_te, Y_te)
    _, _, f1 = optimal_peak_matching_f1(p_te, Y_te, wn_tgt, tol_cm1=20.0, mask=M_tgt_te)
    t_sum["peak_f1_20"] = float(np.nanmean(f1))
    return dict(best_epoch=best_epoch, params=tot_p, val=v_sum, test=t_sum, pred_test=p_te, feat_test=f_te, model=model)


def eval_mineral_group_probe(X_all, df, tr_idx, va_idx, te_idx):
    vc = df["mineral_group"].value_counts()
    major = set(vc[vc >= 15].index.tolist())
    m_tr = [i for i in tr_idx if df.iloc[i]["mineral_group"] in major]
    m_va = [i for i in va_idx if df.iloc[i]["mineral_group"] in major]
    m_te = [i for i in te_idx if df.iloc[i]["mineral_group"] in major]
    y_all = df["mineral_group"].to_numpy()
    sc = StandardScaler().fit(X_all[m_tr])
    Xtr, Xva, Xte = sc.transform(X_all[m_tr]), sc.transform(X_all[m_va]), sc.transform(X_all[m_te])
    best_c, best_f1 = 1.0, -1.0
    for c in [0.05, 0.2, 1.0, 5.0, 20.0]:
        clf = LogisticRegression(C=c, max_iter=1000).fit(Xtr, y_all[m_tr])
        f1v = f1_score(y_all[m_va], clf.predict(Xva), average="macro")
        if f1v > best_f1:
            best_f1, best_c = f1v, c
    clf = LogisticRegression(C=best_c, max_iter=1000).fit(Xtr, y_all[m_tr])
    pred = clf.predict(Xte)
    return {
        "n_test": len(m_te),
        "selected_C": best_c,
        "accuracy": float(accuracy_score(y_all[m_te], pred)),
        "macro_f1": float(f1_score(y_all[m_te], pred, average="macro")),
    }


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_root = V3_CAMP / "runs/rruff_v3_4seed"
    out_root.mkdir(parents=True, exist_ok=True)
    results = {"rruff_processed": {}, "spectrogen_rruff": {}, "mineral_probes": {}}

    d_rp = V2_CAMP / "data/rruff_processed"
    r_ir = np.load(d_rp / "ir_native.npy").astype(np.float32)
    r_ra = np.load(d_rp / "raman_native.npy").astype(np.float32)
    wn_ir = np.load(d_rp / "ir_wavenumbers.npy").astype(np.float32)
    wn_ra = np.load(d_rp / "raman_wavenumbers.npy").astype(np.float32)
    df_rp = pd.read_csv(d_rp / "specimens.csv")
    sp_rp = np.load(d_rp / "splits.npz")

    for sk in ["specimen", "species"]:
        tr, va, te = sp_rp[f"{sk}_train"], sp_rp[f"{sk}_val"], sp_rp[f"{sk}_test"]
        results["rruff_processed"][sk] = {}
        results["mineral_probes"][sk] = {}
        for src, X, Y, wns, wnt in [("ir", r_ir, r_ra, wn_ir, wn_ra), ("raman", r_ra, r_ir, wn_ra, wn_ir)]:
            tmode = 2 if src == "ir" else 0
            runs, preds, probes = [], [], []
            probe_raw = eval_mineral_group_probe(X, df_rp, tr, va, te)
            for seed in range(4):
                res = train_rruff_v3(X[tr], Y[tr], X[va], Y[va], X[te], Y[te], wns, wnt, tmode, device, seed)
                sd = out_root / f"rp_{sk}_{src}_vt3_s{seed}"
                sd.mkdir(parents=True, exist_ok=True)
                np.save(sd / "pred_test.npy", res["pred_test"].astype(np.float32))
                _, f_all = predict_v3_np(res["model"], X, tmode, domain_id=1, device=device, return_features=True)
                np.save(sd / "feat_all.npy", f_all.astype(np.float32))
                torch.save({"model_state_dict": {k: v.cpu() for k, v in res["model"].state_dict().items()}, "params": res["params"]}, sd / "best.pt")

                p_m = eval_mineral_group_probe(f_all, df_rp, tr, va, te)
                probes.append({"seed": seed, **p_m})
                preds.append(res["pred_test"])
                runs.append({"seed": seed, "params": res["params"], "best_epoch": res["best_epoch"], "val": res["val"], "test": res["test"]})
                print(
                    f"[RRUFF-Proc VT3 {sk:8s} {src:5s} s={seed}] R2={res['test']['r2']:+.4f} r={res['test']['pearson']:.4f} "
                    f"MAE={res['test']['mae']:.5f} F1@20={res['test']['peak_f1_20']:.4f} | MineralAcc={p_m['accuracy']:.4f} (ep={res['best_epoch']})",
                    flush=True,
                )
            ens_p = np.mean(preds, axis=0)
            ens_m = summarize_metrics(per_sample_spectral_metrics(ens_p, Y[te]), ens_p, Y[te])
            _, _, ens_f1 = optimal_peak_matching_f1(ens_p, Y[te], wnt, tol_cm1=20.0)
            ens_m["peak_f1_20"] = float(np.nanmean(ens_f1))
            np.save(out_root / f"rp_{sk}_{src}_vt3_ens_pred.npy", ens_p.astype(np.float32))
            results["rruff_processed"][sk][src] = {"vibratrans_v3": runs, "vibratrans_v3_ensemble": ens_m}
            results["mineral_probes"][sk][src] = {"raw": probe_raw, "vibratrans_v3": probes}
            r2s = [x["test"]["r2"] for x in runs]
            rs = [x["test"]["pearson"] for x in runs]
            print(
                f"  >>> SUMMARY VT3 RRUFF-Proc {sk:8s} {src:5s}: 4-seed R2={np.mean(r2s):+.4f}+-{np.std(r2s,ddof=1):.4f} r={np.mean(rs):.4f} | "
                f"Ens R2={ens_m['r2']:+.4f} r={ens_m['pearson']:.4f} F1={ens_m['peak_f1_20']:.4f} | "
                f"MineralAcc Raw={probe_raw['accuracy']:.4f} -> VT3={np.mean([x['accuracy'] for x in probes]):.4f}",
                flush=True,
            )

    # 2. Frozen SpectroGen-Aligned RRUFF (319 pairs: 223/49/47)
    d_sg = ROOT / "campaigns/spectrogen_aligned_20261025/data"
    npz = np.load(d_sg / "spectra.npz")
    sp_sg = np.load(d_sg / "splits.npz")
    tr, va, te = sp_sg["train"], sp_sg["val"], sp_sg["test"]
    ir_m = npz["ir_observed_mask"].astype(np.float32)
    ra_m = npz["raman_observed_mask"].astype(np.float32)
    sg_ir = norm01_np(np.nan_to_num(npz["ir"], nan=0.0), ir_m)
    sg_ra = norm01_np(np.nan_to_num(npz["raman"], nan=0.0), ra_m)
    sg_wn_ir = npz["ir_wavenumbers"].astype(np.float32)
    sg_wn_ra = npz["raman_wavenumbers"].astype(np.float32)

    for src, X, Y, Ms, Mt, wns, wnt in [
        ("ir", sg_ir, sg_ra, ir_m, ra_m, sg_wn_ir, sg_wn_ra),
        ("raman", sg_ra, sg_ir, ra_m, ir_m, sg_wn_ra, sg_wn_ir),
    ]:
        tmode = 2 if src == "ir" else 0
        runs, preds = [], []
        for seed in range(4):
            res = train_rruff_v3(
                X[tr], Y[tr], X[va], Y[va], X[te], Y[te], wns, wnt, tmode, device, seed,
                M_src_tr=Ms[tr], M_tgt_tr=Mt[tr], M_src_va=Ms[va], M_tgt_va=Mt[va], M_src_te=Ms[te], M_tgt_te=Mt[te],
            )
            sd = out_root / f"sg_{src}_vt3_s{seed}"
            sd.mkdir(parents=True, exist_ok=True)
            np.save(sd / "pred_test.npy", res["pred_test"].astype(np.float32))
            preds.append(res["pred_test"])
            runs.append({"seed": seed, "params": res["params"], "best_epoch": res["best_epoch"], "val": res["val"], "test": res["test"]})
            print(
                f"[SpectroGen VT3 {src:5s} s={seed}] R2={res['test']['r2']:+.4f} r={res['test']['pearson']:.4f} "
                f"MAE={res['test']['mae']:.5f} F1@20={res['test']['peak_f1_20']:.4f}",
                flush=True,
            )
        ens_p = np.mean(preds, axis=0)
        ens_m = summarize_metrics(per_sample_spectral_metrics(ens_p, Y[te], Mt[te]), ens_p, Y[te])
        _, _, ens_f1 = optimal_peak_matching_f1(ens_p, Y[te], wnt, tol_cm1=20.0, mask=Mt[te])
        ens_m["peak_f1_20"] = float(np.nanmean(ens_f1))
        np.save(out_root / f"sg_{src}_vt3_ens_pred.npy", ens_p.astype(np.float32))
        results["spectrogen_rruff"][src] = {"vibratrans_v3": runs, "vibratrans_v3_ensemble": ens_m}
        r2s = [x["test"]["r2"] for x in runs]
        print(
            f"  >>> SUMMARY VT3 SpectroGen {src:5s}: 4-seed R2={np.mean(r2s):+.4f}+-{np.std(r2s,ddof=1):.4f} | "
            f"Ens R2={ens_m['r2']:+.4f} r={ens_m['pearson']:.4f} F1={ens_m['peak_f1_20']:.4f}",
            flush=True,
        )

    results["seconds"] = time.time() - t0
    out_p = V3_CAMP / "analysis/PROBE_A1_RRUFF_V3_4SEED.json"
    out_p.write_text(json.dumps(results, indent=2))
    print(f"\n[DONE] Saved {out_p} in {results['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
