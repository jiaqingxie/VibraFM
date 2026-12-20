"""Formal evaluation of simple reference baselines (copy/overlap-zero, training target mean,
per-bin linear regression, cosine 1-NN) and RRUFF >1,500 cm^-1 region MAE against locked
VibraFM 4-model ensemble predictions (zero retraining).
"""
import json
import sys
from pathlib import Path

import numpy as np

V3_CAMP = Path(__file__).resolve().parent.parent
V2_CAMP = V3_CAMP.parent / "vibratrans_v2_experimental_20261210"
sys.path.insert(0, str(V2_CAMP / "code"))

from metrics_v2 import norm01_np, optimal_peak_matching_f1
from train_v2 import load_dataset_spec


def per_spec_r2(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    num = np.sum((p - y) ** 2, axis=-1)
    den = np.sum((y - y.mean(axis=-1, keepdims=True)) ** 2, axis=-1) + 1e-12
    return 1.0 - num / den


def per_bin_linear(X_tr: np.ndarray, Y_tr: np.ndarray, X_te: np.ndarray) -> np.ndarray:
    xm = X_tr.mean(axis=0, keepdims=True)
    ym = Y_tr.mean(axis=0, keepdims=True)
    xc = X_tr - xm
    yc = Y_tr - ym
    var_x = np.sum(xc * xc, axis=0)
    cov_xy = np.sum(xc * yc, axis=0)
    slope = np.where(var_x > 1e-12, cov_xy / np.maximum(var_x, 1e-12), 0.0)
    intercept = ym[0] - slope * xm[0]
    return np.clip(X_te * slope[None, :] + intercept[None, :], 0.0, 1.0)


def cosine_1nn(X_tr: np.ndarray, Y_tr: np.ndarray, X_te: np.ndarray, chunk: int = 8192) -> np.ndarray:
    te_n = X_te / (np.linalg.norm(X_te, axis=-1, keepdims=True) + 1e-12)
    best_sim = np.full(len(X_te), -2.0, dtype=np.float32)
    best_idx = np.zeros(len(X_te), dtype=np.int64)
    for st in range(0, len(X_tr), chunk):
        xb = X_tr[st : st + chunk].astype(np.float32, copy=False)
        xb_n = xb / (np.linalg.norm(xb, axis=-1, keepdims=True) + 1e-12)
        sims = te_n @ xb_n.T
        loc_idx = np.argmax(sims, axis=1)
        loc_sim = sims[np.arange(len(X_te)), loc_idx]
        upd = loc_sim > best_sim
        best_sim[upd] = loc_sim[upd]
        best_idx[upd] = st + loc_idx[upd]
    return Y_tr[best_idx]


def boot_diff_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42, groups=None):
    rng = np.random.default_rng(seed)
    diff = a - b
    if groups is None:
        idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
        means = diff[idx].mean(axis=1)
    else:
        uniq = np.unique(groups)
        g_idx = [np.where(groups == g)[0] for g in uniq]
        means = np.empty(n_boot, dtype=np.float64)
        for bi in range(n_boot):
            pick = rng.integers(0, len(uniq), size=len(uniq))
            sel = np.concatenate([g_idx[p] for p in pick])
            means[bi] = diff[sel].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return dict(mean_diff=float(diff.mean()), ci95=[float(lo), float(hi)])


def main():
    out = {"tasks": {}, "rruff_high_wn": {}}

    # 1. NIST-481 (Real FT-IR -> DFT Raman; train reference = ViBench-Full 64,582 train pairs)
    vb_spec = load_dataset_spec("vibench_full")
    vb_tr = np.load(vb_spec["split_file"])["train"]
    vb_ir_tr = norm01_np(np.load(vb_spec["data_dir"] / "ir.npy", mmap_mode="r")[vb_tr])
    vb_ra_tr = norm01_np(np.load(vb_spec["data_dir"] / "raman.npy", mmap_mode="r")[vb_tr])

    dn = V2_CAMP / "data/nist_exp_ir"
    eir = norm01_np(np.load(dn / "exp_ir.npy"))
    dra = norm01_np(np.load(dn / "dft_raman.npy"))
    wn_ni = np.load(dn / "wavenumbers_nominal.npy")
    u_idx = np.load(dn / "splits.npz")["unseen_test"]
    X_ni, Y_ni = eir[u_idx], dra[u_idx]

    p_ni_mean = np.broadcast_to(vb_ra_tr.mean(axis=0, keepdims=True), Y_ni.shape).copy()
    p_ni_lin = per_bin_linear(vb_ir_tr, vb_ra_tr, X_ni)
    p_ni_1nn = cosine_1nn(vb_ir_tr, vb_ra_tr, X_ni)
    p_ni_vfm = np.mean([np.load(V3_CAMP / f"runs/vt3_vb_phys_ir_s{s}/nist_unseen_pred.npy") for s in range(4)], axis=0)

    r2_ni_vfm = per_spec_r2(p_ni_vfm, Y_ni)
    r2_ni_mean = per_spec_r2(p_ni_mean, Y_ni)
    _, _, f1_ni_vfm = optimal_peak_matching_f1(p_ni_vfm, Y_ni, wn_ni, tol_cm1=20.0)
    _, _, f1_ni_1nn = optimal_peak_matching_f1(p_ni_1nn, Y_ni, wn_ni, tol_cm1=20.0)
    out["tasks"]["nist_481"] = {
        "n_test": int(len(Y_ni)),
        "r2_copy": float(per_spec_r2(X_ni, Y_ni).mean()),
        "r2_train_mean": float(r2_ni_mean.mean()),
        "r2_per_bin_linear": float(per_spec_r2(p_ni_lin, Y_ni).mean()),
        "r2_cosine_1nn": float(per_spec_r2(p_ni_1nn, Y_ni).mean()),
        "r2_vibrafm_ens4": float(r2_ni_vfm.mean()),
        "r2_gain_over_train_mean": boot_diff_ci(r2_ni_vfm, r2_ni_mean),
        "peak_f1_vibrafm_ens4": float(np.nanmean(f1_ni_vfm)),
        "peak_f1_cosine_1nn": float(np.nanmean(f1_ni_1nn)),
        "peak_f1_diff_vs_1nn": boot_diff_ci(f1_ni_vfm, f1_ni_1nn),
    }

    # 2. SDBS-54 (IR->Ra and Ra->IR; train reference = 89 train pairs)
    ds = V2_CAMP / "data/sdbs_strict"
    sir = norm01_np(np.load(ds / "ir_all.npy"))
    sra = norm01_np(np.load(ds / "raman_all.npy"))
    wn_sd = np.load(ds / "wavenumbers_nominal.npy")
    ssp = np.load(ds / "splits.npz")
    tr_s, te_s = ssp["train"], ssp["test"]

    for name, X, Y, run_pref in [
        ("sdbs54_ir2ra", sir, sra, "vt3_vb_phys_ir_s"),
        ("sdbs54_ra2ir", sra, sir, "vt3_vb_phys_ra_s"),
    ]:
        Xtr, Ytr, Xte, Yte = X[tr_s], Y[tr_s], X[te_s], Y[te_s]
        p_mean = np.broadcast_to(Ytr.mean(axis=0, keepdims=True), Yte.shape).copy()
        p_lin = per_bin_linear(Xtr, Ytr, Xte)
        p_1nn = cosine_1nn(Xtr, Ytr, Xte)
        p_vfm = np.mean([np.load(V3_CAMP / f"runs/{run_pref}{s}/sdbs_canon_sa_pred.npy") for s in range(4)], axis=0)
        _, _, f1_vfm = optimal_peak_matching_f1(p_vfm, Yte, wn_sd, tol_cm1=20.0)
        _, _, f1_copy = optimal_peak_matching_f1(Xte, Yte, wn_sd, tol_cm1=20.0)
        out["tasks"][name] = {
            "n_test": int(len(Yte)),
            "r2_copy": float(per_spec_r2(Xte, Yte).mean()),
            "r2_train_mean": float(per_spec_r2(p_mean, Yte).mean()),
            "r2_per_bin_linear": float(per_spec_r2(p_lin, Yte).mean()),
            "r2_cosine_1nn": float(per_spec_r2(p_1nn, Yte).mean()),
            "r2_vibrafm_ens4": float(per_spec_r2(p_vfm, Yte).mean()),
            "peak_f1_vibrafm_ens4": float(np.nanmean(f1_vfm)),
            "peak_f1_copy": float(np.nanmean(f1_copy)),
            "peak_f1_diff_vs_copy": boot_diff_ci(f1_vfm, f1_copy),
        }

    # 3. RRUFF-Processed Unseen Species Ra->IR (full-grid + >1,500 cm^-1 region MAE)
    rd = V2_CAMP / "data/rruff_processed"
    rir = norm01_np(np.load(rd / "ir_native.npy"))
    rra = norm01_np(np.load(rd / "raman_native.npy"))
    wn_rir = np.load(rd / "ir_wavenumbers.npy")
    wn_rra = np.load(rd / "raman_wavenumbers.npy")
    rsp = np.load(rd / "splits.npz")
    tr_r, te_r = rsp["species_train"], rsp["species_test"]

    # Overlap interpolation + zero outside [wn_rra.min, wn_rra.max]
    in_ov = (wn_rir >= wn_rra.min()) & (wn_rir <= wn_rra.max())
    ov_all = np.zeros_like(rir)
    for i in range(len(rra)):
        ov_all[i, in_ov] = np.interp(wn_rir[in_ov], wn_rra, rra[i])
    Xtr_ov, Xte_ov = ov_all[tr_r], ov_all[te_r]
    Ytr_r, Yte_r = rir[tr_r], rir[te_r]

    p_r_mean = np.broadcast_to(Ytr_r.mean(axis=0, keepdims=True), Yte_r.shape).copy()
    p_r_med = np.broadcast_to(np.median(Ytr_r, axis=0, keepdims=True), Yte_r.shape).copy()
    p_r_lin = per_bin_linear(Xtr_ov, Ytr_r, Xte_ov)
    p_r_1nn = cosine_1nn(rra[tr_r], Ytr_r, rra[te_r])

    # Load saved 4-seed RRUFF unseen species Ra->IR predictions if available
    rruff_pred_paths = sorted((V3_CAMP / "runs").glob("rruff_v3*species*raman*/test_predictions.npy"))
    if not rruff_pred_paths:
        rruff_pred_paths = sorted(V3_CAMP.rglob("*species*raman*pred*.npy"))
    p_r_vfm = None
    if rruff_pred_paths:
        arrs = [np.load(p) for p in rruff_pred_paths[:4]]
        if all(a.shape == Yte_r.shape for a in arrs):
            p_r_vfm = np.mean(arrs, axis=0)

    pr_json = json.loads((V3_CAMP / "analysis/PROBE_A1_RRUFF_V3_4SEED.json").read_text())["rruff_processed"]
    r2_r_vfm_val = float(pr_json["species"]["raman"]["vibratrans_v3_ensemble"]["r2"])
    out["tasks"]["rruff_unseen_ra2ir"] = {
        "n_test": int(len(Yte_r)),
        "r2_overlap_zero": float(per_spec_r2(Xte_ov, Yte_r).mean()),
        "r2_train_mean": float(per_spec_r2(p_r_mean, Yte_r).mean()),
        "r2_per_bin_linear": float(per_spec_r2(p_r_lin, Yte_r).mean()),
        "r2_cosine_1nn": float(per_spec_r2(p_r_1nn, Yte_r).mean()),
        "r2_vibrafm_ens4": r2_r_vfm_val,
    }

    hi = wn_rir > 1500.0
    out["rruff_high_wn"] = {
        "n_bins_gt1500": int(hi.sum()),
        "mae_zero_fill": float(np.mean(np.abs(Xte_ov[:, hi] - Yte_r[:, hi]))),
        "mae_train_mean": float(np.mean(np.abs(p_r_mean[:, hi] - Yte_r[:, hi]))),
        "mae_train_median": float(np.mean(np.abs(p_r_med[:, hi] - Yte_r[:, hi]))),
        "mae_vibrafm_ens4": float(np.mean(np.abs(p_r_vfm[:, hi] - Yte_r[:, hi]))) if p_r_vfm is not None else None,
        "found_rruff_pred_files": [str(p.relative_to(V3_CAMP)) for p in rruff_pred_paths[:4]],
    }

    out_p = V3_CAMP / "analysis/SIMPLE_BASELINES_AUDIT_V3.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
