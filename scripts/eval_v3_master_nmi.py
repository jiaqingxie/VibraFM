"""Master NMI Evaluation & Aggregation Engine for VibraTrans-v3 (SF-DiT).

Automatically evaluates all completed VibraTrans-v3 checkpoints and builds
campaigns/vibratrans_v3_nmi_20261213/analysis/MASTER_RESULTS_V3.json:
  1. Computed 4-seed + Ensemble (ViBench-Full, QM9S, QMe14S, QM9S-Scaffold)
  2. QM9S Chemical Fidelity (38 ketone pairs, 8 functional groups, source-support strata, 10-desc probes)
  3. NIST-481 Zero-Shot 4-seed + Ensemble + Zero-Label TTPE + 10-desc probes
  4. SDBS-Strict (n=54 & 5-fold CV n=178) 4-seed + Ensemble + 9-group selection rules + 10-desc probes
  5. OpenSpecy Polymers (1,311 FTIR / 267 Raman) 4-seed + Ensemble
  6. RRUFF-Processed & SpectroGen-RRUFF 4-seed + Ensemble + Mineral probes
  7. Unified 9-Benchmark Split-Conformal Calibration (1-Model Fixed-Point vs 4-Seed Ens vs Hybrid)
  8. Confidence-Gated Closed-Loop Dual-View VibraTrans-v3 Retrieval (when v3 retrievers complete)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, QED, rdMolDescriptors
from scipy.ndimage import maximum_filter1d
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, r2_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F

V3_CODE = Path(__file__).resolve().parent
V3_CAMP = V3_CODE.parent
ROOT = V3_CAMP.parent.parent
V2_CAMP = ROOT / "campaigns/vibratrans_v2_experimental_20261210"
UPGRADE_DIR = ROOT / "campaigns/vibratrans_upgrade_20261030"
sys.path.insert(0, str(V3_CODE))
sys.path.insert(0, str(V2_CAMP / "code"))
sys.path.insert(0, str(UPGRADE_DIR / "vib2mol"))

from analyze_experimental_science import eval_ridge_cv5, paired_bootstrap_ci
from metrics_v2 import norm01_np, optimal_peak_matching_f1, per_sample_spectral_metrics, summarize_metrics
from probe_cycle_ttpc_and_uncertainty import eval_uncertainty_and_conformal, physical_inverse_transform
from retrieve_v3 import VibraTransV3Retriever, load_v3_checkpoint
from train_v2 import load_dataset_spec, predict_dataset


def agg_metric_dicts(dlist):
    keys = ["r2", "r2_median", "peak_region_r2", "mae", "rmse", "pearson", "cosine", "peak_f1_20"]
    out = {"n_seeds": len(dlist)}
    for k in keys:
        vals = [d[k] for d in dlist if k in d and d[k] is not None]
        if vals:
            out[k] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
    return out


def eval_computed_datasets():
    print("\n=== 1. COMPUTED DFT 4-SEED + ENSEMBLE AGGREGATION ===", flush=True)
    out = {}
    for ds_name, prefix in [
        ("vibench_full", "vt3_vb_phys"),
        ("qm9s", "vt3_qm9s_phys"),
        ("qme14s", "vt3_qme14s_phys"),
        ("qm9s_scaffold", "vt3_qm9s_scaf"),
    ]:
        spec = load_dataset_spec(ds_name)
        te_idx = np.load(spec["split_file"])["test"]
        out[ds_name] = {}
        for src, tag, tgt in [("ir", "ir", "raman"), ("raman", "ra", "ir")]:
            seeds_m, preds = [], []
            tgt_arr = None
            for s in range(4):
                rd = V3_CAMP / f"runs/{prefix}_{tag}_s{s}"
                if not (rd / "summary.json").exists():
                    continue
                sm = json.loads((rd / "summary.json").read_text())
                seeds_m.append({"seed": s, "params": sm.get("params"), **sm["test"]})
                if (rd / "test_predictions.npy").exists():
                    preds.append(np.load(rd / "test_predictions.npy"))
            if not seeds_m:
                continue
            agg = agg_metric_dicts(seeds_m)
            ens_m = None
            ens_cache_p = V3_CAMP / "analysis/ENSEMBLE_QM9S_QME14S_V3.json"
            if len(preds) >= 2:
                tgt_arr = norm01_np(np.load(spec["data_dir"] / f"{tgt}.npy", mmap_mode="r")[te_idx])
                ep = np.mean(preds, axis=0)
                ens_m = summarize_metrics(per_sample_spectral_metrics(ep, tgt_arr), ep, tgt_arr)
            elif ens_cache_p.exists():
                ec = json.loads(ens_cache_p.read_text())
                if ds_name in ec and src in ec[ds_name]:
                    ens_m = ec[ds_name][src]
            out[ds_name][src] = {"seeds": seeds_m, "summary": agg, "ensemble": ens_m}
            ens_str = f" | Ens R2={ens_m['r2']:.4f} MAE={ens_m['mae']:.5f}" if ens_m else ""
            print(
                f"  [{ds_name:13s} {src:5s} ({len(seeds_m)}/4)] "
                f"R2={agg['r2']['mean']:.4f}+-{agg['r2']['sd']:.4f} peakR2={agg['peak_region_r2']['mean']:.4f} "
                f"MAE={agg['mae']['mean']:.5f}+-{agg['mae']['sd']:.5f}{ens_str}",
                flush=True,
            )
    return out


def eval_nist_and_ttpc(device: str):
    print("\n=== 2. NIST-ExpIR (n=481) 4-SEED + ENSEMBLE + ZERO-LABEL TTPE + 10-DESC PROBES ===", flush=True)
    dn = V2_CAMP / "data/nist_exp_ir"
    exp_ir = norm01_np(np.load(dn / "exp_ir.npy"))
    dft_ra = norm01_np(np.load(dn / "dft_raman.npy"))
    wn = np.load(dn / "wavenumbers_nominal.npy")
    sp = np.load(dn / "splits.npz")
    val_idx, u_idx = sp["vibench_val"], sp["unseen_test"]
    desc = pd.read_csv(dn / "descriptors_10.csv")

    ir_seeds = [s for s in range(4) if (V3_CAMP / f"runs/vt3_vb_phys_ir_s{s}/best.pt").exists()]
    ra_seeds = [s for s in range(4) if (V3_CAMP / f"runs/vt3_vb_phys_ra_s{s}/best.pt").exists()]
    if not ir_seeds:
        return None

    ir_models = [load_v3_checkpoint(str(V3_CAMP / f"runs/vt3_vb_phys_ir_s{s}/best.pt"), device)[0] for s in ir_seeds]
    ra_models = [load_v3_checkpoint(str(V3_CAMP / f"runs/vt3_vb_phys_ra_s{s}/best.pt"), device)[0] for s in ra_seeds]

    preds_d1, preds_d0, feats_all = [], [], []
    m_d1, m_d0 = [], []
    for i, s in enumerate(ir_seeds):
        p1, f_all = predict_dataset(ir_models[i], exp_ir, target_mode=2, domain_id=1, device=device, return_features=True)
        p0 = predict_dataset(ir_models[i], exp_ir[u_idx], target_mode=2, domain_id=0, device=device)
        p1_u = p1[u_idx]
        s1 = summarize_metrics(per_sample_spectral_metrics(p1_u, dft_ra[u_idx]), p1_u, dft_ra[u_idx])
        _, _, f1 = optimal_peak_matching_f1(p1_u, dft_ra[u_idx], wn, tol_cm1=20.0)
        s1["peak_f1_20"] = float(np.nanmean(f1))
        s0 = summarize_metrics(per_sample_spectral_metrics(p0, dft_ra[u_idx]), p0, dft_ra[u_idx])
        preds_d1.append(p1_u); preds_d0.append(p0); feats_all.append(f_all)
        m_d1.append({"seed": s, **s1}); m_d0.append({"seed": s, **s0})

    ens_p1 = np.mean(preds_d1, axis=0)
    ens_s1 = summarize_metrics(per_sample_spectral_metrics(ens_p1, dft_ra[u_idx]), ens_p1, dft_ra[u_idx])
    _, _, ef1 = optimal_peak_matching_f1(ens_p1, dft_ra[u_idx], wn, tol_cm1=20.0)
    ens_s1["peak_f1_20"] = float(np.nanmean(ef1))
    np.save(V3_CAMP / "analysis/nist_v3_ens_pred.npy", ens_p1.astype(np.float32))

    # Paired bootstrap dom=1 vs dom=0
    per_d1 = per_sample_spectral_metrics(ens_p1, dft_ra[u_idx])
    per_d0 = per_sample_spectral_metrics(np.mean(preds_d0, axis=0), dft_ra[u_idx])
    boot_r2 = paired_bootstrap_ci(per_d1["r2"], per_d0["r2"])

    # Zero-Label TTPE on v3 (21 physical views, strategy selected STRICTLY on NIST val 246!)
    grid_params = [(a, g, 0.0) for a in [0.980, 0.990, 1.000, 1.010, 1.020] for g in [0.85, 1.00, 1.25]]
    for g in [1.00, 1.25]:
        grid_params.extend([(1.000, g, 0.03), (1.000, g, 0.06)])

    def run_ttpe_views(X):
        V, N, L = len(grid_params), X.shape[0], X.shape[1]
        ep = np.zeros((V, N, L), dtype=np.float32)
        ev = np.zeros((V, N), dtype=np.float32)
        fp = np.zeros((V, N), dtype=np.float32)
        for vi, (a, g, b) in enumerate(grid_params):
            xv = physical_inverse_transform(X, a, g, b)
            ps = [predict_dataset(m, xv, target_mode=2, domain_id=1, device=device) for m in ir_models]
            pe = np.mean(ps, axis=0)
            ep[vi] = pe
            ev[vi] = np.std(ps, axis=0).mean(axis=1)
            if ra_models:
                xcyc = np.mean([predict_dataset(m, pe, target_mode=0, domain_id=0, device=device) for m in ra_models], axis=0)
                yfp = np.mean([predict_dataset(m, xcyc, target_mode=2, domain_id=0, device=device) for m in ir_models], axis=0)
                fp[vi] = np.abs(yfp - pe).mean(axis=1)
        return ep, ev, fp

    ep_v, ev_v, fp_v = run_ttpe_views(exp_ir[val_idx])
    best_tau, best_vr2 = 0.25, -1e9
    for tau in [0.1, 0.25, 0.5, 1.0]:
        jn = 0.5 * (ev_v / (np.median(ev_v, axis=0, keepdims=True) + 1e-8)) + 0.5 * (fp_v / (np.median(fp_v, axis=0, keepdims=True) + 1e-8))
        w = np.exp(-(jn - jn.min(axis=0, keepdims=True)) / tau)
        w = w / (w.sum(axis=0, keepdims=True) + 1e-8)
        pv = np.einsum("vn,vnl->nl", w, ep_v)
        r2v = summarize_metrics(per_sample_spectral_metrics(pv, dft_ra[val_idx]), pv, dft_ra[val_idx])["r2"]
        if r2v > best_vr2:
            best_vr2, best_tau = r2v, tau

    ep_t, ev_t, fp_t = run_ttpe_views(exp_ir[u_idx])
    jn_t = 0.5 * (ev_t / (np.median(ev_t, axis=0, keepdims=True) + 1e-8)) + 0.5 * (fp_t / (np.median(fp_t, axis=0, keepdims=True) + 1e-8))
    w_t = np.exp(-(jn_t - jn_t.min(axis=0, keepdims=True)) / best_tau)
    w_t = w_t / (w_t.sum(axis=0, keepdims=True) + 1e-8)
    p_ttpe = np.einsum("vn,vnl->nl", w_t, ep_t)
    s_ttpe = summarize_metrics(per_sample_spectral_metrics(p_ttpe, dft_ra[u_idx]), p_ttpe, dft_ra[u_idx])
    _, _, f1_tt = optimal_peak_matching_f1(p_ttpe, dft_ra[u_idx], wn, tol_cm1=20.0)
    s_ttpe["peak_f1_20"] = float(np.nanmean(f1_tt))
    s_ttpe["val_selected_tau"] = best_tau
    np.save(V3_CAMP / "analysis/nist_v3_ttpe_pred.npy", p_ttpe.astype(np.float32))
    boot_ttpe = paired_bootstrap_ci(per_sample_spectral_metrics(p_ttpe, dft_ra[u_idx])["r2"], per_d1["r2"])

    # 10-descriptor probes on NIST experimental FT-IR (exact same probe_train / probe_val / probe_test!)
    p_tr, p_va, p_te = sp["probe_train"], sp["probe_val"], sp["probe_test"]
    cols = [c for c in desc.columns if c not in ("row", "canonical_smiles", "smiles", "mol_id", "id")]

    def eval_nist_probe(X_feat):
        out_p = {}
        sc = StandardScaler().fit(X_feat[p_tr])
        Xtr, Xva, Xte = sc.transform(X_feat[p_tr]), sc.transform(X_feat[p_va]), sc.transform(X_feat[p_te])
        for c in cols:
            y = desc[c].to_numpy(dtype=np.float64)
            ba, br = 10.0, -1e9
            for a in [0.1, 1.0, 10.0, 100.0, 1000.0]:
                m = Ridge(alpha=a).fit(Xtr, y[p_tr])
                r2v = r2_score(y[p_va], m.predict(Xva))
                if r2v > br:
                    br, ba = r2v, a
            m = Ridge(alpha=ba).fit(Xtr, y[p_tr])
            out_p[c] = float(r2_score(y[p_te], m.predict(Xte)))
        out_p["mean_all"] = float(np.mean(list(out_p.values())))
        return out_p

    probe_raw = eval_nist_probe(exp_ir)
    probe_seeds = [eval_nist_probe(f) for f in feats_all]
    f_ens = np.concatenate(feats_all, axis=1)
    probe_ens = eval_nist_probe(f_ens)
    probe_raw_ens = eval_nist_probe(np.concatenate([exp_ir, f_ens], axis=1))

    agg1 = agg_metric_dicts(m_d1)
    print(f"  [NIST-481 VT3 ({len(ir_seeds)}/4)] dom=1 4-seed R2={agg1['r2']['mean']:+.4f}+-{agg1['r2']['sd']:.4f} r={agg1['pearson']['mean']:.4f} F1@20={agg1['peak_f1_20']['mean']:.4f}", flush=True)
    print(f"  [NIST-481 VT3 ENS]    R2={ens_s1['r2']:+.4f} r={ens_s1['pearson']:.4f} MAE={ens_s1['mae']:.5f} F1@20={ens_s1['peak_f1_20']:.4f}", flush=True)
    print(f"  [NIST-481 VT3 TTPE]   R2={s_ttpe['r2']:+.4f} r={s_ttpe['pearson']:.4f} MAE={s_ttpe['mae']:.5f} F1@20={s_ttpe['peak_f1_20']:.4f} (dR2={boot_ttpe['mean_diff']:+.4f}, p={boot_ttpe['p_one_sided']:.4g})", flush=True)
    print(f"  [NIST 10-Desc Probe]  Raw={probe_raw['mean_all']:.4f} | VT3 4s={np.mean([p['mean_all'] for p in probe_seeds]):.4f} | Ens={probe_ens['mean_all']:.4f} | Raw+Ens={probe_raw_ens['mean_all']:.4f}", flush=True)

    for m in ir_models + ra_models:
        del m
    torch.cuda.empty_cache()

    return {
        "n_seeds": len(ir_seeds),
        "dom1_seeds": m_d1,
        "dom1_summary": agg1,
        "dom0_summary": agg_metric_dicts(m_d0),
        "dom1_ensemble": ens_s1,
        "dom1_ttpe_ensemble": s_ttpe,
        "bootstrap_dom1_vs_dom0_r2": boot_r2,
        "bootstrap_ttpe_vs_ens_r2": boot_ttpe,
        "probes": {
            "raw": probe_raw,
            "v3_4seed_mean": float(np.mean([p["mean_all"] for p in probe_seeds])),
            "v3_ensemble": probe_ens,
            "raw_plus_v3_ens": probe_raw_ens,
        },
    }


def eval_sdbs_and_polymers(device: str):
    print("\n=== 3. SDBS-STRICT (n=54 & CV-178 + SELECTION RULES) & OPENSPECY POLYMERS ===", flush=True)
    ds = V2_CAMP / "data/sdbs_strict"
    ir_all = norm01_np(np.load(ds / "ir_all.npy"))
    ra_all = norm01_np(np.load(ds / "raman_all.npy"))
    wn = np.load(ds / "wavenumbers_nominal.npy")
    mol_df = pd.read_csv(ds / "molecules_all.csv", keep_default_na=False)
    desc = pd.read_csv(ds / "descriptors_10.csv")
    sp = np.load(ds / "splits.npz")
    te54, s178 = sp["test"], sp["all_strict"]

    sdbs_out = {}
    oof_ens = {}
    for src, tag, X, Y in [("ir", "ir", ir_all, ra_all), ("raman", "ra", ra_all, ir_all)]:
        seeds = [s for s in range(4) if (V3_CAMP / f"runs/vt3_vb_phys_{tag}_s{s}/sdbs_cv_oof_pred.npy").exists()]
        if not seeds:
            continue
        p54_list, m54_list, p178_list, m178_list = [], [], [], []
        rows_ref = None
        for s in seeds:
            rd = V3_CAMP / f"runs/vt3_vb_phys_{tag}_s{s}"
            p54 = np.load(rd / "sdbs_canon_sa_pred.npy")
            m54 = summarize_metrics(per_sample_spectral_metrics(p54, Y[te54]), p54, Y[te54])
            _, _, f1 = optimal_peak_matching_f1(p54, Y[te54], wn, tol_cm1=20.0)
            m54["peak_f1_20"] = float(np.nanmean(f1))
            p54_list.append(p54); m54_list.append({"seed": s, **m54})

            p178 = np.load(rd / "sdbs_cv_oof_pred.npy")
            r178 = np.load(rd / "sdbs_cv_oof_rows.npy")
            o = np.argsort(r178)
            rows_ref = r178[o]
            p178 = p178[o]
            m178 = summarize_metrics(per_sample_spectral_metrics(p178, Y[rows_ref]), p178, Y[rows_ref])
            _, _, f1c = optimal_peak_matching_f1(p178, Y[rows_ref], wn, tol_cm1=20.0)
            m178["peak_f1_20"] = float(np.nanmean(f1c))
            p178_list.append(p178); m178_list.append({"seed": s, **m178})

        e54 = np.mean(p54_list, axis=0)
        em54 = summarize_metrics(per_sample_spectral_metrics(e54, Y[te54]), e54, Y[te54])
        _, _, ef1 = optimal_peak_matching_f1(e54, Y[te54], wn, tol_cm1=20.0)
        em54["peak_f1_20"] = float(np.nanmean(ef1))

        e178 = np.mean(p178_list, axis=0)
        em178 = summarize_metrics(per_sample_spectral_metrics(e178, Y[rows_ref]), e178, Y[rows_ref])
        _, _, ef1c = optimal_peak_matching_f1(e178, Y[rows_ref], wn, tol_cm1=20.0)
        em178["peak_f1_20"] = float(np.nanmean(ef1c))
        oof_ens[src] = (e178, rows_ref, p178_list)

        sdbs_out[src] = {
            "n_seeds": len(seeds),
            "canon_n54_summary": agg_metric_dicts(m54_list),
            "canon_n54_ensemble": em54,
            "cv5_n178_summary": agg_metric_dicts(m178_list),
            "cv5_n178_ensemble": em178,
        }
        a54, a178 = sdbs_out[src]["canon_n54_summary"], sdbs_out[src]["cv5_n178_summary"]
        print(
            f"  [SDBS VT3 {src:5s} ({len(seeds)}/4)] "
            f"n54 R2={a54['r2']['mean']:+.4f} (Ens {em54['r2']:+.4f} r={em54['pearson']:.4f} F1={em54['peak_f1_20']:.4f}) | "
            f"CV178 R2={a178['r2']['mean']:+.4f} (Ens {em178['r2']:+.4f} r={em178['pearson']:.4f} F1={em178['peak_f1_20']:.4f})",
            flush=True,
        )

    # SDBS 9-group selection rules (when both directions exist)
    sel_out = None
    if "ir" in oof_ens and "raman" in oof_ens:
        pred_ra_ens, rows_ref, _ = oof_ens["ir"]
        pred_ir_ens, _, _ = oof_ens["raman"]
        true_ir, true_ra = ir_all[rows_ref], ra_all[rows_ref]
        mols = [Chem.MolFromSmiles(s) for s in mol_df.iloc[rows_ref]["canonical_smiles"].tolist()]
        groups = [
            ("Carbonyl (C=O)", "[CX3]=[OX1]", (1630, 1820)),
            ("Hydroxyl (O-H)", "[OX2H]", (3100, 3680)),
            ("Alkene (C=C)", "[CX3]=[CX3]", (1580, 1690)),
            ("Aromatic ring", "c1ccccc1", (1450, 1630)),
            ("Aliphatic C-H", "[CX4H1,CX4H2,CX4H3]", (2800, 3030)),
            ("C-O (ether/ester/alc)", "[#6][OX2]", (1000, 1300)),
            ("Amine/Amide (N-H)", "[NX3;H2,H1]", (3200, 3550)),
            ("Nitrile/Alkyne (C#N/C#C)", "[CX2]#[NX1,CX2]", (2100, 2290)),
            ("C-Cl / C-Br halogen", "[#6][Cl,Br]", (500, 820)),
        ]
        sel_out = {}
        for gname, smarts, (w0, w1) in groups:
            pat = Chem.MolFromSmarts(smarts)
            has = np.array([m.HasSubstructMatch(pat) for m in mols], dtype=bool)
            if has.sum() < 5 or (~has).sum() < 5:
                continue
            wm = (wn >= w0) & (wn <= w1)
            def wsel(arr):
                mx = arr[:, wm].max(axis=1)
                return float(mx[has].mean() / max(mx[~has].mean(), 1e-6))
            def wrec(pred, true):
                hits, tot = 0, 0
                for i in np.where(has)[0]:
                    tp, _ = find_peaks(true[i], height=0.12, prominence=0.04, distance=3)
                    tp_w = tp[(wn[tp] >= w0) & (wn[tp] <= w1)]
                    if len(tp_w) == 0: continue
                    pp, _ = find_peaks(pred[i], height=0.08, prominence=0.025, distance=3)
                    for p in tp_w:
                        tot += 1
                        if len(pp) > 0 and np.min(np.abs(wn[pp] - wn[p])) <= 25.0:
                            hits += 1
                return float(hits / tot) if tot > 0 else None
            sel_out[gname] = {
                "n_with": int(has.sum()),
                "true_ir_sel": wsel(true_ir), "pred_ir_sel": wsel(pred_ir_ens), "recall_ir_25": wrec(pred_ir_ens, true_ir),
                "true_ra_sel": wsel(true_ra), "pred_ra_sel": wsel(pred_ra_ens), "recall_ra_25": wrec(pred_ra_ens, true_ra),
            }
        print(f"  [SDBS O-H Mutual Exclusion VT3] IR sel True={sel_out['Hydroxyl (O-H)']['true_ir_sel']:.2f}x Pred={sel_out['Hydroxyl (O-H)']['pred_ir_sel']:.2f}x (rec={sel_out['Hydroxyl (O-H)']['recall_ir_25']*100:.1f}%) | Ra sel True={sel_out['Hydroxyl (O-H)']['true_ra_sel']:.2f}x Pred={sel_out['Hydroxyl (O-H)']['pred_ra_sel']:.2f}x", flush=True)

    # SDBS 5-fold CV 10-descriptor linear Ridge probes (exact protocol matching v2!)
    sdbs_probes = {}
    folds = np.zeros(len(s178), dtype=np.int64)
    for f in range(5):
        te_rows_f = set(sp[f"fold{f}_test"].tolist())
        for i, r in enumerate(s178):
            if int(r) in te_rows_f:
                folds[i] = f
    y_sub = desc.iloc[s178].reset_index(drop=True)
    for src, tag, tmode, X_all in [("ir", "ir", 2, ir_all), ("raman", "ra", 0, ra_all)]:
        seeds = [s for s in range(4) if (V3_CAMP / f"runs/vt3_vb_phys_{tag}_s{s}/best.pt").exists()]
        if not seeds:
            continue
        X_raw = X_all[s178]
        raw_res = eval_ridge_cv5(X_raw, y_sub, folds)
        feats_d1, dom1_runs = [], []
        for s in seeds:
            m, _ = load_v3_checkpoint(str(V3_CAMP / f"runs/vt3_vb_phys_{tag}_s{s}/best.pt"), device)
            _, f1 = predict_dataset(m, X_raw, target_mode=tmode, domain_id=1, device=device, return_features=True)
            del m; torch.cuda.empty_cache()
            feats_d1.append(f1)
            dom1_runs.append(eval_ridge_cv5(f1, y_sub, folds))
        f_ens = np.concatenate(feats_d1, axis=1)
        ens_res = eval_ridge_cv5(f_ens, y_sub, folds)
        comb_res = eval_ridge_cv5(np.concatenate([X_raw, f_ens], axis=1), y_sub, folds)
        keys = dom1_runs[0].keys()
        sdbs_probes[src] = {
            "raw": raw_res,
            "v3_4seed": {k: {"mean": float(np.mean([r[k] for r in dom1_runs])), "sd": float(np.std([r[k] for r in dom1_runs], ddof=1)) if len(dom1_runs) > 1 else 0.0} for k in keys},
            "v3_ensemble": ens_res,
            "raw_plus_v3_ens": comb_res,
        }
        print(
            f"  [SDBS 10-Desc Probe {src:5s}] Raw={raw_res['mean_all']:.4f} | VT3 4s={sdbs_probes[src]['v3_4seed']['mean_all']['mean']:.4f} | "
            f"Ens={ens_res['mean_all']:.4f} | Raw+Ens={comb_res['mean_all']:.4f}",
            flush=True,
        )

    # OpenSpecy Polymers 4-seed + Ensemble
    dp = V2_CAMP / "data/openspecy_polymers"
    p_meta = pd.read_csv(dp / "metadata.csv")
    poly_out = {}
    for src, tag, mod_want in [("ir", "ir", "ftir"), ("raman", "ra", "raman")]:
        seeds = [s for s in range(4) if (V3_CAMP / f"runs/vt3_vb_phys_{tag}_s{s}/openspecy_{mod_want}_dom1_features.npy").exists()]
        if not seeds:
            continue
        sub = p_meta["spectrum_type"].str.lower() == mod_want
        y_p = p_meta.loc[sub, "polymer_class"].to_numpy()
        feats = [np.load(V3_CAMP / f"runs/vt3_vb_phys_{tag}_s{s}/openspecy_{mod_want}_dom1_features.npy") for s in seeds]
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        def eval_f(Fmat):
            oof = np.empty_like(y_p)
            for tr_i, te_i in skf.split(Fmat, y_p):
                sc = StandardScaler().fit(Fmat[tr_i])
                clf = LogisticRegression(C=5.0, max_iter=1000).fit(sc.transform(Fmat[tr_i]), y_p[tr_i])
                oof[te_i] = clf.predict(sc.transform(Fmat[te_i]))
            return {"accuracy": float(accuracy_score(y_p, oof)), "macro_f1": float(f1_score(y_p, oof, average="macro"))}
        s_res = [eval_f(f) for f in feats]
        e_res = eval_f(np.concatenate(feats, axis=1))
        poly_out[mod_want] = {
            "n": int(len(y_p)), "n_seeds": len(seeds),
            "single_acc_mean": float(np.mean([x["accuracy"] for x in s_res])),
            "single_f1_mean": float(np.mean([x["macro_f1"] for x in s_res])),
            "single_f1_sd": float(np.std([x["macro_f1"] for x in s_res], ddof=1)) if len(s_res) > 1 else 0.0,
            "ensemble": e_res,
        }
        print(f"  [OpenSpecy VT3 {mod_want.upper():5s} ({len(seeds)}/4)] Single F1={poly_out[mod_want]['single_f1_mean']:.4f}+-{poly_out[mod_want]['single_f1_sd']:.4f} | Ens Acc={e_res['accuracy']:.4f} Macro-F1={e_res['macro_f1']:.4f}", flush=True)

    return sdbs_out, sel_out, sdbs_probes, poly_out, oof_ens


def eval_conformal_v3(device: str, oof_ens: dict):
    print("\n=== 4. UNIFIED 9-BENCHMARK CONFORMAL CALIBRATION (1-Model Fixed-Point vs 4-Seed Ens vs Hybrid) ===", flush=True)
    out = {}
    ir_seeds = [s for s in range(4) if (V3_CAMP / f"runs/vt3_vb_phys_ir_s{s}/best.pt").exists()]
    ra_seeds = [s for s in range(4) if (V3_CAMP / f"runs/vt3_vb_phys_ra_s{s}/best.pt").exists()]
    if len(ir_seeds) >= 2 and len(ra_seeds) >= 2:
        n_pair = min(len(ir_seeds), len(ra_seeds))
        ir_m = [load_v3_checkpoint(str(V3_CAMP / f"runs/vt3_vb_phys_ir_s{s}/best.pt"), device)[0] for s in ir_seeds[:n_pair]]
        ra_m = [load_v3_checkpoint(str(V3_CAMP / f"runs/vt3_vb_phys_ra_s{s}/best.pt"), device)[0] for s in ra_seeds[:n_pair]]

        vb_spec = load_dataset_spec("vibench_full")
        vb_te = np.load(vb_spec["split_file"])["test"]
        vb_ir = norm01_np(np.load(vb_spec["data_dir"] / "ir.npy", mmap_mode="r")[vb_te])
        vb_ra = norm01_np(np.load(vb_spec["data_dir"] / "raman.npy", mmap_mode="r")[vb_te])

        dn = V2_CAMP / "data/nist_exp_ir"
        nu = np.load(dn / "splits.npz")["unseen_test"]
        nist_ir = norm01_np(np.load(dn / "exp_ir.npy")[nu])
        nist_ra = norm01_np(np.load(dn / "dft_raman.npy")[nu])

        for bname, X, Y, fwd_m, bwd_m, fm, bm, dom in [
            ("vibench_ir2ra", vb_ir, vb_ra, ir_m, ra_m, 2, 0, 0),
            ("vibench_ra2ir", vb_ra, vb_ir, ra_m, ir_m, 0, 2, 0),
            ("nist_481_zs", nist_ir, nist_ra, ir_m, ra_m, 2, 0, 1),
        ]:
            ps, fps = [], []
            for i in range(n_pair):
                yh = predict_dataset(fwd_m[i], X, target_mode=fm, domain_id=dom, device=device, batch_size=256)
                xc = predict_dataset(bwd_m[i], yh, target_mode=bm, domain_id=0, device=device, batch_size=256)
                yf = predict_dataset(fwd_m[i], xc, target_mode=fm, domain_id=0, device=device, batch_size=256)
                ps.append(yh); fps.append(np.abs(yf - yh).mean(axis=1))
            p_ens = np.mean(ps, axis=0)
            u_std = np.std(ps, axis=0).mean(axis=1)
            u_fp0 = fps[0]
            u_fpm = np.mean(fps, axis=0)
            u_hyb = u_std / (np.median(u_std) + 1e-8) + 0.5 * u_fpm / (np.median(u_fpm) + 1e-8)

            rep_1m = eval_uncertainty_and_conformal(ps[0], Y, {"single_fixed_point": u_fp0}, n_splits=200)
            rep_en = eval_uncertainty_and_conformal(p_ens, Y, {"ens_std": u_std, "hybrid_ens_fp": u_hyb}, n_splits=200)
            out[bname] = {"single_model_fp": rep_1m["scores"]["single_fixed_point"], "ensemble": rep_en["scores"]}
            r1 = rep_1m["scores"]["single_fixed_point"]
            re = rep_en["scores"]["ens_std"]
            rh = rep_en["scores"]["hybrid_ens_fp"]
            print(
                f"  [CONF {bname:14s}] 1-Model FP rho={r1['spearman_rho']:.3f} cov={r1['conformal_95_cov_mean']*100:.1f}% ref50={r1['referral_50_delta_pct']:+.1f}% | "
                f"Ens Std rho={re['spearman_rho']:.3f} cov={re['conformal_95_cov_mean']*100:.1f}% ref50={re['referral_50_delta_pct']:+.1f}% | "
                f"Hybrid rho={rh['spearman_rho']:.3f}",
                flush=True,
            )
        for m in ir_m + ra_m:
            del m
        torch.cuda.empty_cache()

    # SDBS CV-178 & RRUFF 4-seed ensemble conformal
    ds = V2_CAMP / "data/sdbs_strict"
    ir_s, ra_s = norm01_np(np.load(ds / "ir_all.npy")), norm01_np(np.load(ds / "raman_all.npy"))
    for src, Y_all in [("ir", ra_s), ("raman", ir_s)]:
        if src in oof_ens and len(oof_ens[src][2]) >= 2:
            pe, rr, plist = oof_ens[src]
            u_std = np.std(plist, axis=0).mean(axis=1)
            rep = eval_uncertainty_and_conformal(pe, Y_all[rr], {"ens_std": u_std}, n_splits=200)
            out[f"sdbs_cv178_{src}"] = rep["scores"]["ens_std"]
            r = rep["scores"]["ens_std"]
            print(f"  [CONF sdbs_cv178_{src:5s}] Ens Std rho={r['spearman_rho']:.3f} cov={r['conformal_95_cov_mean']*100:.1f}% ref50={r['referral_50_delta_pct']:+.1f}%", flush=True)

    d_rp = V2_CAMP / "data/rruff_processed"
    r_ir, r_ra = np.load(d_rp / "ir_native.npy"), np.load(d_rp / "raman_native.npy")
    sp_rp = np.load(d_rp / "splits.npz")
    for sk in ["specimen", "species"]:
        te = sp_rp[f"{sk}_test"]
        for src, Y_all in [("ir", r_ra), ("raman", r_ir)]:
            ps = [np.load(V3_CAMP / f"runs/rruff_v3_4seed/rp_{sk}_{src}_vt3_s{s}/pred_test.npy") for s in range(4) if (V3_CAMP / f"runs/rruff_v3_4seed/rp_{sk}_{src}_vt3_s{s}/pred_test.npy").exists()]
            if len(ps) >= 2:
                pe = np.mean(ps, axis=0)
                u_std = np.std(ps, axis=0).mean(axis=1)
                rep = eval_uncertainty_and_conformal(pe, Y_all[te], {"ens_std": u_std}, n_splits=200)
                out[f"rruff_{sk}_{src}"] = rep["scores"]["ens_std"]
                r = rep["scores"]["ens_std"]
                print(f"  [CONF rruff_{sk}_{src:5s}] Ens Std rho={r['spearman_rho']:.3f} cov={r['conformal_95_cov_mean']*100:.1f}% ref50={r['referral_50_delta_pct']:+.1f}%", flush=True)
    return out


def eval_qm9s_chemistry_v3(device: str = "cuda"):
    print("\n=== 5. QM9S CHEMICAL FIDELITY AUDIT (VibraTrans-v3) ===", flush=True)
    ir_seeds = [s for s in range(4) if (V3_CAMP / f"runs/vt3_qm9s_phys_ir_s{s}/best.pt").exists() or (V3_CAMP / f"runs/vt3_qm9s_phys_ir_s{s}/test_predictions.npy").exists()]
    ra_seeds = [s for s in range(4) if (V3_CAMP / f"runs/vt3_qm9s_phys_ra_s{s}/best.pt").exists() or (V3_CAMP / f"runs/vt3_qm9s_phys_ra_s{s}/test_predictions.npy").exists()]
    if not ir_seeds and not ra_seeds:
        print("  (QM9S v3 predictions not ready yet; skipping)", flush=True)
        return None

    qm_spec = load_dataset_spec("qm9s")
    te_rows = np.load(qm_spec["split_file"])["test"]
    pos_map = {int(r): i for i, r in enumerate(te_rows)}
    wn = np.load(ROOT / "data/qm9s/paired/wavenumbers.npy")
    ir_te = norm01_np(np.load(ROOT / "data/qm9s/paired/ir.npy", mmap_mode="r")[te_rows])
    ra_te = norm01_np(np.load(ROOT / "data/qm9s/paired/raman.npy", mmap_mode="r")[te_rows])
    mols_df = pd.read_csv(ROOT / "data/qm9s/paired/molecules.csv", keep_default_na=False)
    smis_te = mols_df.iloc[te_rows]["smiles"].tolist() if "smiles" in mols_df.columns else mols_df.iloc[te_rows]["canonical_smiles"].tolist()
    rdmols = [Chem.MolFromSmiles(s) for s in smis_te]

    def get_qm_pred(tag: str, s: int):
        np_p = V3_CAMP / f"runs/vt3_qm9s_phys_{tag}_s{s}/test_predictions.npy"
        if np_p.exists():
            return np.load(np_p)
        m, _ = load_v3_checkpoint(str(V3_CAMP / f"runs/vt3_qm9s_phys_{tag}_s{s}/best.pt"), device)
        X_in = ir_te if tag == "ir" else ra_te
        tmode = 2 if tag == "ir" else 0
        p = predict_dataset(m, X_in, target_mode=tmode, domain_id=0, device=device, batch_size=256)
        del m; torch.cuda.empty_cache()
        return p

    pred_cache = {}
    out = {"ir_seeds": ir_seeds, "ra_seeds": ra_seeds}
    if ra_seeds:
        old_pairs = pd.read_csv(ROOT / "deliverables/carbonyl_structure_controls/pair_shifts.csv")
        pairs = old_pairs[old_pairs.seed == 0].copy().sort_values("pair_id").reset_index(drop=True)
        u_idx = np.array([pos_map[int(r)] for r in pairs.unsaturated_row])
        s_idx = np.array([pos_map[int(r)] for r in pairs.saturated_row])
        w_co = (wn >= 1600.0) & (wn <= 1900.0); wn_co = wn[w_co]
        ref_shift = wn_co[np.argmax(ir_te[u_idx][:, w_co], axis=1)] - wn_co[np.argmax(ir_te[s_idx][:, w_co], axis=1)]
        adj = (pairs["contrast"].str.lower().to_numpy() == "adjacent"); non = ~adj

        ks = []
        for s in ra_seeds:
            p = get_qm_pred("ra", s)
            pred_cache[("ra", s)] = p
            psh = wn_co[np.argmax(p[u_idx][:, w_co], axis=1)] - wn_co[np.argmax(p[s_idx][:, w_co], axis=1)]
            err = np.abs(psh - ref_shift)
            ks.append({
                "seed": s,
                "all_38_correct": int(np.sum(np.sign(psh) == np.sign(ref_shift))),
                "all_38_sign_acc": float(np.mean(np.sign(psh) == np.sign(ref_shift))),
                "adj_25_mae_cm1": float(err[adj].mean()),
                "non_13_mae_cm1": float(err[non].mean()),
                "per_pair_pred_shift": psh.tolist(),
            })
        out["ketone_38pairs"] = {
            "per_seed": ks,
            "sign_acc_mean": float(np.mean([k["all_38_sign_acc"] for k in ks])),
            "adj_25_mae_mean": float(np.mean([k["adj_25_mae_cm1"] for k in ks])),
            "non_13_mae_mean": float(np.mean([k["non_13_mae_cm1"] for k in ks])),
        }
        print(
            f"  [QM9S 38-Ketone VT3 ({len(ra_seeds)}/4)] sign={out['ketone_38pairs']['sign_acc_mean']*100:.1f}% | "
            f"Adj MAE={out['ketone_38pairs']['adj_25_mae_mean']:.2f} cm-1 | Non-adj MAE={out['ketone_38pairs']['non_13_mae_mean']:.2f} cm-1",
            flush=True,
        )
        pair_out = pairs[["pair_id", "contrast", "carbonyl_in_ring", "unsaturated_row", "saturated_row"]].copy()
        pair_out["reference_shift"] = ref_shift
        pair_out["pred_shift_mean"] = np.mean([k["per_pair_pred_shift"] for k in ks], axis=0)
        pair_out["pred_shift_sd"] = np.std([k["per_pair_pred_shift"] for k in ks], axis=0, ddof=1) if len(ks) > 1 else 0.0
        pair_out.to_csv(V3_CAMP / "analysis/qm9s_ketone_38pairs_v3.csv", index=False)

    # 8 Functional Groups & Source-Support Recovery (exact protocol matching v2!)
    def match_1to1(true_p, pred_p, tol=20):
        m_out = np.zeros(len(true_p), dtype=bool)
        if len(true_p) == 0 or len(pred_p) == 0:
            return m_out
        d = np.abs(true_p[:, None] - pred_p[None, :])
        pen = (len(true_p) + 1) * (tol + 1)
        cost = np.concatenate([np.where(d <= tol, d, pen * 10), np.full((len(true_p), len(true_p)), pen)], axis=1)
        a, b = linear_sum_assignment(cost)
        valid = b < len(pred_p)
        m_out[a[valid]] = d[a[valid], b[valid]] <= tol
        return m_out

    groups_df = pd.read_csv(ROOT / "deliverables/figure3_pair_scatter_20261009/groups.csv")
    group_masks = {}
    for _, row in groups_df.iterrows():
        pat = Chem.MolFromSmarts(row["smarts"])
        group_masks[row["group"]] = np.array([m.HasSubstructMatch(pat) for m in rdmols], dtype=bool)

    fg_summary = {"ir_to_raman": {}, "raman_to_ir": {}}
    support_summary = {}
    for direction, seeds, tag, src_arr, tgt_arr in [
        ("ir_to_raman", ir_seeds, "ir", ir_te, ra_te),
        ("raman_to_ir", ra_seeds, "ra", ra_te, ir_te),
    ]:
        if not seeds:
            continue
        src_max10 = maximum_filter1d(src_arr, size=21, axis=1)
        tgt_peaks = [find_peaks(tgt_arr[i], prominence=0.05, distance=10)[0] for i in range(len(tgt_arr))]
        seed_fg = {g: [] for g in group_masks}
        seed_sup = {"weak": [], "intermediate": [], "strong": [], "overall": []}
        for s in seeds:
            p_raw = pred_cache[(tag, s)] if (tag, s) in pred_cache else get_qm_pred(tag, s)
            p_norm = norm01_np(p_raw)
            sup_hits = {"weak": 0, "intermediate": 0, "strong": 0}
            sup_tot = {"weak": 0, "intermediate": 0, "strong": 0}
            mol_f1 = np.zeros(len(tgt_arr), dtype=np.float64)
            g_hits = {g: 0 for g in group_masks}
            g_tot_t = {g: 0 for g in group_masks}
            g_tot_p = {g: 0 for g in group_masks}
            for i in range(len(tgt_arr)):
                tp = tgt_peaks[i]
                pp = find_peaks(p_norm[i], prominence=0.05, distance=10)[0]
                m_t = match_1to1(tp, pp, tol=20)
                if len(tp) + len(pp) > 0:
                    mol_f1[i] = 2.0 * m_t.sum() / (len(tp) + len(pp))
                for j, pk in enumerate(tp):
                    sv = src_max10[i, pk]
                    bucket = "weak" if sv < 0.05 else ("intermediate" if sv < 0.20 else "strong")
                    sup_tot[bucket] += 1
                    if m_t[j]:
                        sup_hits[bucket] += 1
                for _, grow in groups_df.iterrows():
                    g = grow["group"]
                    if not group_masks[g][i]:
                        continue
                    w0, w1 = grow["window_low"], grow["window_high"]
                    tp_w = tp[(wn[tp] >= w0) & (wn[tp] <= w1)]
                    pp_w = pp[(wn[pp] >= w0) & (wn[pp] <= w1)]
                    mw = match_1to1(tp_w, pp_w, tol=20)
                    g_hits[g] += int(mw.sum())
                    g_tot_t[g] += len(tp_w)
                    g_tot_p[g] += len(pp_w)
            for b in ["weak", "intermediate", "strong"]:
                seed_sup[b].append(sup_hits[b] / max(sup_tot[b], 1))
            seed_sup["overall"].append(sum(sup_hits.values()) / max(sum(sup_tot.values()), 1))
            for g in group_masks:
                seed_fg[g].append({
                    "window_recall": g_hits[g] / max(g_tot_t[g], 1),
                    "window_f1": 2.0 * g_hits[g] / max(g_tot_t[g] + g_tot_p[g], 1),
                    "whole_spec_f1": float(mol_f1[group_masks[g]].mean()),
                })
        for g in group_masks:
            fg_summary[direction][g] = {
                "n_molecules": int(group_masks[g].sum()),
                "window_recall_mean": float(np.mean([x["window_recall"] for x in seed_fg[g]])),
                "window_f1_mean": float(np.mean([x["window_f1"] for x in seed_fg[g]])),
                "whole_spec_f1_mean": float(np.mean([x["whole_spec_f1"] for x in seed_fg[g]])),
                "whole_spec_f1_sd": float(np.std([x["whole_spec_f1"] for x in seed_fg[g]], ddof=1)) if len(seeds) > 1 else 0.0,
            }
        support_summary[direction] = {
            b: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0}
            for b, v in seed_sup.items()
        }
        print(
            f"  [QM9S Source Support VT3 {direction}] weak={support_summary[direction]['weak']['mean']*100:.1f}% "
            f"inter={support_summary[direction]['intermediate']['mean']*100:.1f}% "
            f"strong={support_summary[direction]['strong']['mean']*100:.1f}% "
            f"overall={support_summary[direction]['overall']['mean']*100:.1f}%",
            flush=True,
        )
    out["functional_groups"] = fg_summary
    out["source_support"] = support_summary

    # Held-out QM9S 10-Descriptor Ridge Probe (exact split matching v2!)
    desc_rows = [
        [
            Crippen.MolLogP(m), rdMolDescriptors.CalcTPSA(m), Descriptors.MolWt(m),
            rdMolDescriptors.CalcNumHBA(m), rdMolDescriptors.CalcNumHBD(m),
            rdMolDescriptors.CalcNumRotatableBonds(m), rdMolDescriptors.CalcNumAromaticRings(m),
            rdMolDescriptors.CalcFractionCSP3(m), m.GetNumHeavyAtoms(), QED.qed(m),
        ]
        for m in rdmols
    ]
    dcols = ["logP", "TPSA", "MW", "HBA", "HBD", "RotBonds", "AromRings", "FractionCSP3", "HeavyAtoms", "QED"]
    Y_desc = np.asarray(desc_rows, dtype=np.float64)
    perm = np.random.default_rng(42).permutation(len(Y_desc))
    ptr, pva, pte = perm[:11000], perm[11000:13500], perm[13500:]

    def eval_qm_probe(X):
        sc = StandardScaler().fit(X[ptr])
        Xtr, Xva, Xte = sc.transform(X[ptr]), sc.transform(X[pva]), sc.transform(X[pte])
        res = {}
        for j, c in enumerate(dcols):
            y = Y_desc[:, j]
            ba, bv = 10.0, -1e9
            for a in [0.1, 1.0, 10.0, 100.0, 1000.0]:
                m = Ridge(alpha=a).fit(Xtr, y[ptr])
                v = r2_score(y[pva], m.predict(Xva))
                if v > bv:
                    bv, ba = v, a
            m = Ridge(alpha=ba).fit(Xtr, y[ptr])
            res[c] = float(r2_score(y[pte], m.predict(Xte)))
        res["mean10"] = float(np.mean([res[c] for c in dcols]))
        return res

    probes = {}
    for src, X_raw, seeds, tag in [("ir", ir_te, ir_seeds, "ir"), ("raman", ra_te, ra_seeds, "ra")]:
        f_seeds = [s for s in seeds if (V3_CAMP / f"runs/vt3_qm9s_phys_{tag}_s{s}/test_features.npy").exists()]
        if not f_seeds:
            continue
        raw_r = eval_qm_probe(X_raw)
        v3_runs, f_list = [], []
        for s in f_seeds:
            f = np.load(V3_CAMP / f"runs/vt3_qm9s_phys_{tag}_s{s}/test_features.npy")
            f_list.append(f)
            v3_runs.append(eval_qm_probe(f))
        ens_r = eval_qm_probe(np.concatenate(f_list, axis=1)) if len(f_list) >= 2 else v3_runs[0]
        probes[src] = {
            "raw": raw_r,
            "v3_4seed": {c: {"mean": float(np.mean([r[c] for r in v3_runs])), "sd": float(np.std([r[c] for r in v3_runs], ddof=1)) if len(v3_runs) > 1 else 0.0} for c in dcols + ["mean10"]},
            "v3_ensemble": ens_r,
        }
        print(
            f"  [QM9S 10-Desc Probe VT3 {src:5s}] Raw mean10={raw_r['mean10']:.3f} | "
            f"VT3 4s mean10={probes[src]['v3_4seed']['mean10']['mean']:.3f} (logP={probes[src]['v3_4seed']['logP']['mean']:.3f}, TPSA={probes[src]['v3_4seed']['TPSA']['mean']:.3f}) | "
            f"Ens mean10={ens_r['mean10']:.3f}",
            flush=True,
        )
    out["test_probes_10desc"] = probes
    return out


def eval_confidence_gated_dualview_retrieval_v3(device: str):
    print("\n=== 6. CONFIDENCE-GATED CLOSED-LOOP DUAL-VIEW RETRIEVAL (VibraTrans-v3) ===", flush=True)
    ir_ret_seeds = [s for s in range(4) if (V3_CAMP / f"runs/vt3_ret_ir_s{s}/best.pt").exists()]
    ra_ret_seeds = [s for s in range(4) if (V3_CAMP / f"runs/vt3_ret_ra_s{s}/best.pt").exists()]
    if not ir_ret_seeds and not ra_ret_seeds:
        print("  (VibraTrans-v3 retrievers not ready yet; skipping)", flush=True)
        return None

    from probe_dualview_retrieval import build_tasks, encode_gallery, encode_queries, paired_bootstrap_delta, row_zscore, score_sim
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(UPGRADE_DIR / "vib2mol/models/MolTokenizer"), local_files_only=True)
    out = {}

    for src, comp in [("ir", "raman"), ("raman", "ir")]:
        tag_s = "ir" if src == "ir" else "ra"
        tag_c = "ra" if src == "ir" else "ir"
        s_seeds = ir_ret_seeds if src == "ir" else ra_ret_seeds
        c_seeds = ra_ret_seeds if src == "ir" else ir_ret_seeds
        if not s_seeds:
            continue
        tasks = build_tasks(src)
        tmode_s = 2 if src == "ir" else 0
        tmode_c = 0 if src == "ir" else 2

        # Step 1: Direct similarity matrices across available seeds
        sim_dir = {t: [] for t in tasks}
        for s in s_seeds:
            bb, _ = load_v3_checkpoint(str(V3_CAMP / f"runs/vt3_vb_phys_{tag_s}_s{s}/best.pt"), device)
            ret = VibraTransV3Retriever(bb, target_mode=tmode_s, device=device)
            st = torch.load(V3_CAMP / f"runs/vt3_ret_{tag_s}_s{s}/best.pt", map_location=device, weights_only=False)
            ret.load_state_dict(st["model"]); ret.eval()
            gcache = {}
            for tname, (X_q, _, _, g_k, _, _, dom_id) in tasks.items():
                gkey = (len(g_k), g_k[0], g_k[-1])
                if gkey not in gcache:
                    gcache[gkey] = encode_gallery(ret, tokenizer, g_k, device)
                q = encode_queries(ret, X_q, dom_id, device)
                sim_dir[tname].append(q @ gcache[gkey].T)
            del ret; torch.cuda.empty_cache()

        # Step 2: Virtual complementary spectra + Fixed-Point Translation Uncertainty (for confidence gating!)
        has_dual = (len(c_seeds) > 0)
        sim_tr_ens = {t: None for t in tasks}
        u_fp_ens = {t: None for t in tasks}
        if has_dual:
            tr_seeds = [s for s in range(4) if (V3_CAMP / f"runs/vt3_vb_phys_{tag_s}_s{s}/best.pt").exists()]
            bwd_seeds = [s for s in range(4) if (V3_CAMP / f"runs/vt3_vb_phys_{tag_c}_s{s}/best.pt").exists()]
            tr_m = [load_v3_checkpoint(str(V3_CAMP / f"runs/vt3_vb_phys_{tag_s}_s{s}/best.pt"), device)[0] for s in tr_seeds]
            bwd_m = [load_v3_checkpoint(str(V3_CAMP / f"runs/vt3_vb_phys_{tag_c}_s{s}/best.pt"), device)[0] for s in bwd_seeds]
            trans_ens = {}
            for tname, (X_q, _, _, _, _, _, dom_id) in tasks.items():
                ps = [predict_dataset(m, X_q, target_mode=tmode_s, domain_id=dom_id, device=device, batch_size=256) for m in tr_m]
                pe = norm01_np(np.mean(ps, axis=0))
                trans_ens[tname] = pe
                # Fixed-point translation uncertainty (zero-label!)
                xc = np.mean([predict_dataset(m, pe, target_mode=tmode_c, domain_id=0, device=device, batch_size=256) for m in bwd_m], axis=0)
                yf = np.mean([predict_dataset(m, xc, target_mode=tmode_s, domain_id=0, device=device, batch_size=256) for m in tr_m], axis=0)
                u_fp_ens[tname] = np.abs(yf - pe).mean(axis=1)
            for m in tr_m + bwd_m: del m
            torch.cuda.empty_cache()

            sim_tr_seeds = {t: [] for t in tasks}
            for s in c_seeds:
                bb, _ = load_v3_checkpoint(str(V3_CAMP / f"runs/vt3_vb_phys_{tag_c}_s{s}/best.pt"), device)
                ret = VibraTransV3Retriever(bb, target_mode=tmode_c, device=device)
                st = torch.load(V3_CAMP / f"runs/vt3_ret_{tag_c}_s{s}/best.pt", map_location=device, weights_only=False)
                ret.load_state_dict(st["model"]); ret.eval()
                gcache = {}
                for tname, (_, _, _, g_k, _, _, _) in tasks.items():
                    gkey = (len(g_k), g_k[0], g_k[-1])
                    if gkey not in gcache:
                        gcache[gkey] = encode_gallery(ret, tokenizer, g_k, device)
                    q = encode_queries(ret, trans_ens[tname], domain_id=0, device=device)
                    sm = q @ gcache[gkey].T
                    sim_tr_seeds[tname].append(sm)
                    sim_tr_ens[tname] = sm if sim_tr_ens[tname] is None else (sim_tr_ens[tname] + sm)
                del ret; torch.cuda.empty_cache()
            for tname in tasks:
                sim_tr_ens[tname] = sim_tr_ens[tname] / len(c_seeds)

        # Select lambda* and confidence-gating threshold tau_95 STRICTLY on vibench_val_5173!
        _, _, qfv, _, gfv, gtv, _ = tasks["vibench_val_5173"]
        ens_d_v = np.mean(sim_dir["vibench_val_5173"], axis=0)
        best_lam, best_mode, best_mrr = 0.0, "raw", -1.0
        tau_95 = float(np.quantile(u_fp_ens["vibench_val_5173"], 0.95)) if has_dual else 1.0
        if has_dual:
            ens_t_v = sim_tr_ens["vibench_val_5173"]
            for mode in ["raw", "zscore"]:
                sd = row_zscore(ens_d_v) if mode == "zscore" else ens_d_v
                st = row_zscore(ens_t_v) if mode == "zscore" else ens_t_v
                for lam in [0.0, 0.10, 0.15, 0.20, 0.25, 0.30]:
                    r, _, _ = score_sim((1.0 - lam) * sd + lam * st, qfv, gfv, gtv)
                    if r["all"]["mrr"] > best_mrr:
                        best_mrr, best_lam, best_mode = r["all"]["mrr"], lam, mode

        out[src] = {"n_seeds": len(s_seeds), "val_lam": best_lam, "val_mode": best_mode, "tau_95_fp": tau_95, "tasks": {}}
        for tname, (_, _, qf, _, gf, gt, _) in tasks.items():
            # Single-seed direct stats
            s_dir_res = [score_sim(sim_dir[tname][i], qf, gf, gt)[0] for i in range(len(s_seeds))]
            ens_d = np.mean(sim_dir[tname], axis=0)
            r_ed, ra_ed, ri_ed = score_sim(ens_d, qf, gf, gt)

            r_tr_only = r_gated = r_ungated = boot_g = None
            s_dual_res = []
            if has_dual:
                ens_t = sim_tr_ens[tname]
                r_tr_only, _, _ = score_sim(ens_t, qf, gf, gt)
                sd = row_zscore(ens_d) if best_mode == "zscore" else ens_d
                st = row_zscore(ens_t) if best_mode == "zscore" else ens_t
                r_ungated, _, _ = score_sim((1.0 - best_lam) * sd + best_lam * st, qf, gf, gt)
                # Smooth confidence gate: lambda_i = best_lam * sigmoid((tau_95 - u_fp_i) / (0.15 * tau_95))
                u = u_fp_ens[tname]
                gate = 1.0 / (1.0 + np.exp(np.clip((u - tau_95) / (0.15 * tau_95 + 1e-8), -20, 20)))
                lam_i = (best_lam * gate)[:, None]
                r_gated, ra_g, ri_g = score_sim((1.0 - lam_i) * sd + lam_i * st, qf, gf, gt)
                boot_g = {"all": paired_bootstrap_delta(ra_g, ra_ed), "same_formula": paired_bootstrap_delta(ri_g, ri_ed) if len(ri_g) > 0 else None}
                # Fair 1-seed paired single-model Confidence-Gated Dual-View!
                n_pair_ret = min(len(sim_dir[tname]), len(sim_tr_seeds[tname]))
                for i in range(n_pair_ret):
                    sdi = row_zscore(sim_dir[tname][i]) if best_mode == "zscore" else sim_dir[tname][i]
                    sti = row_zscore(sim_tr_seeds[tname][i]) if best_mode == "zscore" else sim_tr_seeds[tname][i]
                    s_dual_res.append(score_sim((1.0 - lam_i) * sdi + lam_i * sti, qf, gf, gt)[0])

            iso_vals = [r["same_formula"]["top1"] for r in s_dir_res if r["same_formula"]["top1"] is not None]
            out[src]["tasks"][tname] = {
                "single_direct_top1_mean": float(np.mean([r["all"]["top1"] for r in s_dir_res])),
                "single_direct_top1_sd": float(np.std([r["all"]["top1"] for r in s_dir_res], ddof=1)) if len(s_dir_res) > 1 else 0.0,
                "single_direct_mrr_mean": float(np.mean([r["all"]["mrr"] for r in s_dir_res])),
                "single_direct_mrr_sd": float(np.std([r["all"]["mrr"] for r in s_dir_res], ddof=1)) if len(s_dir_res) > 1 else 0.0,
                "single_direct_iso_mean": float(np.mean(iso_vals)) if iso_vals else None,
                "single_direct_iso_sd": float(np.std(iso_vals, ddof=1)) if len(iso_vals) > 1 else 0.0,
                "single_dual_gated_top1_mean": float(np.mean([r["all"]["top1"] for r in s_dual_res])) if s_dual_res else None,
                "single_dual_gated_mrr_mean": float(np.mean([r["all"]["mrr"] for r in s_dual_res])) if s_dual_res else None,
                "single_dual_gated_iso_mean": float(np.mean([r["same_formula"]["top1"] for r in s_dual_res if r["same_formula"]["top1"] is not None])) if (s_dual_res and iso_vals) else None,
                "ens_direct": r_ed,
                "ens_translated_only": r_tr_only,
                "ens_dual_ungated": r_ungated,
                "ens_dual_conf_gated": r_gated,
                "bootstrap_gated_vs_direct": boot_g,
                "mean_gate_weight": float(np.mean(gate)) if has_dual else 0.0,
            }
            if tname in ("vibench_test_8085", "sdbs_54_dom1", "nist_481_dom1", "nist_in_8195_dom1"):
                g_str = f" -> GatedDual T1={r_gated['all']['top1']:.4f} MRR={r_gated['all']['mrr']:.4f} (gate={out[src]['tasks'][tname]['mean_gate_weight']:.2f})" if r_gated else ""
                print(f"  [RET-VT3 {src:5s} {tname:17s}] 4s-Single T1={out[src]['tasks'][tname]['single_direct_top1_mean']:.4f} MRR={out[src]['tasks'][tname]['single_direct_mrr_mean']:.4f} | EnsDirect T1={r_ed['all']['top1']:.4f} MRR={r_ed['all']['mrr']:.4f}{g_str}", flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--skip-retrieval", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    t0 = time.time()

    master = {
        "computed": eval_computed_datasets(),
        "nist_exp_ir": eval_nist_and_ttpc(args.device),
    }
    sdbs_out, sel_out, sdbs_probes, poly_out, oof_ens = eval_sdbs_and_polymers(args.device)
    master["sdbs_strict"] = sdbs_out
    master["sdbs_selection_rules"] = sel_out
    master["sdbs_probes_10desc"] = sdbs_probes
    master["openspecy_polymers"] = poly_out
    master["conformal_9bench"] = eval_conformal_v3(args.device, oof_ens)
    master["qm9s_chemistry"] = eval_qm9s_chemistry_v3(args.device)

    rruff_p = V3_CAMP / "analysis/PROBE_A1_RRUFF_V3_4SEED.json"
    if rruff_p.exists():
        master["rruff_v3_4seed"] = json.loads(rruff_p.read_text())

    for fname, key in [
        ("ABLATION_V3_IR.json", "ablation_ir"),
        ("ABLATION_V3_RAMAN.json", "ablation_raman"),
        ("SCALING_AND_FEWSHOT_V3.json", "scaling_and_fewshot"),
        ("MECHANISM_AND_EFFICIENCY_V3.json", "mechanism_and_efficiency"),
        ("PUBLIC_FNO_UNET_IR.json", "pub_fno_unet_ir"),
        ("PUBLIC_FNO_UNET_RA.json", "pub_fno_unet_ra"),
        ("PUBLIC_PATCH_CONV_IR.json", "pub_patch_conv_ir"),
        ("PUBLIC_PATCH_CONV_RA.json", "pub_patch_conv_ra"),
        ("PUBLIC_GAN_CVAE_RRUFF.json", "pub_gan_cvae_rruff"),
        ("PUBLIC_VIBRACLIP_IR.json", "pub_vibraclip_ir"),
        ("PUBLIC_VIBRACLIP_RA.json", "pub_vibraclip_ra"),
    ]:
        fp = V3_CAMP / "analysis" / fname
        if fp.exists() and fp.stat().st_size > 2:
            master[key] = json.loads(fp.read_text())

    bidir_runs = []
    for s in range(4):
        bp = V3_CAMP / f"runs/vt3_vb_bidir_s{s}/summary.json"
        if bp.exists():
            bidir_runs.append({"seed": s, **json.loads(bp.read_text())})
    if bidir_runs:
        master["bidir_sfdit_s0"] = bidir_runs[0]
        def _bstat(vals):
            return {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
        master["bidir_sfdit_4seed"] = {
            "n_seeds": len(bidir_runs),
            "params": bidir_runs[0].get("params"),
            "ir2ra_r2": _bstat([r["test_ir2ra"]["r2"] for r in bidir_runs]),
            "ir2ra_mae": _bstat([r["test_ir2ra"]["mae"] for r in bidir_runs]),
            "ir2ra_peak_r2": _bstat([r["test_ir2ra"]["peak_region_r2"] for r in bidir_runs]),
            "ra2ir_r2": _bstat([r["test_ra2ir"]["r2"] for r in bidir_runs]),
            "ra2ir_mae": _bstat([r["test_ra2ir"]["mae"] for r in bidir_runs]),
            "ra2ir_peak_r2": _bstat([r["test_ra2ir"]["peak_region_r2"] for r in bidir_runs]),
            "fp_ir2ra_rho": _bstat([r["single_model_unc"]["ir2ra"]["fixed_point_y_rho"] for r in bidir_runs]),
            "fp_ra2ir_rho": _bstat([r["single_model_unc"]["ra2ir"]["fixed_point_y_rho"] for r in bidir_runs]),
            "cyc_ir2ra_rho": _bstat([r["single_model_unc"]["ir2ra"]["cycle_x_rho"] for r in bidir_runs]),
            "cyc_ra2ir_rho": _bstat([r["single_model_unc"]["ra2ir"]["cycle_x_rho"] for r in bidir_runs]),
            "nist_r2": _bstat([r["nist_481_dom1"]["r2"] for r in bidir_runs]),
            "nist_fp_rho": _bstat([r["nist_481_dom1"]["fixed_point_y_rho"] for r in bidir_runs]),
            "openspecy_ftir_f1": _bstat([r["openspecy"]["ftir"]["macro_f1"] for r in bidir_runs]),
            "openspecy_raman_f1": _bstat([r["openspecy"]["raman"]["macro_f1"] for r in bidir_runs]),
            "seeds": bidir_runs,
        }

    if not args.skip_retrieval:
        master["retrieval_v3"] = eval_confidence_gated_dualview_retrieval_v3(args.device)

    master["seconds"] = time.time() - t0
    out_p = V3_CAMP / "analysis/MASTER_RESULTS_V3.json"
    out_p.write_text(json.dumps(master, indent=2))
    print(f"\n[DONE] Saved {out_p} in {master['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
