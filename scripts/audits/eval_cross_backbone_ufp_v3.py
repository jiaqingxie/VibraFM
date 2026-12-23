"""Zero-retraining FP32 Cross-Backbone Universality Audit of Target-Manifold Fixed-Point
Idempotence (u_FP) vs Input-Space Cycle Consistency (u_cyc) and Mean Predicted Intensity (y_hat_bar).

Evaluates existing independently trained forward + backward checkpoints (ZERO retraining, exact FP32,
100% FULL test sets with zero subsampling) across FIVE architectural configurations:
  1. 1D U-Net (pure convolutional encoder-decoder + bottleneck attention, 21.3M/dir)
  2. Spectral FNO-1D (pure 1D Fourier neural operator, 22.8M/dir)
  3. RoPE-only Transformer (VibraTrans-v2 +PhysAug, pure index-RoPE attention, 22.6M/dir)
  4. VibraFM Directional Pair (+PhysAug, parallel nu-RoPE + 1D rFFT, 22.4M/dir)
  5. Bidir-VibraFM Unified (+PhysAug, single 22.4M checkpoint for both directions)

Across three benchmarks:
  - NIST-481 (real experimental FT-IR -> DFT Raman, n=481, all 4 seeds of +PhysAug backbones)
  - RRUFF-Processed (real paired experimental minerals, asymmetric 226<->600 bins, specimen n=73 &
    unseen-species n=69, all 4 seeds of VibraFM Cross-Grid pairs, both directions)
  - ViBench-Full (n=13,846 FULL test set, both IR->Ra & Ra->IR, all 5 architectures, 5 parallel workers)

Outputs: campaigns/vibratrans_v3_nmi_20261213/analysis/CROSS_BACKBONE_UFP_AUDIT_V3.json
"""
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

V3_CODE = Path(__file__).resolve().parent
V3_CAMP = V3_CODE.parent
ROOT = V3_CAMP.parent.parent
V2_CAMP = ROOT / "campaigns/vibratrans_v2_experimental_20261210"
sys.path.insert(0, str(V3_CODE))
sys.path.insert(0, str(V2_CAMP / "code"))

from baselines_extra import SpectralFNO1D, SpectralUNet1D
from metrics_v2 import norm01_np, optimal_peak_matching_f1, per_sample_spectral_metrics, summarize_metrics
from model_v2 import VibraTransV2
from model_v3 import VibraTransV3, default_wavenumbers
from train_v2 import load_dataset_spec


def fast_spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx = rankdata(x, method="average")
    ry = rankdata(y, method="average")
    rx -= rx.mean()
    ry -= ry.mean()
    denom = math.sqrt(float(np.dot(rx, rx) * np.dot(ry, ry)))
    return float(np.dot(rx, ry) / denom) if denom > 0.0 else 0.0


def q95_conformal(scores: np.ndarray) -> float:
    k = math.ceil(0.95 * (len(scores) + 1))
    if k > len(scores):
        return float("inf")
    return float(np.partition(scores, k - 1)[k - 1])


def mondrian_20_50_30(err: np.ndarray, score: np.ndarray, n_rep: int = 200, seed: int = 20261223) -> dict:
    """Strictly disjoint 20% threshold / 50% calibration / 30% evaluation Mondrian check."""
    e = np.asarray(err, dtype=np.float64)
    u = np.asarray(score, dtype=np.float64) + 1e-8
    n = len(e)
    rng = np.random.default_rng(seed)
    cov_glob, cov_grp, b_const, b_grp = [], [], [], []
    for _ in range(n_rep):
        g, c, t = np.split(rng.permutation(n), [n // 5, n // 5 + n // 2])
        cut = np.quantile(u[g], 0.25)
        C = c[u[c] <= cut]
        T = t[u[t] <= cut]
        if len(C) < 5 or len(T) == 0:
            continue
        ub0 = u[T] * q95_conformal(e[c] / u[c])
        ub1 = u[T] * q95_conformal(e[C] / u[C])
        cov_glob.append(float((e[T] <= ub0).mean()))
        cov_grp.append(float((e[T] <= ub1).mean()))
        b_const.append(q95_conformal(e[c]))
        b_grp.append(float(ub1.mean()))
    if not cov_grp:
        return {"n_valid_reps": 0}
    bc = float(np.mean(b_const))
    bg = float(np.mean(b_grp))
    return {
        "n_valid_reps": len(cov_grp),
        "cov_global_scaled_q25": float(np.mean(cov_glob)),
        "cov_group_scaled_q25": float(np.mean(cov_grp)),
        "bound_const_q95": bc,
        "bound_group_q25": bg,
        "narrower_pct_vs_const": float(100.0 * (1.0 - bg / (bc + 1e-12))),
    }


def paired_bootstrap_compare(err: np.ndarray, u_fp: np.ndarray, u_ref: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict:
    n = len(err)
    k25 = max(1, int(round(0.25 * n)))
    k50 = max(1, int(round(0.50 * n)))
    rng = np.random.default_rng(seed)
    drhos = np.empty(n_boot, dtype=np.float64)
    dm25 = np.empty(n_boot, dtype=np.float64)
    dm50 = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        ei = err[idx]
        fi = u_fp[idx]
        ri = u_ref[idx]
        drhos[b] = fast_spearman(fi, ei) - fast_spearman(ri, ei)
        dm25[b] = ei[np.argpartition(fi, k25 - 1)[:k25]].mean() - ei[np.argpartition(ri, k25 - 1)[:k25]].mean()
        dm50[b] = ei[np.argpartition(fi, k50 - 1)[:k50]].mean() - ei[np.argpartition(ri, k50 - 1)[:k50]].mean()
    return {
        "delta_rho_ci95": [float(np.percentile(drhos, 2.5)), float(np.percentile(drhos, 97.5))],
        "delta_ret25_mae_ci95": [float(np.percentile(dm25, 2.5)), float(np.percentile(dm25, 97.5))],
        "delta_ret50_mae_ci95": [float(np.percentile(dm50, 2.5)), float(np.percentile(dm50, 97.5))],
    }


def evaluate_scores(
    x_src: np.ndarray, y_true: np.ndarray, y_hat: np.ndarray, x_cyc: np.ndarray, y_fp: np.ndarray,
    wn_tgt: np.ndarray = None, compute_peak_f1: bool = False, n_boot: int = 2000,
) -> dict:
    m_fwd = summarize_metrics(per_sample_spectral_metrics(y_hat, y_true), y_hat, y_true)
    true_mae = np.mean(np.abs(y_hat - y_true), axis=1).astype(np.float64)
    u_cyc = np.mean(np.abs(x_cyc - x_src), axis=1).astype(np.float64)
    u_fp = np.mean(np.abs(y_fp - y_hat), axis=1).astype(np.float64)
    y_bar = np.mean(y_hat, axis=1).astype(np.float64)

    peak_err = None
    peak_f1_mean = None
    if compute_peak_f1 and wn_tgt is not None:
        _, _, f1 = optimal_peak_matching_f1(y_hat, y_true, wn_tgt, tol_cm1=20.0)
        peak_f1_mean = float(np.nanmean(f1))
        peak_err = 1.0 - np.asarray(f1, dtype=np.float64)

    n = len(true_mae)
    k25 = max(1, int(round(0.25 * n)))
    k50 = max(1, int(round(0.50 * n)))
    k75 = max(1, int(round(0.75 * n)))
    worst25 = (true_mae >= np.quantile(true_mae, 0.75)).astype(int)
    mae_all = float(true_mae.mean())

    def summarize_one(score: np.ndarray, do_mondrian: bool = False) -> dict:
        rho = float(spearmanr(score, true_mae).statistic)
        auroc = float(roc_auc_score(worst25, score))
        ord_s = np.argsort(score)
        m25 = float(true_mae[ord_s[:k25]].mean())
        m50 = float(true_mae[ord_s[:k50]].mean())
        m75 = float(true_mae[ord_s[:k75]].mean())
        out = {
            "spearman_rho": rho,
            "auroc_worst25": auroc,
            "ret25_mae": m25,
            "ret25_drop_pct": float(100.0 * (m25 - mae_all) / (mae_all + 1e-12)),
            "ret50_mae": m50,
            "ret50_drop_pct": float(100.0 * (m50 - mae_all) / (mae_all + 1e-12)),
            "ret75_mae": m75,
            "ret75_drop_pct": float(100.0 * (m75 - mae_all) / (mae_all + 1e-12)),
        }
        if peak_err is not None:
            valid = np.isfinite(peak_err)
            out["spearman_rho_vs_1_minus_peak_f1"] = float(spearmanr(score[valid], peak_err[valid]).statistic)
        if do_mondrian and n >= 150:
            out["mondrian_20_50_30"] = mondrian_20_50_30(true_mae, score)
        return out

    s_cyc = summarize_one(u_cyc, do_mondrian=False)
    s_bar = summarize_one(y_bar, do_mondrian=False)
    s_fp = summarize_one(u_fp, do_mondrian=True)

    ci_vs_cyc = paired_bootstrap_compare(true_mae, u_fp, u_cyc, n_boot=n_boot, seed=42)
    ci_vs_bar = paired_bootstrap_compare(true_mae, u_fp, y_bar, n_boot=n_boot, seed=43)

    res = {
        "n": int(n),
        "fwd_r2": float(m_fwd["r2"]),
        "fwd_mae": mae_all,
        "u_cyc": s_cyc,
        "mean_pred": s_bar,
        "u_fp": s_fp,
        "ratio_rho_ufp_over_ucyc": float(s_fp["spearman_rho"] / (s_cyc["spearman_rho"] + 1e-12)),
        "delta_rho_vs_ucyc": float(s_fp["spearman_rho"] - s_cyc["spearman_rho"]),
        "delta_rho_vs_mean_pred": float(s_fp["spearman_rho"] - s_bar["spearman_rho"]),
        "delta_ret25_mae_vs_ucyc": float(s_fp["ret25_mae"] - s_cyc["ret25_mae"]),
        "delta_ret25_mae_vs_mean_pred": float(s_fp["ret25_mae"] - s_bar["ret25_mae"]),
        "delta_ret50_mae_vs_ucyc": float(s_fp["ret50_mae"] - s_cyc["ret50_mae"]),
        "delta_ret50_mae_vs_mean_pred": float(s_fp["ret50_mae"] - s_bar["ret50_mae"]),
        "ci_vs_ucyc": ci_vs_cyc,
        "ci_vs_mean_pred": ci_vs_bar,
    }
    if peak_f1_mean is not None:
        res["fwd_peak_f1_20"] = peak_f1_mean
    return res


def load_sd(path: Path) -> dict:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return ck["model_state_dict"] if (isinstance(ck, dict) and "model_state_dict" in ck) else ck


@torch.no_grad()
def predict_plain_cpu(model: torch.nn.Module, arr: np.ndarray, batch_size: int = 256) -> np.ndarray:
    model.eval()
    out = []
    for st in range(0, len(arr), batch_size):
        xb = torch.from_numpy(arr[st:st + batch_size].astype(np.float32))
        out.append(model(xb).float().clamp(0.0, 1.0).numpy())
    return np.concatenate(out, axis=0)


@torch.no_grad()
def predict_vt_cpu(model: torch.nn.Module, arr: np.ndarray, target_mode: int, domain_id: int, batch_size: int = 256) -> np.ndarray:
    model.eval()
    out = []
    for st in range(0, len(arr), batch_size):
        xb = torch.from_numpy(arr[st:st + batch_size].astype(np.float32))
        dom = torch.full((len(xb),), domain_id, dtype=torch.long)
        out.append(model.predict(xb, target_mode=target_mode, domain_id=dom, clamp_output=True).float().numpy())
    return np.concatenate(out, axis=0)


def build_vt3(length: int = 1024, patch_size: int = 8) -> VibraTransV3:
    wn = default_wavenumbers(length)
    return VibraTransV3(
        source_length=length, target_length=length, src_wavenumbers=wn, tgt_wavenumbers=wn,
        width=384, depth=8, heads=6, patch_size=patch_size, stem_dim=64,
        ffn_hidden=800, spec_dim=192, spec_groups=6, spec_modes=32, adaln_rank=64,
        dropout=0.0,
    )


def build_vt2(length: int = 1024, patch_size: int = 8) -> VibraTransV2:
    return VibraTransV2(
        source_length=length, target_length=length, width=384, depth=8, heads=6,
        patch_size=patch_size, stem_dim=64, ffn_hidden=832, dropout=0.0,
    )


def build_rruff_vt3(wn_src: np.ndarray, wn_tgt: np.ndarray) -> VibraTransV3:
    return VibraTransV3(
        source_length=len(wn_src), target_length=len(wn_tgt),
        src_wavenumbers=wn_src, tgt_wavenumbers=wn_tgt,
        width=256, depth=6, heads=4, patch_size=4, stem_dim=64,
        ffn_hidden=448, spec_dim=96, spec_groups=4, spec_modes=24,
        adaln_rank=32, dropout=0.0, use_mask_channel=False,
    )


def fmt_line(tag: str, r: dict, dt: float) -> str:
    m = r["u_fp"].get("mondrian_20_50_30", {})
    m_str = f" | Mond={m['cov_group_scaled_q25']*100:.1f}%(-{m['narrower_pct_vs_const']:.1f}%)" if "cov_group_scaled_q25" in m else ""
    p_str = f" | rho_pkF1={r['u_fp']['spearman_rho_vs_1_minus_peak_f1']:+.3f}" if "spearman_rho_vs_1_minus_peak_f1" in r["u_fp"] else ""
    return (
        f"  [{tag:32s} n={r['n']:5d}] R2={r['fwd_r2']:+.4f} | "
        f"rho: cyc={r['u_cyc']['spearman_rho']:.3f}, ybar={r['mean_pred']['spearman_rho']:.3f}, "
        f"uFP={r['u_fp']['spearman_rho']:.3f} ({r['ratio_rho_ufp_over_ucyc']:.2f}x) | "
        f"AUROC={r['u_fp']['auroc_worst25']:.3f} | "
        f"r25_MAE={r['u_fp']['ret25_mae']:.5f} (vs cyc {r['delta_ret25_mae_vs_ucyc']:+.5f}, vs ybar {r['delta_ret25_mae_vs_mean_pred']:+.5f})"
        f"{m_str}{p_str} [{dt:.1f}s]"
    )


def vibench_worker(task: dict) -> tuple:
    """Run one ViBench-Full FP32 cross-backbone job on 4 CPU threads."""
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["MKL_NUM_THREADS"] = "4"
    torch.set_num_threads(4)

    arch_key = task["arch_key"]
    direction = task["direction"]  # "ir_to_ra" or "ra_to_ir"
    t0 = time.time()

    spec = load_dataset_spec("vibench_full")
    te_idx = np.load(spec["split_file"])["test"]
    x_ir = norm01_np(np.load(spec["data_dir"] / "ir.npy", mmap_mode="r")[te_idx])
    x_ra = norm01_np(np.load(spec["data_dir"] / "raman.npy", mmap_mode="r")[te_idx])

    if arch_key == "unet1d_clean":
        m_i2r = SpectralUNet1D(1024, 1024, base_c=128, dropout=0.0)
        m_r2i = SpectralUNet1D(1024, 1024, base_c=128, dropout=0.0)
        m_i2r.load_state_dict(load_sd(V2_CAMP / "runs/extra_baselines/unet1d_ir_s0/best.pt"))
        m_r2i.load_state_dict(load_sd(V2_CAMP / "runs/extra_baselines/unet1d_raman_s0/best.pt"))
        f_i2r = lambda a: predict_plain_cpu(m_i2r, a, batch_size=256)
        f_r2i = lambda a: predict_plain_cpu(m_r2i, a, batch_size=256)
    elif arch_key == "fno1d_clean":
        m_i2r = SpectralFNO1D(1024, 1024, width=192, modes=36, depth=8, dropout=0.0)
        m_r2i = SpectralFNO1D(1024, 1024, width=192, modes=36, depth=8, dropout=0.0)
        m_i2r.load_state_dict(load_sd(V2_CAMP / "runs/extra_baselines/fno1d_ir_s0/best.pt"))
        m_r2i.load_state_dict(load_sd(V2_CAMP / "runs/extra_baselines/fno1d_raman_s0/best.pt"))
        f_i2r = lambda a: predict_plain_cpu(m_i2r, a, batch_size=256)
        f_r2i = lambda a: predict_plain_cpu(m_r2i, a, batch_size=256)
    elif arch_key == "rope_v2_phys":
        m_i2r = build_vt2(1024, 8)
        m_r2i = build_vt2(1024, 8)
        m_i2r.load_state_dict(load_sd(V2_CAMP / "runs/vibench_prod/vb_phys_ir_s0/best.pt"))
        m_r2i.load_state_dict(load_sd(V2_CAMP / "runs/vibench_prod/vb_phys_raman_s0/best.pt"))
        f_i2r = lambda a: predict_vt_cpu(m_i2r, a, target_mode=2, domain_id=0, batch_size=256)
        f_r2i = lambda a: predict_vt_cpu(m_r2i, a, target_mode=0, domain_id=0, batch_size=256)
    elif arch_key == "vibrafm_dir_phys":
        m_i2r = build_vt3(1024, 8)
        m_r2i = build_vt3(1024, 8)
        m_i2r.load_state_dict(load_sd(V3_CAMP / "runs/vt3_vb_phys_ir_s0/best.pt"))
        m_r2i.load_state_dict(load_sd(V3_CAMP / "runs/vt3_vb_phys_ra_s0/best.pt"))
        f_i2r = lambda a: predict_vt_cpu(m_i2r, a, target_mode=2, domain_id=0, batch_size=256)
        f_r2i = lambda a: predict_vt_cpu(m_r2i, a, target_mode=0, domain_id=0, batch_size=256)
    elif arch_key == "vibrafm_bidir_phys":
        mb = build_vt3(1024, 8)
        mb.load_state_dict(load_sd(V3_CAMP / "runs/vt3_vb_bidir_s0/best.pt"))
        f_i2r = lambda a: predict_vt_cpu(mb, a, target_mode=2, domain_id=0, batch_size=256)
        f_r2i = lambda a: predict_vt_cpu(mb, a, target_mode=0, domain_id=0, batch_size=256)
    else:
        raise ValueError(arch_key)

    if direction == "ir_to_ra":
        y_hat = f_i2r(x_ir)
        x_cyc = f_r2i(y_hat)
        y_fp = f_i2r(x_cyc)
        res = evaluate_scores(x_ir, x_ra, y_hat, x_cyc, y_fp, compute_peak_f1=False, n_boot=2000)
    else:
        y_hat = f_r2i(x_ra)
        x_cyc = f_i2r(y_hat)
        y_fp = f_r2i(x_cyc)
        res = evaluate_scores(x_ra, x_ir, y_hat, x_cyc, y_fp, compute_peak_f1=False, n_boot=2000)

    print(fmt_line(f"ViBench:{arch_key}:{direction}", res, time.time() - t0), flush=True)
    return arch_key, direction, res


def aggregate_seeds(seed_dict: dict) -> dict:
    vals = list(seed_dict.values())
    if not vals:
        return {}
    def ms(arr):
        return {"mean": float(np.mean(arr)), "sd": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0}
    return {
        "n_seeds": len(vals),
        "fwd_r2": ms([v["fwd_r2"] for v in vals]),
        "fwd_mae": ms([v["fwd_mae"] for v in vals]),
        "u_cyc_rho": ms([v["u_cyc"]["spearman_rho"] for v in vals]),
        "mean_pred_rho": ms([v["mean_pred"]["spearman_rho"] for v in vals]),
        "u_fp_rho": ms([v["u_fp"]["spearman_rho"] for v in vals]),
        "u_fp_auroc": ms([v["u_fp"]["auroc_worst25"] for v in vals]),
        "mean_pred_auroc": ms([v["mean_pred"]["auroc_worst25"] for v in vals]),
        "u_fp_ret25_mae": ms([v["u_fp"]["ret25_mae"] for v in vals]),
        "u_cyc_ret25_mae": ms([v["u_cyc"]["ret25_mae"] for v in vals]),
        "mean_pred_ret25_mae": ms([v["mean_pred"]["ret25_mae"] for v in vals]),
        "delta_ret25_vs_ucyc": ms([v["delta_ret25_mae_vs_ucyc"] for v in vals]),
        "delta_ret25_vs_mean_pred": ms([v["delta_ret25_mae_vs_mean_pred"] for v in vals]),
    }


def main():
    t_all = time.time()
    torch.set_num_threads(16)
    out_path = V3_CAMP / "analysis/CROSS_BACKBONE_UFP_AUDIT_V3.json"
    results = {
        "meta": {
            "precision": "fp32",
            "device": "cpu",
            "n_boot": 2000,
            "mondrian_protocol": "disjoint_20_50_30_200rep_seed20261223",
            "note": "Zero retraining; all models evaluated on 100% full held-out test sets.",
        }
    }

    # =========================================================================
    # PHASE 1: Real Experimental NIST-481 (All 4 seeds x 3 +PhysAug backbones)
    #          Canonical domain_id protocol: Pass 1 dom=1, Pass 2 dom=0, Pass 3 dom=0
    # =========================================================================
    print("=== PHASE 1A: REAL NIST-481 (n=481, Zero-Shot dom=1->0->0, FP32, 4 Seeds) ===", flush=True)
    dn = V2_CAMP / "data/nist_exp_ir"
    u_idx = np.load(dn / "splits.npz")["unseen_test"]
    nist_ir = norm01_np(np.load(dn / "exp_ir.npy")[u_idx])
    nist_ra = norm01_np(np.load(dn / "dft_raman.npy")[u_idx])
    nist_wn = np.load(dn / "wavenumbers_nominal.npy")

    results["nist_481"] = {}
    for arch_key, builder, fwd_tpl, bwd_tpl in [
        ("rope_v2_phys", lambda: build_vt2(1024, 8),
         str(V2_CAMP / "runs/vibench_prod/vb_phys_ir_s{s}/best.pt"),
         str(V2_CAMP / "runs/vibench_prod/vb_phys_raman_s{s}/best.pt")),
        ("vibrafm_dir_phys", lambda: build_vt3(1024, 8),
         str(V3_CAMP / "runs/vt3_vb_phys_ir_s{s}/best.pt"),
         str(V3_CAMP / "runs/vt3_vb_phys_ra_s{s}/best.pt")),
        ("vibrafm_bidir_phys", lambda: build_vt3(1024, 8),
         str(V3_CAMP / "runs/vt3_vb_bidir_s{s}/best.pt"),
         str(V3_CAMP / "runs/vt3_vb_bidir_s{s}/best.pt")),
    ]:
        sd_out = {}
        for s in range(4):
            pf, pb = Path(fwd_tpl.format(s=s)), Path(bwd_tpl.format(s=s))
            if not (pf.exists() and pb.exists()):
                continue
            t0 = time.time()
            mf = builder()
            mf.load_state_dict(load_sd(pf))
            if pf == pb:
                mb = mf
            else:
                mb = builder()
                mb.load_state_dict(load_sd(pb))
            y_hat = predict_vt_cpu(mf, nist_ir, target_mode=2, domain_id=1, batch_size=128)
            x_cyc = predict_vt_cpu(mb, y_hat, target_mode=0, domain_id=0, batch_size=128)
            y_fp = predict_vt_cpu(mf, x_cyc, target_mode=2, domain_id=0, batch_size=128)
            res = evaluate_scores(nist_ir, nist_ra, y_hat, x_cyc, y_fp, wn_tgt=nist_wn, compute_peak_f1=True, n_boot=2000)
            sd_out[f"seed{s}"] = res
            print(fmt_line(f"NIST481:{arch_key}:s{s}", res, time.time() - t0), flush=True)
        results["nist_481"][arch_key] = {"seeds": sd_out, "summary": aggregate_seeds(sd_out)}

    # =========================================================================
    # PHASE 1B: Real Paired Experimental Minerals RRUFF-Processed (Asymmetric 226<->600)
    # =========================================================================
    print("\n=== PHASE 1B: REAL PAIRED MINERALS RRUFF-PROCESSED (Asymmetric 226<->600, 4 Seeds, FP32) ===", flush=True)
    d_rp = V2_CAMP / "data/rruff_processed"
    r_ir = np.load(d_rp / "ir_native.npy").astype(np.float32)
    r_ra = np.load(d_rp / "raman_native.npy").astype(np.float32)
    wn_ir = np.load(d_rp / "ir_wavenumbers.npy").astype(np.float32)
    wn_ra = np.load(d_rp / "raman_wavenumbers.npy").astype(np.float32)
    sp_rp = np.load(d_rp / "splits.npz")

    results["rruff_processed"] = {}
    for sk in ["specimen", "species"]:
        te = sp_rp[f"{sk}_test"]
        x_ir_t, x_ra_t = r_ir[te], r_ra[te]
        results["rruff_processed"][sk] = {"ir_to_ra": {"seeds": {}}, "ra_to_ir": {"seeds": {}}}
        for s in range(4):
            t0 = time.time()
            m_i2r = build_rruff_vt3(wn_ir, wn_ra)
            m_r2i = build_rruff_vt3(wn_ra, wn_ir)
            m_i2r.load_state_dict(load_sd(V3_CAMP / f"runs/rruff_v3_4seed/rp_{sk}_ir_vt3_s{s}/best.pt"))
            m_r2i.load_state_dict(load_sd(V3_CAMP / f"runs/rruff_v3_4seed/rp_{sk}_raman_vt3_s{s}/best.pt"))

            # IR -> Ra (600 -> 226 -> 600 -> 226)
            yh1 = predict_vt_cpu(m_i2r, x_ir_t, target_mode=2, domain_id=1, batch_size=64)
            xc1 = predict_vt_cpu(m_r2i, yh1, target_mode=0, domain_id=1, batch_size=64)
            yf1 = predict_vt_cpu(m_i2r, xc1, target_mode=2, domain_id=1, batch_size=64)
            r1 = evaluate_scores(x_ir_t, x_ra_t, yh1, xc1, yf1, wn_tgt=wn_ra, compute_peak_f1=True, n_boot=2000)
            results["rruff_processed"][sk]["ir_to_ra"]["seeds"][f"seed{s}"] = r1

            # Ra -> IR (226 -> 600 -> 226 -> 600)
            yh2 = predict_vt_cpu(m_r2i, x_ra_t, target_mode=0, domain_id=1, batch_size=64)
            xc2 = predict_vt_cpu(m_i2r, yh2, target_mode=2, domain_id=1, batch_size=64)
            yf2 = predict_vt_cpu(m_r2i, xc2, target_mode=0, domain_id=1, batch_size=64)
            r2 = evaluate_scores(x_ra_t, x_ir_t, yh2, xc2, yf2, wn_tgt=wn_ir, compute_peak_f1=True, n_boot=2000)
            results["rruff_processed"][sk]["ra_to_ir"]["seeds"][f"seed{s}"] = r2

            dt = time.time() - t0
            print(fmt_line(f"RRUFF:{sk}:IR->Ra:s{s}", r1, dt), flush=True)
            print(fmt_line(f"RRUFF:{sk}:Ra->IR:s{s}", r2, dt), flush=True)

        results["rruff_processed"][sk]["ir_to_ra"]["summary"] = aggregate_seeds(results["rruff_processed"][sk]["ir_to_ra"]["seeds"])
        results["rruff_processed"][sk]["ra_to_ir"]["summary"] = aggregate_seeds(results["rruff_processed"][sk]["ra_to_ir"]["seeds"])

    # Save partial results before Phase 2!
    out_path.write_text(json.dumps(results, indent=2))

    # =========================================================================
    # PHASE 2: FULL ViBench-Full (n=13,846, FP32, BOTH directions, 5 Architectures)
    #          Parallelized cleanly across 5 spawn workers x 4 threads = 20 cores!
    # =========================================================================
    print("\n=== PHASE 2: FULL ViBench-Full (n=13,846, 5 Architectures x 2 Directions, FP32, 5 Parallel Workers) ===", flush=True)
    jobs = [
        {"arch_key": "fno1d_clean", "direction": "ir_to_ra"},
        {"arch_key": "fno1d_clean", "direction": "ra_to_ir"},
        {"arch_key": "unet1d_clean", "direction": "ir_to_ra"},
        {"arch_key": "unet1d_clean", "direction": "ra_to_ir"},
        {"arch_key": "rope_v2_phys", "direction": "ir_to_ra"},
        {"arch_key": "rope_v2_phys", "direction": "ra_to_ir"},
        {"arch_key": "vibrafm_dir_phys", "direction": "ir_to_ra"},
        {"arch_key": "vibrafm_dir_phys", "direction": "ra_to_ir"},
        {"arch_key": "vibrafm_bidir_phys", "direction": "ir_to_ra"},
        {"arch_key": "vibrafm_bidir_phys", "direction": "ra_to_ir"},
    ]
    results["vibench_full_13846"] = {}
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=5) as pool:
        for arch_key, direction, res in pool.imap_unordered(vibench_worker, jobs):
            results["vibench_full_13846"].setdefault(arch_key, {})[direction] = res
            out_path.write_text(json.dumps(results, indent=2))

    results["meta"]["total_seconds"] = time.time() - t_all
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n[DONE] Saved {out_path} in {results['meta']['total_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
