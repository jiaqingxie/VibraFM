"""Exact spectral evaluation metrics matching VibraTrans paper definitions + peak matching."""
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks


def norm01_np(x: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if mask is None:
        mn = x.min(axis=-1, keepdims=True)
        mx = x.max(axis=-1, keepdims=True)
        return ((x - mn) / (mx - mn + 1e-8)).astype(np.float32)
    out = np.zeros_like(x, dtype=np.float32)
    for i in range(len(x)):
        m = mask[i] > 0.5
        if not np.any(m):
            continue
        v = x[i, m]
        mn, mx = float(v.min()), float(v.max())
        out[i, m] = ((v - mn) / (mx - mn + 1e-8)).astype(np.float32)
    return out


def per_sample_spectral_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Compute per-spectrum MAE, RMSE, R^2, Pearson r, and Cosine similarity."""
    P = np.asarray(pred, dtype=np.float64)
    Y = np.asarray(target, dtype=np.float64)
    n = len(Y)
    mae = np.full(n, np.nan, dtype=np.float64)
    rmse = np.full(n, np.nan, dtype=np.float64)
    r2 = np.full(n, np.nan, dtype=np.float64)
    pearson = np.full(n, np.nan, dtype=np.float64)
    cosine = np.full(n, np.nan, dtype=np.float64)

    for i in range(n):
        if mask is not None:
            m = mask[i] > 0.5
            p, y = P[i, m], Y[i, m]
        else:
            p, y = P[i], Y[i]
        if len(y) < 2:
            continue
        err = p - y
        mae[i] = float(np.mean(np.abs(err)))
        rmse[i] = float(np.sqrt(np.mean(err ** 2)))
        yc = y - y.mean()
        sst = float(np.sum(yc ** 2))
        if sst > 1e-12:
            r2[i] = float(1.0 - np.sum(err ** 2) / sst)
            pc = p - p.mean()
            den = float(np.sqrt(sst * np.sum(pc ** 2)))
            pearson[i] = float(np.dot(yc, pc) / den) if den > 1e-12 else 0.0
        den_c = float(np.linalg.norm(y) * np.linalg.norm(p))
        cosine[i] = float(np.dot(y, p) / den_c) if den_c > 1e-12 else 0.0

    return {"mae": mae, "rmse": rmse, "r2": r2, "pearson": pearson, "cosine": cosine}


def peak_region_r2(pred: np.ndarray, target: np.ndarray, threshold: float = 0.05) -> float:
    """Variance-weighted peak-region R^2 exactly matching Eq. (14) in paper Methods."""
    P = np.asarray(pred, dtype=np.float64)
    Y = np.asarray(target, dtype=np.float64)
    num = 0.0
    den = 0.0
    for p, y in zip(P, Y):
        m = y >= threshold
        if m.sum() < 2:
            continue
        ym = y[m]
        pm = p[m]
        ybar = ym.mean()
        v = float(np.sum((ym - ybar) ** 2))
        if v <= 1e-12:
            continue
        num += float(np.sum((pm - ym) ** 2))
        den += v
    return float(1.0 - num / den) if den > 0 else float("nan")


def optimal_peak_matching_f1(
    pred: np.ndarray,
    target: np.ndarray,
    wavenumbers: np.ndarray,
    tol_cm1: float = 20.0,
    prominence: float = 0.05,
    min_sep_cm1: float = 10.0,
    mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact max-cardinality min-distance 1-to-1 peak matching per spectrum."""
    step = float(np.median(np.abs(np.diff(wavenumbers))))
    dist_bins = max(1, int(round(min_sep_cm1 / max(step, 1e-6))))
    n = len(target)
    prec = np.full(n, np.nan)
    rec = np.full(n, np.nan)
    f1 = np.full(n, np.nan)

    for i in range(n):
        if mask is not None:
            m = mask[i] > 0.5
            p = pred[i, m]
            y = target[i, m]
            wn = wavenumbers[m]
        else:
            p, y, wn = pred[i], target[i], wavenumbers
        if len(y) < 5:
            continue
        pn = (p - p.min()) / (p.max() - p.min() + 1e-8)
        yn = (y - y.min()) / (y.max() - y.min() + 1e-8)
        pp, _ = find_peaks(pn, prominence=prominence, distance=dist_bins)
        yp, _ = find_peaks(yn, prominence=prominence, distance=dist_bins)
        if len(pp) == 0 and len(yp) == 0:
            continue
        if len(pp) == 0 or len(yp) == 0:
            f1[i] = 0.0
            if len(pp) > 0:
                prec[i] = 0.0
            if len(yp) > 0:
                rec[i] = 0.0
            continue
        wp, wy = wn[pp], wn[yp]
        # Maximize matches, then minimize sum of distances
        D = np.abs(wp[:, None] - wy[None, :])
        BIG = 1e6
        cost = np.where(D <= tol_cm1, -1e4 + D, BIG)
        # Pad with dummy columns so unmatched predicted peaks have cost 0
        dummy = np.zeros((len(wp), len(wp)))
        full = np.concatenate([cost, dummy], axis=1)
        ri, ci = linear_sum_assignment(full)
        matched = int(np.sum((ci < len(yp)) & (D[ri, np.minimum(ci, len(yp) - 1)] <= tol_cm1)))
        prec[i] = matched / len(pp)
        rec[i] = matched / len(yp)
        f1[i] = 2.0 * matched / (len(pp) + len(yp))
    return prec, rec, f1


def summarize_metrics(m: Dict[str, np.ndarray], pred=None, target=None) -> Dict[str, float]:
    out = {}
    for k, v in m.items():
        fin = v[np.isfinite(v)]
        out[k] = float(np.mean(fin)) if len(fin) else float("nan")
        out[f"{k}_median"] = float(np.median(fin)) if len(fin) else float("nan")
    if pred is not None and target is not None:
        out["peak_region_r2"] = peak_region_r2(pred, target)
    return out
