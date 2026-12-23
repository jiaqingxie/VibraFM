"""SDBS-178 Strict 5-Fold Cross-Validation of Single Bidirectional Model Fixed-Point Residual (u_FP)
on Real Paired Experimental FT-IR <-> Experimental Raman Spectra.

Protocol (zero test leakage, strictly single-model evaluation per seed):
  - Uses exact canonical SDBS-Strict 5-fold split (splits.npz: fold0..fold4_{train,val,test},
    113-114 train / 29 val / 35-36 test, 178 unique molecules, zero overlap with ViBench/QM9S/QMe14S/NIST).
  - For each independent random seed s in {0, 1, 2} and each fold f in {0..4}:
      * Independently initializes from pretrained Bidir-VibraFM checkpoint vt3_vb_bidir_s{s}/best.pt.
      * Freezes all 22.41M pretrained backbone weights and attaches 2.2% Bidirectional SpecAdapt
        (0.50M trainable params: rank-16/8 LoRA across attention/rFFT/adaLN + modality-specific
        66-param input/output Beer-Lambert & spline calibration adapters).
      * Jointly adapts BOTH IR->Raman (target_mode=2, domain_id=1) and Raman->IR (target_mode=0,
        domain_id=1) strictly on fold_train using paired spectral augmentation (0.5*(L_i2r + L_r2i),
        250 epochs, AdamW lr=1e-3, cosine schedule, bfloat16 autocast matching GPU SpecAdapt recipe).
      * Selects a single best checkpoint per fold strictly on fold_val (0.5*(sc_i2r + sc_r2i)),
        never touching fold_test. Saves fold{f}_best.pt to disk.
      * Runs held-out fold_test inference strictly in FP32 (domain_id=1) for BOTH directions,
        saving forward prediction y_hat, input cycle x_cyc, and target fixed-point y_fp.
  - Evaluates each seed INDEPENDENTLY as a single model (never ensembling before single-model claims):
      * Compares u_FP, input cycle u_cyc, and single-pass mean predicted intensity y_hat_bar on
        the IDENTICAL forward prediction y_hat.
      * Primary metric: fold-stratified risk-retention whole-spectrum MAE at 25%, 50%, 75%, 100%
        (and dense curve 10%..100%), weighted across folds by fold retained sample counts, plus
        fold-by-fold win direction (out of 5 folds).
      * Uncertainty intervals: within-fold molecule-level paired bootstrap (B=5,000, re-ranking
        within each fold per replicate) reported separately per seed alongside across-seed mean +/- s.d.
      * Secondary metrics: Spearman rho vs whole-spectrum MAE, Spearman rho vs (1 - Peak F1@20),
        worst-25% AUROC, and forward translation metrics (R2, Pearson r, MAE, Peak F1@20).
  - Ensemble control (reported strictly separately): evaluates existing 4-seed unidirectional
    SpecAdapt ensemble disagreement sigma_ens on the EXACT same 178 held-out molecules & 5 folds.

Outputs:
  - Checkpoints: campaigns/vibratrans_v3_nmi_20261213/runs/sdbs_bidir_cv_s{seed}/fold{f}_best.pt
  - OOF arrays:  campaigns/vibratrans_v3_nmi_20261213/analysis/sdbs_bidir_ufp_oof_v3.npz
  - Audit JSON:  campaigns/vibratrans_v3_nmi_20261213/analysis/SDBS_BIDIR_UFP_CV_AUDIT_V3.json
"""
import argparse
import copy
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

from exp_adapt import spectral_augment_batch
from metrics_v2 import norm01_np, optimal_peak_matching_f1, per_sample_spectral_metrics, summarize_metrics
from model_v3 import (
    SpectralCalibrationAdapter,
    VibraTransV3,
    composite_spectral_loss_v3,
    count_parameters,
    default_wavenumbers,
)


def fast_spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx = rankdata(x, method="average")
    ry = rankdata(y, method="average")
    rx -= rx.mean()
    ry -= ry.mean()
    denom = math.sqrt(float(np.dot(rx, rx) * np.dot(ry, ry)))
    return float(np.dot(rx, ry) / denom) if denom > 0.0 else 0.0


def build_bidir_specadapt_model(ckpt_path: Path, lora_rank: int = 16) -> tuple:
    """Build single 22.41M Bidir-VibraFM with frozen backbone + 2.2% Bidirectional SpecAdapt."""
    wn = default_wavenumbers(1024)
    model = VibraTransV3(
        source_length=1024, target_length=1024, src_wavenumbers=wn, tgt_wavenumbers=wn,
        width=384, depth=8, heads=6, patch_size=8, stem_dim=64,
        ffn_hidden=800, spec_dim=192, spec_groups=6, spec_modes=32, adaln_rank=64,
        dropout=0.02,
    )
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model_state_dict"], strict=True)

    for p in model.parameters():
        p.requires_grad_(False)
    model.attach_spec_adapt(lora_rank=lora_rank, lora_alpha=lora_rank * 2.0, lora_dropout=0.10)

    # Replace single shared 66-param spline adapters with modality-specific IR / Raman adapters
    # (+132 params total on top of ~502k LoRA params; keeps 100% single shared bidirectional backbone)
    model.in_adapter = None
    model.out_adapter = None
    model.ir_in_adapter = SpectralCalibrationAdapter(1024, is_output=False)
    model.ra_in_adapter = SpectralCalibrationAdapter(1024, is_output=False)
    model.ir_out_adapter = SpectralCalibrationAdapter(1024, is_output=True)
    model.ra_out_adapter = SpectralCalibrationAdapter(1024, is_output=True)

    fast_params = []
    allow_keys = [
        "lora_", "ir_in_adapter", "ra_in_adapter", "ir_out_adapter", "ra_out_adapter",
        "skip_gate", "refiner.out_conv", "refiner.film", "domain_embed", "adaLN_table",
    ]
    for n, p in model.named_parameters():
        if any(k in n for k in allow_keys):
            p.requires_grad_(True)
            fast_params.append(p)

    tot_p, trn_p = count_parameters(model)
    return model, fast_params, tot_p, trn_p


def bidir_predict_tensor(model: VibraTransV3, x: torch.Tensor, target_mode: int, domain_id: torch.Tensor, clamp_output: bool = False) -> torch.Tensor:
    if target_mode == 2:  # IR -> Raman
        model.in_adapter = model.ir_in_adapter
        model.out_adapter = model.ra_out_adapter
    else:  # Raman -> IR
        model.in_adapter = model.ra_in_adapter
        model.out_adapter = model.ir_out_adapter
    try:
        return model.predict(x, target_mode=target_mode, domain_id=domain_id, clamp_output=clamp_output)
    finally:
        model.in_adapter = None
        model.out_adapter = None


@torch.no_grad()
def bidir_predict_fp32_np(model: VibraTransV3, arr: np.ndarray, target_mode: int, domain_id: int = 1, batch_size: int = 64) -> np.ndarray:
    model.eval()
    out = []
    for st in range(0, len(arr), batch_size):
        xb = torch.from_numpy(arr[st:st + batch_size].astype(np.float32))
        dom = torch.full((len(xb),), domain_id, dtype=torch.long)
        p = bidir_predict_tensor(model, xb, target_mode=target_mode, domain_id=dom, clamp_output=True)
        out.append(p.float().numpy())
    return np.concatenate(out, axis=0)


def train_and_eval_fold(task: dict) -> dict:
    """Train & evaluate one (seed, fold) independently on 4 CPU threads."""
    threads = int(task["threads"])
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    torch.set_num_threads(threads)

    seed = int(task["seed"])
    fold = int(task["fold"])
    epochs = int(task["epochs"])
    batch_size = int(task["batch_size"])
    lr = float(task["lr"])
    use_bf16_train = bool(task["use_bf16_train"])
    force_retrain = bool(task["force_retrain"])

    t0 = time.time()
    torch.manual_seed(seed * 100 + fold)
    np.random.seed(seed * 100 + fold)

    ds = V2_CAMP / "data/sdbs_strict"
    sir = norm01_np(np.load(ds / "ir_all.npy"))
    sra = norm01_np(np.load(ds / "raman_all.npy"))
    wn = np.load(ds / "wavenumbers_nominal.npy")
    sp = np.load(ds / "splits.npz")
    ftr, fva, fte = sp[f"fold{fold}_train"], sp[f"fold{fold}_val"], sp[f"fold{fold}_test"]

    # Strict leak check
    assert len(set(ftr) & set(fte)) == 0 and len(set(fva) & set(fte)) == 0

    ckpt_init = V3_CAMP / f"runs/vt3_vb_bidir_s{seed}/best.pt"
    out_dir = V3_CAMP / f"runs/sdbs_bidir_cv_s{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    fold_ckpt_path = out_dir / f"fold{fold}_best.pt"

    model, fast_params, tot_p, trn_p = build_bidir_specadapt_model(ckpt_init, lora_rank=16)

    if fold_ckpt_path.exists() and not force_retrain:
        saved = torch.load(fold_ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model_state_dict"], strict=True)
        best_epoch = int(saved.get("best_epoch", -1))
        best_val_sc = float(saved.get("best_val_score", float("nan")))
        train_sec = float(saved.get("train_seconds", 0.0))
        print(f"  [s{seed} f{fold}] Loaded existing {fold_ckpt_path.name} (best_ep={best_epoch}, val_sc={best_val_sc:.4f})", flush=True)
    else:
        opt = torch.optim.AdamW(fast_params, lr=lr, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)

        ir_tr = torch.from_numpy(sir[ftr].astype(np.float32))
        ra_tr = torch.from_numpy(sra[ftr].astype(np.float32))
        rng = np.random.default_rng(seed * 100 + fold + 1337)

        best_sc = -1e9
        best_epoch = 0
        best_st = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})

        for ep in range(epochs):
            model.train()
            order = rng.permutation(len(ftr))
            for st in range(0, len(order), batch_size):
                ids = order[st:st + batch_size]
                ir_b, ra_b = ir_tr[ids], ra_tr[ids]

                # Direction 1: IR -> Raman (source IR augmented with jitter+mixup+noise; target Raman clean jitter+mixup)
                ir_a1, ra_t1, _, _ = spectral_augment_batch(ir_b, ra_b, mixup_prob=0.5, jitter_bins=2, noise_std=0.008)
                # Direction 2: Raman -> IR (source Raman augmented with jitter+mixup+noise; target IR clean jitter+mixup)
                ra_a2, ir_t2, _, _ = spectral_augment_batch(ra_b, ir_b, mixup_prob=0.5, jitter_bins=2, noise_std=0.008)

                dom = torch.ones(len(ids), dtype=torch.long)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=use_bf16_train):
                    p_ra = bidir_predict_tensor(model, ir_a1, target_mode=2, domain_id=dom, clamp_output=False)
                    l_i2r = composite_spectral_loss_v3(
                        p_ra, ra_t1, l1_frac=0.5, r2_weight=0.05, shape_weight=0.02,
                        corr_weight=0.15, ms_weight=0.15, fft_weight=0.03, ms_sigmas=(2.0, 5.0, 10.0),
                    )
                    p_ir = bidir_predict_tensor(model, ra_a2, target_mode=0, domain_id=dom, clamp_output=False)
                    l_r2i = composite_spectral_loss_v3(
                        p_ir, ir_t2, l1_frac=0.5, r2_weight=0.05, shape_weight=0.02,
                        corr_weight=0.15, ms_weight=0.15, fft_weight=0.03, ms_sigmas=(2.0, 5.0, 10.0),
                    )
                    loss = 0.5 * (l_i2r + l_r2i)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(fast_params, 1.0)
                opt.step()
            sched.step()

            if (ep + 1) % 5 == 0 or (ep + 1) == epochs:
                pv_ra = bidir_predict_fp32_np(model, sir[fva], target_mode=2, domain_id=1)
                pv_ir = bidir_predict_fp32_np(model, sra[fva], target_mode=0, domain_id=1)
                mv_i2r = summarize_metrics(per_sample_spectral_metrics(pv_ra, sra[fva]), pv_ra, sra[fva])
                mv_r2i = summarize_metrics(per_sample_spectral_metrics(pv_ir, sir[fva]), pv_ir, sir[fva])
                sc = 0.5 * ((mv_i2r["r2"] + 0.5 * mv_i2r["pearson"]) + (mv_r2i["r2"] + 0.5 * mv_r2i["pearson"]))
                if sc > best_sc:
                    best_sc = sc
                    best_epoch = ep + 1
                    best_st = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
                if (ep + 1) in (10, 50, 100, 150, 200, epochs):
                    print(
                        f"  [s{seed} f{fold} ep={ep+1:3d}/{epochs}] val IR->Ra R2={mv_i2r['r2']:+.4f} "
                        f"Ra->IR R2={mv_r2i['r2']:+.4f} | best={best_sc:+.4f}@{best_epoch} ({time.time()-t0:.1f}s)",
                        flush=True,
                    )

        train_sec = time.time() - t0
        model.load_state_dict(best_st, strict=True)
        best_val_sc = float(best_sc)
        torch.save(
            {
                "model_state_dict": best_st,
                "seed": seed,
                "fold": fold,
                "init_ckpt": str(ckpt_init),
                "total_params": tot_p,
                "trainable_params": trn_p,
                "best_epoch": best_epoch,
                "best_val_score": best_val_sc,
                "train_seconds": train_sec,
            },
            fold_ckpt_path,
        )

    # Strict FP32 held-out test inference for BOTH directions
    model.eval()
    x_ir_te, x_ra_te = sir[fte], sra[fte]

    # Direction 1: IR -> Raman (y_hat = T_i2r(x_ir), x_cyc = T_r2i(y_hat), y_fp = T_i2r(x_cyc))
    i2r_yhat = bidir_predict_fp32_np(model, x_ir_te, target_mode=2, domain_id=1)
    i2r_xcyc = bidir_predict_fp32_np(model, i2r_yhat, target_mode=0, domain_id=1)
    i2r_yfp = bidir_predict_fp32_np(model, i2r_xcyc, target_mode=2, domain_id=1)

    # Direction 2: Raman -> IR (y_hat = T_r2i(x_ra), x_cyc = T_i2r(y_hat), y_fp = T_r2i(x_cyc))
    r2i_yhat = bidir_predict_fp32_np(model, x_ra_te, target_mode=0, domain_id=1)
    r2i_xcyc = bidir_predict_fp32_np(model, r2i_yhat, target_mode=2, domain_id=1)
    r2i_yfp = bidir_predict_fp32_np(model, r2i_xcyc, target_mode=0, domain_id=1)

    m_i2r = summarize_metrics(per_sample_spectral_metrics(i2r_yhat, x_ra_te), i2r_yhat, x_ra_te)
    m_r2i = summarize_metrics(per_sample_spectral_metrics(r2i_yhat, x_ir_te), r2i_yhat, x_ir_te)
    print(
        f"  [DONE s{seed} f{fold}] test n={len(fte)} | IR->Ra R2={m_i2r['r2']:+.4f} MAE={m_i2r['mae']:.5f} | "
        f"Ra->IR R2={m_r2i['r2']:+.4f} MAE={m_r2i['mae']:.5f} (best_ep={best_epoch}, {time.time()-t0:.1f}s)",
        flush=True,
    )

    return {
        "seed": seed,
        "fold": fold,
        "test_rows": fte.astype(np.int64),
        "total_params": tot_p,
        "trainable_params": trn_p,
        "best_epoch": best_epoch,
        "best_val_score": best_val_sc,
        "train_seconds": train_sec,
        "i2r_yhat": i2r_yhat.astype(np.float32),
        "i2r_xcyc": i2r_xcyc.astype(np.float32),
        "i2r_yfp": i2r_yfp.astype(np.float32),
        "r2i_yhat": r2i_yhat.astype(np.float32),
        "r2i_xcyc": r2i_xcyc.astype(np.float32),
        "r2i_yfp": r2i_yfp.astype(np.float32),
    }


def fold_weighted_retention_mae(mae: np.ndarray, score: np.ndarray, fold_ids: np.ndarray, frac: float) -> tuple:
    """Rank within each fold from lowest score to highest, retain round(frac * n_f) per fold,
    and aggregate mean MAE across folds weighted by retained count k_f.
    """
    tot_err = 0.0
    tot_k = 0
    per_fold = []
    for f in range(5):
        mask = (fold_ids == f)
        mf = mae[mask]
        sf = score[mask]
        nf = len(mf)
        kf = nf if frac >= 0.999 else max(1, int(round(frac * nf)))
        ord_f = np.argsort(sf, kind="mergesort")
        kept = mf[ord_f[:kf]]
        tot_err += float(kept.sum())
        tot_k += kf
        per_fold.append(float(kept.mean()))
    return float(tot_err / tot_k), per_fold


def evaluate_oof_direction(
    x_src: np.ndarray, y_true: np.ndarray, y_hat: np.ndarray,
    scores_dict: dict, fold_ids: np.ndarray, wn: np.ndarray,
    primary_score_name: str, compare_against: list, n_boot: int = 5000, boot_seed: int = 20261223,
) -> dict:
    """Comprehensive fold-stratified evaluation + within-fold molecule-level paired bootstrap."""
    m_fwd = summarize_metrics(per_sample_spectral_metrics(y_hat, y_true), y_hat, y_true)
    _, _, f1_arr = optimal_peak_matching_f1(y_hat, y_true, wn, tol_cm1=20.0)
    peak_f1 = np.asarray(f1_arr, dtype=np.float64)
    peak_err = 1.0 - peak_f1
    valid_pk = np.isfinite(peak_err)

    mae = np.mean(np.abs(y_hat - y_true), axis=1).astype(np.float64)
    mae_all = float(mae.mean())
    worst25 = (mae >= np.quantile(mae, 0.75)).astype(int)

    ret_grid = [round(0.10 + 0.05 * i, 2) for i in range(19)]  # 0.10, 0.15, ..., 1.00
    key_fracs = [0.25, 0.50, 0.75, 1.00]

    score_summaries = {}
    for sname, svec in scores_dict.items():
        sv = np.asarray(svec, dtype=np.float64)
        rho_mae_pool = float(spearmanr(sv, mae).statistic)
        rho_mae_folds = [float(spearmanr(sv[fold_ids == f], mae[fold_ids == f]).statistic) for f in range(5)]
        rho_pk_pool = float(spearmanr(sv[valid_pk], peak_err[valid_pk]).statistic)
        auroc = float(roc_auc_score(worst25, sv))

        curve = {}
        for fr in ret_grid:
            wmae, pf = fold_weighted_retention_mae(mae, sv, fold_ids, fr)
            curve[f"{int(round(fr*100))}"] = {
                "weighted_mae": wmae,
                "drop_pct_vs_all": float(100.0 * (wmae - mae_all) / (mae_all + 1e-12)),
                "per_fold_mae": pf,
            }

        # Pooled-178 retention reference (secondary diagnostic)
        pooled_ref = {}
        ord_all = np.argsort(sv, kind="mergesort")
        for fr in key_fracs:
            k = len(mae) if fr >= 0.999 else max(1, int(round(fr * len(mae))))
            pm = float(mae[ord_all[:k]].mean())
            pooled_ref[f"{int(round(fr*100))}"] = {
                "pooled_mae": pm,
                "drop_pct_vs_all": float(100.0 * (pm - mae_all) / (mae_all + 1e-12)),
            }

        score_summaries[sname] = {
            "spearman_rho_mae_pooled": rho_mae_pool,
            "spearman_rho_mae_fold_mean": float(np.mean(rho_mae_folds)),
            "spearman_rho_mae_per_fold": rho_mae_folds,
            "spearman_rho_1_minus_peak_f1": rho_pk_pool,
            "auroc_worst25": auroc,
            "fold_weighted_curve": curve,
            "pooled_retention_ref": pooled_ref,
        }

    # Within-fold molecule-level paired bootstrap (B=5,000), re-ranking inside every fold per replicate
    fold_indices = [np.where(fold_ids == f)[0] for f in range(5)]
    fold_sizes = [len(idx) for idx in fold_indices]
    fold_k = {fr: [max(1, int(round(fr * nf))) for nf in fold_sizes] for fr in [0.25, 0.50, 0.75]}

    primary_vec = np.asarray(scores_dict[primary_score_name], dtype=np.float64)
    comparisons = {}
    for ref_name in compare_against:
        ref_vec = np.asarray(scores_dict[ref_name], dtype=np.float64)
        rng = np.random.default_rng(boot_seed + (abs(hash(ref_name)) % 10000))

        # Point estimates + per-fold win counts
        point = {}
        for fr in [0.25, 0.50, 0.75]:
            k_str = f"{int(round(fr*100))}"
            mp, pfp = score_summaries[primary_score_name]["fold_weighted_curve"][k_str]["weighted_mae"], \
                      score_summaries[primary_score_name]["fold_weighted_curve"][k_str]["per_fold_mae"]
            mr, pfr = score_summaries[ref_name]["fold_weighted_curve"][k_str]["weighted_mae"], \
                      score_summaries[ref_name]["fold_weighted_curve"][k_str]["per_fold_mae"]
            fold_diffs = [float(a - b) for a, b in zip(pfp, pfr)]
            point[f"ret{k_str}"] = {
                "delta_mae": float(mp - mr),
                "per_fold_delta_mae": fold_diffs,
                "folds_improved_out_of_5": int(sum(d < 0.0 for d in fold_diffs)),
            }

        b_dm = {fr: np.empty(n_boot, dtype=np.float64) for fr in [0.25, 0.50, 0.75]}
        b_drho = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            boot_idx_list = []
            tot_p = {fr: 0.0 for fr in [0.25, 0.50, 0.75]}
            tot_r = {fr: 0.0 for fr in [0.25, 0.50, 0.75]}
            tot_k = {fr: 0 for fr in [0.25, 0.50, 0.75]}
            for f in range(5):
                fidx = fold_indices[f]
                nf = fold_sizes[f]
                draw = fidx[rng.integers(0, nf, size=nf)]
                boot_idx_list.append(draw)
                mf = mae[draw]
                pf_s = primary_vec[draw]
                rf_s = ref_vec[draw]
                ord_p = np.argsort(pf_s, kind="mergesort")
                ord_r = np.argsort(rf_s, kind="mergesort")
                for fr in [0.25, 0.50, 0.75]:
                    kf = fold_k[fr][f]
                    tot_p[fr] += float(mf[ord_p[:kf]].sum())
                    tot_r[fr] += float(mf[ord_r[:kf]].sum())
                    tot_k[fr] += kf
            all_draw = np.concatenate(boot_idx_list)
            b_drho[b] = fast_spearman(primary_vec[all_draw], mae[all_draw]) - fast_spearman(ref_vec[all_draw], mae[all_draw])
            for fr in [0.25, 0.50, 0.75]:
                b_dm[fr][b] = (tot_p[fr] / tot_k[fr]) - (tot_r[fr] / tot_k[fr])

        for fr in [0.25, 0.50, 0.75]:
            k_str = f"{int(round(fr*100))}"
            point[f"ret{k_str}"]["ci95_within_fold_boot"] = [
                float(np.percentile(b_dm[fr], 2.5)),
                float(np.percentile(b_dm[fr], 97.5)),
            ]

        point["delta_spearman_rho"] = float(
            score_summaries[primary_score_name]["spearman_rho_mae_pooled"]
            - score_summaries[ref_name]["spearman_rho_mae_pooled"]
        )
        point["delta_spearman_rho_ci95"] = [
            float(np.percentile(b_drho, 2.5)),
            float(np.percentile(b_drho, 97.5)),
        ]
        comparisons[f"{primary_score_name}_vs_{ref_name}"] = point

    return {
        "n": int(len(mae)),
        "fwd_metrics": {
            "r2": float(m_fwd["r2"]),
            "pearson": float(m_fwd["pearson"]),
            "cosine": float(m_fwd["cosine"]),
            "mae": mae_all,
            "peak_f1_20": float(np.nanmean(peak_f1)),
        },
        "scores": score_summaries,
        "paired_comparisons": comparisons,
    }


def summarize_across_seeds(seed_evals: dict) -> dict:
    """Summarize across-seed mean +/- s.d. of independent single-model evaluations."""
    vals = list(seed_evals.values())
    def ms(arr):
        return {"mean": float(np.mean(arr)), "sd": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0}

    out = {
        "n_seeds": len(vals),
        "fwd_r2": ms([v["fwd_metrics"]["r2"] for v in vals]),
        "fwd_pearson": ms([v["fwd_metrics"]["pearson"] for v in vals]),
        "fwd_mae": ms([v["fwd_metrics"]["mae"] for v in vals]),
        "fwd_peak_f1_20": ms([v["fwd_metrics"]["peak_f1_20"] for v in vals]),
        "scores": {},
        "deltas": {},
    }
    for sname in ["u_cyc", "mean_pred", "u_fp"]:
        out["scores"][sname] = {
            "spearman_rho_mae_pooled": ms([v["scores"][sname]["spearman_rho_mae_pooled"] for v in vals]),
            "spearman_rho_mae_fold_mean": ms([v["scores"][sname]["spearman_rho_mae_fold_mean"] for v in vals]),
            "spearman_rho_1_minus_peak_f1": ms([v["scores"][sname]["spearman_rho_1_minus_peak_f1"] for v in vals]),
            "auroc_worst25": ms([v["scores"][sname]["auroc_worst25"] for v in vals]),
            "ret25_mae": ms([v["scores"][sname]["fold_weighted_curve"]["25"]["weighted_mae"] for v in vals]),
            "ret50_mae": ms([v["scores"][sname]["fold_weighted_curve"]["50"]["weighted_mae"] for v in vals]),
            "ret75_mae": ms([v["scores"][sname]["fold_weighted_curve"]["75"]["weighted_mae"] for v in vals]),
            "ret100_mae": ms([v["scores"][sname]["fold_weighted_curve"]["100"]["weighted_mae"] for v in vals]),
        }
    for cname in ["u_fp_vs_u_cyc", "u_fp_vs_mean_pred"]:
        out["deltas"][cname] = {
            "delta_spearman_rho": ms([v["paired_comparisons"][cname]["delta_spearman_rho"] for v in vals]),
            "delta_ret25_mae": ms([v["paired_comparisons"][cname]["ret25"]["delta_mae"] for v in vals]),
            "delta_ret50_mae": ms([v["paired_comparisons"][cname]["ret50"]["delta_mae"] for v in vals]),
            "delta_ret75_mae": ms([v["paired_comparisons"][cname]["ret75"]["delta_mae"] for v in vals]),
        }
    return out


def eval_existing_4seed_ensemble_control(sir, sra, wn, strict_rows, fold_ids) -> dict:
    """Evaluate existing 4-seed unidirectional SpecAdapt ensemble disagreement sigma_ens on the
    EXACT same 178 strict molecules and 5 folds (reported strictly separately from single-model u_FP).
    """
    out = {}
    for direction, tag, x_src, y_true in [
        ("ir_to_ra", "ir", sir[strict_rows], sra[strict_rows]),
        ("ra_to_ir", "ra", sra[strict_rows], sir[strict_rows]),
    ]:
        preds = []
        for s in range(4):
            d = V3_CAMP / f"runs/vt3_vb_phys_{tag}_s{s}"
            p = np.load(d / "sdbs_cv_oof_pred.npy")
            r = np.load(d / "sdbs_cv_oof_rows.npy")
            # Align strictly to strict_rows order
            row_to_pos = {int(rv): idx for idx, rv in enumerate(r)}
            aligned = np.stack([p[row_to_pos[int(rv)]] for rv in strict_rows], axis=0)
            preds.append(aligned)
        preds = np.stack(preds, axis=0)  # (4, 178, 1024)
        y_ens = preds.mean(axis=0)
        sigma_ens = preds.std(axis=0).mean(axis=1)
        y_bar = y_ens.mean(axis=1)
        out[direction] = evaluate_oof_direction(
            x_src=x_src, y_true=y_true, y_hat=y_ens,
            scores_dict={"sigma_ens": sigma_ens, "mean_pred": y_bar},
            fold_ids=fold_ids, wn=wn,
            primary_score_name="sigma_ens", compare_against=["mean_pred"],
            n_boot=5000, boot_seed=20261223,
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=250)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--threads-per-fold", type=int, default=4)
    ap.add_argument("--no-bf16-train", action="store_true")
    ap.add_argument("--force-retrain", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    ds = V2_CAMP / "data/sdbs_strict"
    sir = norm01_np(np.load(ds / "ir_all.npy"))
    sra = norm01_np(np.load(ds / "raman_all.npy"))
    wn = np.load(ds / "wavenumbers_nominal.npy")
    sp = np.load(ds / "splits.npz")

    # Canonical ordering across all 178 strict molecules + exact fold ID mapping
    strict_rows = np.sort(sp["all_strict"]).astype(np.int64)
    row_to_idx = {int(r): i for i, r in enumerate(strict_rows)}
    fold_ids = np.full(len(strict_rows), -1, dtype=np.int64)
    for f in range(5):
        for r in sp[f"fold{f}_test"]:
            fold_ids[row_to_idx[int(r)]] = f
    assert (fold_ids >= 0).all()

    oof_arrays = {"strict_rows": strict_rows, "fold_ids": fold_ids}
    audit = {
        "meta": {
            "dataset": "SDBS-Strict (n=178 real paired FT-IR <-> real paired Raman, 5-fold CV)",
            "model": "Single Bidirectional VibraFM (22.41M frozen + 0.50M 2.2% Bidir SpecAdapt)",
            "seeds": args.seeds,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "train_autocast": "bfloat16" if not args.no_bf16_train else "fp32",
            "eval_precision": "fp32",
            "n_bootstrap": 5000,
            "bootstrap_scheme": "within-fold molecule-level paired resampling with per-replicate re-ranking",
        },
        "single_model_bidir": {"ir_to_ra": {"seeds": {}}, "ra_to_ir": {"seeds": {}}},
        "fold_metadata": {},
    }

    ctx = mp.get_context("spawn")
    for seed in args.seeds:
        t_s = time.time()
        print(f"\n=== SDBS-178 5-FOLD BIDIR SPECADAPT | SEED {seed} (5 Parallel Workers x {args.threads_per_fold} Threads) ===", flush=True)
        tasks = [
            {
                "seed": seed, "fold": f, "epochs": args.epochs, "batch_size": args.batch_size,
                "lr": args.lr, "threads": args.threads_per_fold,
                "use_bf16_train": (not args.no_bf16_train), "force_retrain": args.force_retrain,
            }
            for f in range(5)
        ]
        with ctx.Pool(processes=5) as pool:
            fold_outs = pool.map(train_and_eval_fold, tasks)

        # Assemble exact 178-molecule OOF arrays aligned to strict_rows
        N = len(strict_rows)
        i2r_yh = np.zeros((N, 1024), dtype=np.float32)
        i2r_xc = np.zeros((N, 1024), dtype=np.float32)
        i2r_yf = np.zeros((N, 1024), dtype=np.float32)
        r2i_yh = np.zeros((N, 1024), dtype=np.float32)
        r2i_xc = np.zeros((N, 1024), dtype=np.float32)
        r2i_yf = np.zeros((N, 1024), dtype=np.float32)

        audit["fold_metadata"][f"seed{seed}"] = []
        for fo in fold_outs:
            pos = np.array([row_to_idx[int(r)] for r in fo["test_rows"]], dtype=np.int64)
            i2r_yh[pos] = fo["i2r_yhat"]
            i2r_xc[pos] = fo["i2r_xcyc"]
            i2r_yf[pos] = fo["i2r_yfp"]
            r2i_yh[pos] = fo["r2i_yhat"]
            r2i_xc[pos] = fo["r2i_xcyc"]
            r2i_yf[pos] = fo["r2i_yfp"]
            audit["fold_metadata"][f"seed{seed}"].append({
                "fold": fo["fold"], "n_test": len(pos), "best_epoch": fo["best_epoch"],
                "best_val_score": fo["best_val_score"], "total_params": fo["total_params"],
                "trainable_params": fo["trainable_params"], "train_seconds": fo["train_seconds"],
            })

        oof_arrays[f"s{seed}_i2r_yhat"] = i2r_yh
        oof_arrays[f"s{seed}_i2r_xcyc"] = i2r_xc
        oof_arrays[f"s{seed}_i2r_yfp"] = i2r_yf
        oof_arrays[f"s{seed}_r2i_yhat"] = r2i_yh
        oof_arrays[f"s{seed}_r2i_xcyc"] = r2i_xc
        oof_arrays[f"s{seed}_r2i_yfp"] = r2i_yf

        # Evaluate this single seed independently for BOTH directions
        for direction, x_src, y_true, yh, xc, yf in [
            ("ir_to_ra", sir[strict_rows], sra[strict_rows], i2r_yh, i2r_xc, i2r_yf),
            ("ra_to_ir", sra[strict_rows], sir[strict_rows], r2i_yh, r2i_xc, r2i_yf),
        ]:
            scores_d = {
                "u_cyc": np.mean(np.abs(xc - x_src), axis=1),
                "mean_pred": np.mean(yh, axis=1),
                "u_fp": np.mean(np.abs(yf - yh), axis=1),
            }
            ev = evaluate_oof_direction(
                x_src=x_src, y_true=y_true, y_hat=yh, scores_dict=scores_d,
                fold_ids=fold_ids, wn=wn, primary_score_name="u_fp",
                compare_against=["u_cyc", "mean_pred"], n_boot=5000, boot_seed=20261223 + seed,
            )
            audit["single_model_bidir"][direction]["seeds"][f"seed{seed}"] = ev
            sc_fp = ev["scores"]["u_fp"]
            sc_cy = ev["scores"]["u_cyc"]
            sc_yb = ev["scores"]["mean_pred"]
            c_cy = ev["paired_comparisons"]["u_fp_vs_u_cyc"]["ret25"]
            c_yb = ev["paired_comparisons"]["u_fp_vs_mean_pred"]["ret25"]
            print(
                f"  [OOF s{seed} {direction}] R2={ev['fwd_metrics']['r2']:+.4f} F1@20={ev['fwd_metrics']['peak_f1_20']:.4f} "
                f"MAE={ev['fwd_metrics']['mae']:.5f} | "
                f"rho(MAE): cyc={sc_cy['spearman_rho_mae_pooled']:.3f}, ybar={sc_yb['spearman_rho_mae_pooled']:.3f}, "
                f"uFP={sc_fp['spearman_rho_mae_pooled']:.3f} | rho(1-F1)={sc_fp['spearman_rho_1_minus_peak_f1']:+.3f} | "
                f"ret25: uFP={sc_fp['fold_weighted_curve']['25']['weighted_mae']:.5f} "
                f"(vs cyc {c_cy['delta_mae']:+.5f} {c_cy['ci95_within_fold_boot']}, {c_cy['folds_improved_out_of_5']}/5; "
                f"vs ybar {c_yb['delta_mae']:+.5f} {c_yb['ci95_within_fold_boot']}, {c_yb['folds_improved_out_of_5']}/5)",
                flush=True,
            )
        print(f"  [Seed {seed} complete in {time.time()-t_s:.1f}s]", flush=True)

    # Across-seed summaries (still strictly single-model!)
    audit["single_model_bidir"]["ir_to_ra"]["summary_across_seeds"] = summarize_across_seeds(
        audit["single_model_bidir"]["ir_to_ra"]["seeds"]
    )
    audit["single_model_bidir"]["ra_to_ir"]["summary_across_seeds"] = summarize_across_seeds(
        audit["single_model_bidir"]["ra_to_ir"]["seeds"]
    )

    # Separate 4-seed unidirectional ensemble disagreement control on exact same 178 molecules & 5 folds
    print("\n=== SEPARATE CONTROL: EXISTING 4-SEED UNIDIR SPECADAPT ENSEMBLE DISAGREEMENT (sigma_ens) ===", flush=True)
    audit["ensemble_4seed_unidir_control"] = eval_existing_4seed_ensemble_control(sir, sra, wn, strict_rows, fold_ids)
    for direction in ["ir_to_ra", "ra_to_ir"]:
        ev = audit["ensemble_4seed_unidir_control"][direction]
        se = ev["scores"]["sigma_ens"]
        sy = ev["scores"]["mean_pred"]
        c_yb = ev["paired_comparisons"]["sigma_ens_vs_mean_pred"]["ret25"]
        print(
            f"  [4-Seed Ens {direction}] R2={ev['fwd_metrics']['r2']:+.4f} F1@20={ev['fwd_metrics']['peak_f1_20']:.4f} "
            f"MAE={ev['fwd_metrics']['mae']:.5f} | "
            f"rho(MAE): sigma_ens={se['spearman_rho_mae_pooled']:.3f}, ybar={sy['spearman_rho_mae_pooled']:.3f} | "
            f"rho(1-F1)={se['spearman_rho_1_minus_peak_f1']:+.3f} | "
            f"ret25: sigma_ens={se['fold_weighted_curve']['25']['weighted_mae']:.5f} "
            f"(vs ybar {c_yb['delta_mae']:+.5f} {c_yb['ci95_within_fold_boot']}, {c_yb['folds_improved_out_of_5']}/5)",
            flush=True,
        )

    audit["meta"]["total_seconds"] = time.time() - t_all
    out_npz = V3_CAMP / "analysis/sdbs_bidir_ufp_oof_v3.npz"
    out_json = V3_CAMP / "analysis/SDBS_BIDIR_UFP_CV_AUDIT_V3.json"
    np.savez_compressed(out_npz, **oof_arrays)
    out_json.write_text(json.dumps(audit, indent=2))
    print(f"\n[DONE] Saved {out_json} and {out_npz} in {audit['meta']['total_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
