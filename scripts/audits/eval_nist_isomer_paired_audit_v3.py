"""Exact per-molecule & formula-clustered bootstrap audit of NIST-481 & NIST-in-8,195
same-formula constitutional isomer retrieval: Direct vs Fixed-Weight Dual vs Confidence-Gated Dual.

Uses the exact locked validation hyperparameters from MASTER_RESULTS_V3.json
(val_lam=0.15, val_mode='zscore', tau_95_fp=0.019005121290683734) and exact 4-seed
VibraFM retrieval + translation checkpoints in FP32, reporting:
  - n_valid_queries (queries with >=2 distinct same-formula candidates in the gallery)
  - n_formula_groups (distinct molecular formulas among valid queries)
  - exact Top-1 counts (k/n), MRR, wrong->right and right->wrong flip counts
  - formula-clustered paired bootstrap 95% CIs (B=5,000, resampling whole formula groups)
    for (Gated - Direct), (Fixed - Direct), and (Gated - Fixed).

Outputs: campaigns/vibratrans_v3_nmi_20261213/analysis/NIST_ISOMER_PAIRED_AUDIT_V3.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

V3_CODE = Path(__file__).resolve().parent
V3_CAMP = V3_CODE.parent
ROOT = V3_CAMP.parent.parent
V2_CAMP = ROOT / "campaigns/vibratrans_v2_experimental_20261210"
UPGRADE_DIR = ROOT / "campaigns/vibratrans_upgrade_20261030"
sys.path.insert(0, str(V3_CODE))
sys.path.insert(0, str(V2_CAMP / "code"))

from eval_v3_master_nmi import load_v3_checkpoint
from metrics_v2 import norm01_np
from probe_dualview_retrieval import build_tasks, encode_gallery, encode_queries, row_zscore
from retrieve_v3 import VibraTransV3Retriever
from train_v2 import predict_dataset


def same_formula_ranks(sim: np.ndarray, q_form: list, g_form: list, gt_idx: np.ndarray) -> tuple:
    """Compute exact 1-based same-formula rank for every valid query (>=2 same-formula candidates)."""
    g_form_arr = np.asarray(g_form)
    valid_q, valid_forms, ranks = [], [], []
    for i in range(len(q_form)):
        mask = (g_form_arr == q_form[i])
        if int(mask.sum()) < 2:
            continue
        cand_idx = np.where(mask)[0]
        gt = int(gt_idx[i])
        scores = sim[i, cand_idx]
        gt_score = sim[i, gt]
        # Exact rank matching probe_dualview_retrieval.score_sim (strictly greater + 1)
        rank = int(np.sum(scores > gt_score) + 1)
        valid_q.append(i)
        valid_forms.append(q_form[i])
        ranks.append(rank)
    return np.asarray(valid_q, dtype=np.int64), np.asarray(valid_forms), np.asarray(ranks, dtype=np.int64)


def formula_clustered_compare(ranks_a: np.ndarray, ranks_b: np.ndarray, forms: np.ndarray, n_boot: int = 5000, seed: int = 20261223) -> dict:
    """Compare method A vs method B on exact same valid queries, resampling whole formula groups."""
    hit_a = (ranks_a == 1).astype(np.float64)
    hit_b = (ranks_b == 1).astype(np.float64)
    rr_a = 1.0 / ranks_a.astype(np.float64)
    rr_b = 1.0 / ranks_b.astype(np.float64)

    w2r = int(np.sum((hit_b == 0) & (hit_a == 1)))
    r2w = int(np.sum((hit_b == 1) & (hit_a == 0)))
    both_r = int(np.sum((hit_b == 1) & (hit_a == 1)))
    both_w = int(np.sum((hit_b == 0) & (hit_a == 0)))

    uniq_f = np.unique(forms)
    grp_indices = [np.where(forms == fm)[0] for fm in uniq_f]
    G = len(grp_indices)

    rng = np.random.default_rng(seed)
    d_top1 = np.empty(n_boot, dtype=np.float64)
    d_mrr = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        draw_g = rng.integers(0, G, size=G)
        idx = np.concatenate([grp_indices[g] for g in draw_g])
        d_top1[b] = float(hit_a[idx].mean() - hit_b[idx].mean())
        d_mrr[b] = float(rr_a[idx].mean() - rr_b[idx].mean())

    return {
        "n_valid_queries": int(len(ranks_a)),
        "n_formula_groups": int(G),
        "a_top1": float(hit_a.mean()),
        "a_top1_count": int(hit_a.sum()),
        "b_top1": float(hit_b.mean()),
        "b_top1_count": int(hit_b.sum()),
        "delta_top1": float(hit_a.mean() - hit_b.mean()),
        "delta_top1_ci95_formula_cluster": [float(np.percentile(d_top1, 2.5)), float(np.percentile(d_top1, 97.5))],
        "a_mrr": float(rr_a.mean()),
        "b_mrr": float(rr_b.mean()),
        "delta_mrr": float(rr_a.mean() - rr_b.mean()),
        "delta_mrr_ci95_formula_cluster": [float(np.percentile(d_mrr, 2.5)), float(np.percentile(d_mrr, 97.5))],
        "wrong_to_right": w2r,
        "right_to_wrong": r2w,
        "both_right": both_r,
        "both_wrong": both_w,
        "net_flips": w2r - r2w,
    }


def main():
    t0 = time.time()
    torch.set_num_threads(16)
    device = "cpu"

    master = json.loads((V3_CAMP / "analysis/MASTER_RESULTS_V3.json").read_text())
    ret_meta = master["retrieval_v3"]["ir"]
    best_lam = float(ret_meta["val_lam"])
    best_mode = str(ret_meta["val_mode"])
    tau_95 = float(ret_meta["tau_95_fp"])
    print(f"Using locked validation params: val_lam={best_lam}, val_mode={best_mode}, tau_95_fp={tau_95:.8f}", flush=True)

    tasks_all = build_tasks("ir")
    target_tasks = {k: tasks_all[k] for k in ["nist_481_dom1", "nist_in_8195_dom1"]}
    tokenizer = AutoTokenizer.from_pretrained(str(UPGRADE_DIR / "vib2mol/models/MolTokenizer"), local_files_only=True)

    # 1. Compute 4-seed direct similarity matrices
    sim_dir = {k: [] for k in target_tasks}
    for s in range(4):
        bb, _ = load_v3_checkpoint(str(V3_CAMP / f"runs/vt3_vb_phys_ir_s{s}/best.pt"), device)
        ret = VibraTransV3Retriever(bb, target_mode=2, device=device)
        st = torch.load(V3_CAMP / f"runs/vt3_ret_ir_s{s}/best.pt", map_location=device, weights_only=False)
        ret.load_state_dict(st["model"])
        ret.eval()
        for tname, (X_q, _, _, g_k, _, _, dom_id) in target_tasks.items():
            g = encode_gallery(ret, tokenizer, g_k, device)
            q = encode_queries(ret, X_q, dom_id, device)
            sim_dir[tname].append(q @ g.T)
        del ret

    # 2. Compute 4-seed virtual Raman + ensemble u_FP on NIST-481 queries (identical X_q for both tasks!)
    X_nist = target_tasks["nist_481_dom1"][0]
    tr_m = [load_v3_checkpoint(str(V3_CAMP / f"runs/vt3_vb_phys_ir_s{s}/best.pt"), device)[0] for s in range(4)]
    bwd_m = [load_v3_checkpoint(str(V3_CAMP / f"runs/vt3_vb_phys_ra_s{s}/best.pt"), device)[0] for s in range(4)]
    pe = norm01_np(np.mean([predict_dataset(m, X_nist, target_mode=2, domain_id=1, device=device, batch_size=128) for m in tr_m], axis=0))
    xc = np.mean([predict_dataset(m, pe, target_mode=0, domain_id=0, device=device, batch_size=128) for m in bwd_m], axis=0)
    yf = np.mean([predict_dataset(m, xc, target_mode=2, domain_id=0, device=device, batch_size=128) for m in tr_m], axis=0)
    u_fp_nist = np.abs(yf - pe).mean(axis=1)
    del tr_m, bwd_m

    # 3. Compute 4-seed translated similarity matrices
    sim_tr = {k: [] for k in target_tasks}
    for s in range(4):
        bb, _ = load_v3_checkpoint(str(V3_CAMP / f"runs/vt3_vb_phys_ra_s{s}/best.pt"), device)
        ret = VibraTransV3Retriever(bb, target_mode=0, device=device)
        st = torch.load(V3_CAMP / f"runs/vt3_ret_ra_s{s}/best.pt", map_location=device, weights_only=False)
        ret.load_state_dict(st["model"])
        ret.eval()
        for tname, (_, _, _, g_k, _, _, _) in target_tasks.items():
            g = encode_gallery(ret, tokenizer, g_k, device)
            q = encode_queries(ret, pe, domain_id=0, device=device)
            sim_tr[tname].append(q @ g.T)
        del ret

    gate = 1.0 / (1.0 + np.exp(np.clip((u_fp_nist - tau_95) / (0.15 * tau_95 + 1e-8), -20, 20)))
    lam_i = (best_lam * gate)[:, None]

    audit = {
        "meta": {
            "val_lam": best_lam,
            "val_mode": best_mode,
            "tau_95_fp": tau_95,
            "mean_gate_weight": float(gate.mean()),
            "n_boot": 5000,
            "bootstrap_scheme": "molecular-formula-clustered paired bootstrap",
        },
        "tasks": {},
    }

    for tname, (_, q_kek, q_form, _, g_form, gt_idx, _) in target_tasks.items():
        ens_d = np.mean(sim_dir[tname], axis=0)
        ens_t = np.mean(sim_tr[tname], axis=0)
        sd = row_zscore(ens_d) if best_mode == "zscore" else ens_d
        st = row_zscore(ens_t) if best_mode == "zscore" else ens_t

        sim_direct = ens_d
        sim_fixed = (1.0 - best_lam) * sd + best_lam * st
        sim_gated = (1.0 - lam_i) * sd + lam_i * st

        vq, vforms, r_dir = same_formula_ranks(sim_direct, q_kek if False else q_form, g_form, gt_idx)
        _, _, r_fix = same_formula_ranks(sim_fixed, q_form, g_form, gt_idx)
        _, _, r_gat = same_formula_ranks(sim_gated, q_form, g_form, gt_idx)

        c_gat_dir = formula_clustered_compare(r_gat, r_dir, vforms)
        c_fix_dir = formula_clustered_compare(r_fix, r_dir, vforms)
        c_gat_fix = formula_clustered_compare(r_gat, r_fix, vforms)

        audit["tasks"][tname] = {
            "n_total_queries": int(len(q_form)),
            "n_gallery": int(len(g_form)),
            "n_valid_isomer_queries": int(len(vq)),
            "n_formula_groups": int(len(np.unique(vforms))),
            "direct_top1": c_gat_dir["b_top1"],
            "direct_top1_count": c_gat_dir["b_top1_count"],
            "direct_mrr": c_gat_dir["b_mrr"],
            "fixed_dual_top1": c_fix_dir["a_top1"],
            "fixed_dual_top1_count": c_fix_dir["a_top1_count"],
            "fixed_dual_mrr": c_fix_dir["a_mrr"],
            "gated_dual_top1": c_gat_dir["a_top1"],
            "gated_dual_top1_count": c_gat_dir["a_top1_count"],
            "gated_dual_mrr": c_gat_dir["a_mrr"],
            "gated_vs_direct": c_gat_dir,
            "fixed_vs_direct": c_fix_dir,
            "gated_vs_fixed": c_gat_fix,
        }
        print(
            f"\n[{tname}] valid={len(vq)} queries across {len(np.unique(vforms))} formula groups | "
            f"Direct={c_gat_dir['b_top1_count']}/{len(vq)} ({c_gat_dir['b_top1']*100:.2f}%), "
            f"Fixed={c_fix_dir['a_top1_count']}/{len(vq)} ({c_fix_dir['a_top1']*100:.2f}%), "
            f"Gated={c_gat_dir['a_top1_count']}/{len(vq)} ({c_gat_dir['a_top1']*100:.2f}%)\n"
            f"  Gated vs Direct: W->R={c_gat_dir['wrong_to_right']}, R->W={c_gat_dir['right_to_wrong']}, "
            f"dTop1={c_gat_dir['delta_top1']*100:+.2f}pp CI95={[round(x*100,2) for x in c_gat_dir['delta_top1_ci95_formula_cluster']]}\n"
            f"  Fixed vs Direct: W->R={c_fix_dir['wrong_to_right']}, R->W={c_fix_dir['right_to_wrong']}, "
            f"dTop1={c_fix_dir['delta_top1']*100:+.2f}pp CI95={[round(x*100,2) for x in c_fix_dir['delta_top1_ci95_formula_cluster']]}\n"
            f"  Gated vs Fixed : W->R={c_gat_fix['wrong_to_right']}, R->W={c_gat_fix['right_to_wrong']}, "
            f"dTop1={c_gat_fix['delta_top1']*100:+.2f}pp CI95={[round(x*100,2) for x in c_gat_fix['delta_top1_ci95_formula_cluster']]}",
            flush=True,
        )

    audit["meta"]["seconds"] = time.time() - t0
    out_p = V3_CAMP / "analysis/NIST_ISOMER_PAIRED_AUDIT_V3.json"
    out_p.write_text(json.dumps(audit, indent=2))
    print(f"\n[DONE] Saved {out_p} in {audit['meta']['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
