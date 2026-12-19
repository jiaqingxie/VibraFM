"""Fast 4-way parallel CPU builder for Figure 5 real 4-seed retrieval cache:
  - 4-seed exact u_FP & confidence gate g(u_FP) across ViBench IR/Ra, SDBS-54 IR/Ra, NIST-481
  - 4-seed exact formula-complete ViBench isomer crowding stratification (2, 3-5, 6-10, >10)
  - 4-seed exact hero same-formula constitutional isomer flip cases (Direct #2/#3 -> Gated Dual #1!)
  - 4-seed exact zero-shot real wet-lab NIST-481 Rank #1 cases!

Runs 4 seed workers in parallel (16 CPU threads each = 64 cores on 128-core host -> ~60s total!).
"""
import json
import os
import sys
import time
import multiprocessing
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from transformers import AutoTokenizer

ROOT = Path(".")
V3 = ROOT / "campaigns/vibratrans_v3_nmi_20261213"
V2 = ROOT / "campaigns/vibratrans_v2_experimental_20261210"
UP = ROOT / "campaigns/vibratrans_upgrade_20261030"

sys.path.insert(0, str(V3 / "code"))
sys.path.insert(0, str(V2 / "code"))
sys.path.insert(0, str(UP / "vib2mol"))


def _worker_translate(args):
    """Run one seed's translator on a dict of {key: (X, tmode, dom_id)}."""
    seed, tag, jobs = args
    os.environ["OMP_NUM_THREADS"] = "16"
    torch.set_num_threads(16)
    from eval_v3_master_nmi import predict_dataset
    from retrieve_v3 import load_v3_checkpoint

    m, _ = load_v3_checkpoint(str(V3 / f"runs/vt3_vb_phys_{tag}_s{seed}/best.pt"), "cpu")
    out = {}
    for k, (X, tmode, dom_id) in jobs.items():
        out[k] = predict_dataset(m, X, target_mode=tmode, domain_id=dom_id, device="cpu", batch_size=256)
    return seed, out


def _worker_retrieve(args):
    """Run one seed's retriever (ir or ra) on specified (query, gallery) jobs."""
    seed, tag, jobs = args
    os.environ["OMP_NUM_THREADS"] = "16"
    torch.set_num_threads(16)
    from probe_dualview_retrieval import encode_gallery, encode_queries
    from retrieve_v3 import VibraTransV3Retriever, load_v3_checkpoint

    tmode = 2 if tag == "ir" else 0
    bb, _ = load_v3_checkpoint(str(V3 / f"runs/vt3_vb_phys_{tag}_s{seed}/best.pt"), "cpu")
    ret = VibraTransV3Retriever(bb, target_mode=tmode, device="cpu")
    st = torch.load(V3 / f"runs/vt3_ret_{tag}_s{seed}/best.pt", map_location="cpu", weights_only=False)
    ret.load_state_dict(st["model"]); ret.eval()
    tok = AutoTokenizer.from_pretrained(str(UP / "vib2mol/models/MolTokenizer"), local_files_only=True)

    gcache = {}
    out = {}
    for k, (X_q, dom_id, g_kek) in jobs.items():
        gk = (len(g_kek), g_kek[0], g_kek[-1])
        if gk not in gcache:
            gcache[gk] = encode_gallery(ret, tok, g_kek, "cpu", batch_size=256)
        q = encode_queries(ret, X_q, dom_id, "cpu", batch_size=256)
        out[k] = (q @ gcache[gk].T).astype(np.float32)
    return seed, out


def run_build():
    t0 = time.time()
    from metrics_v2 import norm01_np
    from probe_dualview_retrieval import row_zscore
    from retrieve_v2 import canonical_kekule_and_formula

    master = json.loads((V3 / "analysis/MASTER_RESULTS_V3.json").read_text())
    tau_ir = float(master["retrieval_v3"]["ir"]["tau_95_fp"])
    tau_ra = float(master["retrieval_v3"]["raman"]["tau_95_fp"])
    lam_ir = float(master["retrieval_v3"]["ir"]["val_lam"])
    lam_ra = float(master["retrieval_v3"]["raman"]["val_lam"])

    vb_dir = ROOT / "campaigns/spectraflow_20261003_remaining/derived/vibench_full"
    vb_ir_all = norm01_np(np.load(vb_dir / "ir.npy"))
    vb_ra_all = norm01_np(np.load(vb_dir / "raman.npy"))
    mol_df = pd.read_csv(UP / "data/retrieval_molecules.csv", keep_default_na=False).set_index("row")
    sp = np.load(UP / "data/retrieval_split.npz")
    te_rows = sp["test"]
    te_smis = mol_df.loc[te_rows, "canonical_smiles"].tolist()
    te_kek, te_form = canonical_kekule_and_formula(te_smis)

    form_to_pos = defaultdict(list)
    for pos, fm in enumerate(te_form):
        form_to_pos[fm].append(pos)

    rng = np.random.default_rng(2026)
    buckets = {
        "2": [f for f, ps in form_to_pos.items() if len(ps) == 2],
        "3-5": [f for f, ps in form_to_pos.items() if 3 <= len(ps) <= 5],
        "6-10": [f for f, ps in form_to_pos.items() if 6 <= len(ps) <= 10],
        ">10": [f for f, ps in form_to_pos.items() if len(ps) >= 11],
    }
    targets = {"2": 70, "3-5": 40, "6-10": 20, ">10": 8}
    sel_pos = []
    for bk, fms in buckets.items():
        chosen = rng.choice(sorted(fms), size=min(targets[bk], len(fms)), replace=False)
        for fm in chosen:
            sel_pos.extend(form_to_pos[fm])
    sel_pos = np.array(sorted(set(sel_pos)), dtype=np.int64)
    print(f"Selected formula-complete isomer benchmark: n={len(sel_pos)} molecules across {len(set(te_form[p] for p in sel_pos))} formulas", flush=True)

    sub_rows = te_rows[sel_pos]
    sub_ir = vb_ir_all[sub_rows]
    sub_ra = vb_ra_all[sub_rows]
    sub_smis = [te_smis[p] for p in sel_pos]
    sub_kek = [te_kek[p] for p in sel_pos]
    sub_form = [te_form[p] for p in sel_pos]
    sub_fsize = np.array([len(form_to_pos[f]) for f in sub_form], dtype=np.int64)

    dn = V2 / "data/nist_exp_ir"
    nist_ir = norm01_np(np.load(dn / "exp_ir.npy"))[np.load(dn / "splits.npz")["unseen_test"]]
    nmol = pd.read_csv(dn / "molecules.csv", keep_default_na=False).iloc[np.load(dn / "splits.npz")["unseen_test"]]
    nist_smis = nmol["canonical_smiles"].tolist()
    nist_rec = nmol["record_id"].tolist()
    nist_kek, nist_form = canonical_kekule_and_formula(nist_smis)

    ds = V2 / "data/sdbs_strict"
    sdbs_idx = np.load(ds / "splits.npz")["test"]
    sdbs_ir = norm01_np(np.load(ds / "ir_all.npy"))[sdbs_idx]
    sdbs_ra = norm01_np(np.load(ds / "raman_all.npy"))[sdbs_idx]

    idx_ir_ufp = np.linspace(0, len(sel_pos) - 1, min(350, len(sel_pos)), dtype=int)
    sub_ir_ufp = sub_ir[idx_ir_ufp]

    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context("spawn")) as ex:
        # ---- Pass 1: Forward translations (4 seeds in parallel) ----
        t1 = time.time()
        ra_fwd_jobs = {"sub_ra": (sub_ra, 0, 0), "sdbs_ra": (sdbs_ra, 0, 1)}
        ir_fwd_jobs = {"vb_ir": (sub_ir_ufp, 2, 0), "sdbs_ir": (sdbs_ir, 2, 1), "nist_ir": (nist_ir, 2, 1)}
        res_ra1 = list(ex.map(_worker_translate, [(s, "ra", ra_fwd_jobs) for s in range(4)]))
        res_ir1 = list(ex.map(_worker_translate, [(s, "ir", ir_fwd_jobs) for s in range(4)]))
        sub_virt_ir = norm01_np(np.mean([r[1]["sub_ra"] for r in res_ra1], axis=0))
        sdbs_virt_ir = norm01_np(np.mean([r[1]["sdbs_ra"] for r in res_ra1], axis=0))
        vb_virt_ra = norm01_np(np.mean([r[1]["vb_ir"] for r in res_ir1], axis=0))
        sdbs_virt_ra = norm01_np(np.mean([r[1]["sdbs_ir"] for r in res_ir1], axis=0))
        nist_virt_ra = norm01_np(np.mean([r[1]["nist_ir"] for r in res_ir1], axis=0))
        print(f"[Pass 1] Forward 4-seed translations done in {time.time()-t1:.1f}s", flush=True)

        # ---- Pass 2: Backward translations for fixed-point u_FP ----
        t2 = time.time()
        ir_bwd_jobs = {"sub_ra": (sub_virt_ir, 2, 0), "sdbs_ra": (sdbs_virt_ir, 2, 0)}
        ra_bwd_jobs = {"vb_ir": (vb_virt_ra, 0, 0), "sdbs_ir": (sdbs_virt_ra, 0, 0), "nist_ir": (nist_virt_ra, 0, 0)}
        res_bwd_ir = list(ex.map(_worker_translate, [(s, "ir", ir_bwd_jobs) for s in range(4)]))
        res_bwd_ra = list(ex.map(_worker_translate, [(s, "ra", ra_bwd_jobs) for s in range(4)]))
        xc_sub_ra = np.mean([r[1]["sub_ra"] for r in res_bwd_ir], axis=0)
        xc_sdbs_ra = np.mean([r[1]["sdbs_ra"] for r in res_bwd_ir], axis=0)
        xc_vb_ir = np.mean([r[1]["vb_ir"] for r in res_bwd_ra], axis=0)
        xc_sdbs_ir = np.mean([r[1]["sdbs_ir"] for r in res_bwd_ra], axis=0)
        xc_nist_ir = np.mean([r[1]["nist_ir"] for r in res_bwd_ra], axis=0)
        print(f"[Pass 2] Backward 4-seed translations done in {time.time()-t2:.1f}s", flush=True)

        # ---- Pass 3: Re-forward translations -> exact u_FP ----
        t3 = time.time()
        ra_fp_jobs = {"sub_ra": (xc_sub_ra, 0, 0), "sdbs_ra": (xc_sdbs_ra, 0, 0)}
        ir_fp_jobs = {"vb_ir": (xc_vb_ir, 2, 0), "sdbs_ir": (xc_sdbs_ir, 2, 0), "nist_ir": (xc_nist_ir, 2, 0)}
        res_fp_ra = list(ex.map(_worker_translate, [(s, "ra", ra_fp_jobs) for s in range(4)]))
        res_fp_ir = list(ex.map(_worker_translate, [(s, "ir", ir_fp_jobs) for s in range(4)]))

        def mk_ufp(yf_list, pe, tau):
            yf = np.mean(yf_list, axis=0)
            u = np.abs(yf - pe).mean(axis=1)
            g = 1.0 / (1.0 + np.exp(np.clip((u - tau) / (0.15 * tau + 1e-8), -20, 20)))
            return u, g

        ufp_vb_ra, gate_vb_ra = mk_ufp([r[1]["sub_ra"] for r in res_fp_ra], sub_virt_ir, tau_ra)
        ufp_sdbs_ra, gate_sdbs_ra = mk_ufp([r[1]["sdbs_ra"] for r in res_fp_ra], sdbs_virt_ir, tau_ra)
        ufp_vb_ir, gate_vb_ir = mk_ufp([r[1]["vb_ir"] for r in res_fp_ir], vb_virt_ra, tau_ir)
        ufp_sdbs_ir, gate_sdbs_ir = mk_ufp([r[1]["sdbs_ir"] for r in res_fp_ir], sdbs_virt_ra, tau_ir)
        ufp_nist_ir, gate_nist_ir = mk_ufp([r[1]["nist_ir"] for r in res_fp_ir], nist_virt_ra, tau_ir)
        print(f"[Pass 3] Exact 4-seed u_FP done in {time.time()-t3:.1f}s | gates: "
              f"VB-IR={gate_vb_ir.mean():.3f} VB-Ra={gate_vb_ra.mean():.3f} "
              f"SDBS-IR={gate_sdbs_ir.mean():.3f} SDBS-Ra={gate_sdbs_ra.mean():.3f} NIST={gate_nist_ir.mean():.3f}", flush=True)

        # ---- Pass 4: 4-seed Retrievers in parallel ----
        t4 = time.time()
        ret_ra_jobs = {
            "sub_ra_dir": (sub_ra, 0, sub_kek),
            "nist_vir": (nist_virt_ra, 0, nist_kek),
        }
        ret_ir_jobs = {
            "sub_ra_vir": (sub_virt_ir, 0, sub_kek),
            "sub_ir_dir": (sub_ir, 0, sub_kek),
            "nist_dir": (nist_ir, 1, nist_kek),
        }
        res_ret_ra = list(ex.map(_worker_retrieve, [(s, "ra", ret_ra_jobs) for s in range(4)]))
        res_ret_ir = list(ex.map(_worker_retrieve, [(s, "ir", ret_ir_jobs) for s in range(4)]))
        sim_ra_dir = np.mean([r[1]["sub_ra_dir"] for r in res_ret_ra], axis=0)
        sim_nist_vir = np.mean([r[1]["nist_vir"] for r in res_ret_ra], axis=0)
        sim_ra_vir = np.mean([r[1]["sub_ra_vir"] for r in res_ret_ir], axis=0)
        sim_ir_dir = np.mean([r[1]["sub_ir_dir"] for r in res_ret_ir], axis=0)
        sim_nist_dir = np.mean([r[1]["nist_dir"] for r in res_ret_ir], axis=0)
        print(f"[Pass 4] 4-seed retrieval similarity matrices done in {time.time()-t4:.1f}s!", flush=True)

    # ---- Score, stratify crowding, mine hero cases ----
    sd_ra = row_zscore(sim_ra_dir)
    st_ra = row_zscore(sim_ra_vir)
    lam_i_ra = (lam_ra * gate_vb_ra)[:, None]
    sim_ra_gated = (1.0 - lam_i_ra) * sd_ra + lam_i_ra * st_ra

    sd_nist = row_zscore(sim_nist_dir)
    st_nist = row_zscore(sim_nist_vir)
    lam_i_nist = (lam_ir * gate_nist_ir)[:, None]
    sim_nist_gated = (1.0 - lam_i_nist) * sd_nist + lam_i_nist * st_nist

    sub_form_arr = np.array(sub_form)
    def same_formula_ranks(S):
        ranks = np.empty(len(S), dtype=np.int64)
        for i in range(len(S)):
            mask = (sub_form_arr == sub_form_arr[i])
            sc = S[i, mask]
            gt_local = np.where(np.where(mask)[0] == i)[0][0]
            ranks[i] = int((sc > sc[gt_local]).sum() + 1)
        return ranks

    r_ra_dir = same_formula_ranks(sd_ra)
    r_ra_vir = same_formula_ranks(st_ra)
    r_ra_gat = same_formula_ranks(sim_ra_gated)
    r_ir_dir = same_formula_ranks(row_zscore(sim_ir_dir))

    gr_nist_dir = np.array([int((sd_nist[i] > sd_nist[i, i]).sum() + 1) for i in range(len(sd_nist))])
    gr_nist_gat = np.array([int((sim_nist_gated[i] > sim_nist_gated[i, i]).sum() + 1) for i in range(len(sd_nist))])

    print("\n=== Isomer-Crowding Stratification (Same-Formula Top-1 %) ===", flush=True)
    crowding = {}
    for lo, hi, lbl in [(2, 2, "2"), (3, 5, "3–5"), (6, 10, "6–10"), (11, 999, ">10")]:
        m = (sub_fsize >= lo) & (sub_fsize <= hi)
        crowding[lbl] = {
            "n": int(m.sum()),
            "ra_direct": float((r_ra_dir[m] == 1).mean() * 100),
            "ra_virtual": float((r_ra_vir[m] == 1).mean() * 100),
            "ra_gated": float((r_ra_gat[m] == 1).mean() * 100),
            "ir_direct": float((r_ir_dir[m] == 1).mean() * 100),
        }
        c = crowding[lbl]
        print(f"  {lbl:5s} (n={c['n']:3d}) | Ra-Dir={c['ra_direct']:5.1f}% -> Ra-Gated={c['ra_gated']:5.1f}% (Δ={c['ra_gated']-c['ra_direct']:+.1f}%) | VirtIR={c['ra_virtual']:5.1f}% | IR-Dir={c['ir_direct']:5.1f}%", flush=True)

    ks = [1, 2, 3, 5, 10, 20]
    nist_recall = {
        "k": ks,
        "dir": [float((gr_nist_dir <= k).mean() * 100) for k in ks],
        "gated": [float((gr_nist_gat <= k).mean() * 100) for k in ks],
    }
    print(f"\nNIST-481 exact 4-seed check: Direct Top1={nist_recall['dir'][0]:.2f}% (ref 8.73%), Gated Top1={nist_recall['gated'][0]:.2f}% (ref 7.90%)", flush=True)

    # Mine Hero Case 1: Same-formula Raman isomer flip (#2/#3 -> #1!)
    isomer_cases = []
    for i in range(len(sel_pos)):
        if r_ra_dir[i] >= 2 and r_ra_gat[i] == 1 and r_ra_vir[i] == 1 and sub_fsize[i] >= 4:
            mol = Chem.MolFromSmiles(sub_smis[i])
            if mol is None:
                continue
            nh = mol.GetNumHeavyAtoms()
            if not (7 <= nh <= 13):
                continue
            cos_vir = float(np.dot(sub_virt_ir[i], sub_ir[i]) / (np.linalg.norm(sub_virt_ir[i]) * np.linalg.norm(sub_ir[i]) + 1e-8))
            if cos_vir < 0.85:
                continue
            sf_idx = np.where(sub_form_arr == sub_form_arr[i])[0]
            order_gat = sf_idx[np.argsort(-sim_ra_gated[i, sf_idx])]
            order_dir = sf_idx[np.argsort(-sd_ra[i, sf_idx])]
            top3 = []
            for rank_g, j in enumerate(order_gat[:3], 1):
                rank_d = int(np.where(order_dir == j)[0][0] + 1)
                top3.append({
                    "sub_idx": int(j),
                    "smiles": sub_smis[j],
                    "is_true": bool(j == i),
                    "rank_direct": rank_d,
                    "rank_gated": rank_g,
                    "cos_direct": float(sim_ra_dir[i, j]),
                    "cos_virtual": float(sim_ra_vir[i, j]),
                    "z_direct": float(sd_ra[i, j]),
                    "z_virtual": float(st_ra[i, j]),
                    "z_gated": float(sim_ra_gated[i, j]),
                })
            gap_gat = top3[0]["z_gated"] - top3[1]["z_gated"]
            isomer_cases.append({
                "sub_idx": int(i),
                "vibench_row": int(sub_rows[i]),
                "formula": sub_form[i],
                "n_isomers": int(sub_fsize[i]),
                "smiles": sub_smis[i],
                "n_heavy": int(nh),
                "cos_vir_ir": cos_vir,
                "rank_direct": int(r_ra_dir[i]),
                "rank_gated": int(r_ra_gat[i]),
                "gap_gated": float(gap_gat),
                "gate_w": float(gate_vb_ra[i]),
                "top3": top3,
            })

    isomer_cases.sort(key=lambda c: (c["rank_direct"] >= 2, c["cos_vir_ir"] * 2.0 + c["gap_gated"] + 0.08 * min(c["n_isomers"], 15)), reverse=True)
    print(f"\nFound {len(isomer_cases)} high-fidelity Raman isomer flip cases! Top 8:", flush=True)
    for k, c in enumerate(isomer_cases[:8]):
        print(f"  [{k}] {c['formula']} (n_iso={c['n_isomers']:2d}) | Dir #{c['rank_direct']} -> Gated #1 | cos_vIR={c['cos_vir_ir']:.3f} | gap={c['gap_gated']:.2f} | {c['smiles']}", flush=True)
        for cand in c["top3"]:
            mark = "TRUE" if cand["is_true"] else "    "
            print(f"       #{cand['rank_gated']} (Dir #{cand['rank_direct']}) [{mark}] cosD={cand['cos_direct']:.3f} cosV={cand['cos_virtual']:.3f} zD={cand['z_direct']:.2f} zG={cand['z_gated']:.2f} | {cand['smiles']}", flush=True)

    # Mine Hero Case 2: Zero-Shot Real Wet-Lab NIST-481 Rank #1!
    nist_cases = []
    for i in range(len(nist_smis)):
        if gr_nist_gat[i] == 1 and gr_nist_dir[i] == 1:
            mol = Chem.MolFromSmiles(nist_smis[i])
            if mol is None:
                continue
            nh = mol.GetNumHeavyAtoms()
            if not (7 <= nh <= 14):
                continue
            order_g = np.argsort(-sim_nist_gated[i])
            top3 = []
            for rk, j in enumerate(order_g[:3], 1):
                top3.append({
                    "nist_idx": int(j),
                    "record_id": str(nist_rec[j]),
                    "smiles": nist_smis[j],
                    "formula": nist_form[j],
                    "is_true": bool(j == i),
                    "rank": rk,
                    "cos_direct": float(sim_nist_dir[i, j]),
                    "z_gated": float(sim_nist_gated[i, j]),
                })
            margin = top3[0]["cos_direct"] - top3[1]["cos_direct"]
            nist_cases.append({
                "nist_idx": int(i),
                "record_id": str(nist_rec[i]),
                "formula": nist_form[i],
                "smiles": nist_smis[i],
                "n_heavy": int(nh),
                "margin_cos": float(margin),
                "gate_w": float(gate_nist_ir[i]),
                "top3": top3,
            })

    nist_cases.sort(key=lambda c: c["margin_cos"], reverse=True)
    print(f"\nFound {len(nist_cases)} NIST-481 Rank #1 zero-shot lab cases! Top 8:", flush=True)
    for k, c in enumerate(nist_cases[:8]):
        print(f"  [{k}] {c['record_id']} {c['formula']} | cos1={c['top3'][0]['cos_direct']:.3f} vs cos2={c['top3'][1]['cos_direct']:.3f} (Δ={c['margin_cos']:.3f}) | g={c['gate_w']:.2f} | {c['smiles']}", flush=True)
        for cand in c["top3"]:
            mark = "TRUE" if cand["is_true"] else "    "
            print(f"       #{cand['rank']} [{mark}] {cand['formula']:10s} cos={cand['cos_direct']:.3f} | {cand['smiles']}", flush=True)

    out_json = {
        "crowding": crowding,
        "nist_recall": nist_recall,
        "tau_ir": tau_ir,
        "tau_ra": tau_ra,
        "lam_ir": lam_ir,
        "lam_ra": lam_ra,
        "top_isomer_cases": isomer_cases[:12],
        "top_nist_cases": nist_cases[:12],
    }
    (V3 / "analysis/fig5_retrieval_cases.json").write_text(json.dumps(out_json, indent=2))

    iso_idxs = [c["sub_idx"] for c in isomer_cases[:12]]
    nist_idxs = [c["nist_idx"] for c in nist_cases[:12]]
    np.savez_compressed(
        V3 / "analysis/fig5_retrieval_cache.npz",
        ufp_vb_ir=ufp_vb_ir, gate_vb_ir=gate_vb_ir,
        ufp_vb_ra=ufp_vb_ra, gate_vb_ra=gate_vb_ra,
        ufp_sdbs_ir=ufp_sdbs_ir, gate_sdbs_ir=gate_sdbs_ir,
        ufp_sdbs_ra=ufp_sdbs_ra, gate_sdbs_ra=gate_sdbs_ra,
        ufp_nist_ir=ufp_nist_ir, gate_nist_ir=gate_nist_ir,
        iso_idxs=np.array(iso_idxs, dtype=np.int64),
        iso_ra_spec=sub_ra[iso_idxs] if iso_idxs else np.zeros((0, 1024)),
        iso_vir_ir_spec=sub_virt_ir[iso_idxs] if iso_idxs else np.zeros((0, 1024)),
        iso_true_ir_spec=sub_ir[iso_idxs] if iso_idxs else np.zeros((0, 1024)),
        nist_idxs=np.array(nist_idxs, dtype=np.int64),
        nist_exp_ir_spec=nist_ir[nist_idxs] if nist_idxs else np.zeros((0, 1024)),
        nist_vir_ra_spec=nist_virt_ra[nist_idxs] if nist_idxs else np.zeros((0, 1024)),
    )
    print(f"\n[DONE] Saved fig5_retrieval_cache.npz & fig5_retrieval_cases.json in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    run_build()
