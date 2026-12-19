"""Exact Multi-Seed Ensemble, Isomer Crowding, Zero-Shot Real-Lab & Hero Case Evaluation
for BOTH Matched-Recipe Retrieval Baselines:
  1. Vib2Mol+ (Matched, 4-seed IR + 4-seed Raman, 82.84M params, identical retrieve_v3.py recipe)
  2. VibraCLIP + PA (Matched, 2-seed IR + 2-seed Raman, fixed CLIP temp + PhysAug + EMA)

Outputs:
  V3/analysis/MATCHED_RETRIEVAL_BASELINES_V3.json
"""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from torch.nn import functional as F
from transformers import AutoTokenizer

V3_CODE = Path(__file__).resolve().parent
V3_CAMP = V3_CODE.parent
ROOT = V3_CAMP.parent.parent
V2_CAMP = ROOT / "campaigns/vibratrans_v2_experimental_20261210"
UPGRADE_DIR = ROOT / "campaigns/vibratrans_upgrade_20261030"
sys.path.insert(0, str(V3_CODE))
sys.path.insert(0, str(V2_CAMP / "code"))
sys.path.insert(0, str(UPGRADE_DIR / "vib2mol"))

from metrics_v2 import norm01_np
from retrieve_v2 import canonical_kekule_and_formula
from run_matched_vib2mol_v3 import MatchedVib2MolRetriever
from run_vibraclip_fixed_v3 import MatchedVibraCLIPRetriever


@torch.no_grad()
def encode_spec_all(model, x_np: np.ndarray, domain_id: int, device: str, bs: int = 256):
    zs = []
    for st in range(0, len(x_np), bs):
        xb = torch.from_numpy(x_np[st:st + bs]).to(device)
        dom = torch.full((len(xb),), domain_id, dtype=torch.long, device=device)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            z = model.encode_spectrum(xb, dom)["proj_output"]
        zs.append(F.normalize(z.float(), dim=-1).cpu())
    return torch.cat(zs, dim=0)


@torch.no_grad()
def encode_mol_all(model, tokenizer, kek_list: list, device: str, bs: int = 256):
    zs = []
    for st in range(0, len(kek_list), bs):
        sub = kek_list[st:st + bs]
        tok = tokenizer(sub, padding=True, truncation=True, max_length=256, return_tensors="pt")
        tok = {k: v.to(device) for k, v in tok.items()}
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            z = model.encode_molecule(tok)["proj_output"]
        zs.append(F.normalize(z.float(), dim=-1).cpu())
    return torch.cat(zs, dim=0)


def metrics_from_sim(sim: np.ndarray, q_forms: list, g_forms: list, gt_idx: np.ndarray):
    """Exact same metric definition as retrieve_v2.evaluate_gallery + isomer crowding buckets!"""
    n = len(gt_idx)
    gt_scores = sim[np.arange(n), gt_idx]
    # Strict rank (1-based)
    ranks = (sim > gt_scores[:, None]).sum(axis=1) + 1
    out = {
        "all": {
            "n": int(n),
            "top1": float(np.mean(ranks == 1)),
            "top5": float(np.mean(ranks <= 5)),
            "top10": float(np.mean(ranks <= 10)),
            "mrr": float(np.mean(1.0 / ranks)),
        }
    }

    # Same-formula isomer ranking
    f2idx = defaultdict(list)
    for gi, f in enumerate(g_forms):
        f2idx[f].append(gi)

    sf_ranks = []
    bucket_hits = {"2": [], "3–5": [], "6–10": [], ">10": []}
    all_sf_ranks = np.zeros(n, dtype=np.int64)
    for qi in range(n):
        cands = f2idx[q_forms[qi]]
        m_c = len(cands)
        c_scores = sim[qi, cands]
        gt_s = gt_scores[qi]
        r_sf = int((c_scores > gt_s).sum()) + 1
        all_sf_ranks[qi] = r_sf
        if m_c >= 2:
            sf_ranks.append(r_sf)
            hit = 1.0 if r_sf == 1 else 0.0
            if m_c == 2:
                bucket_hits["2"].append(hit)
            elif m_c <= 5:
                bucket_hits["3–5"].append(hit)
            elif m_c <= 10:
                bucket_hits["6–10"].append(hit)
            else:
                bucket_hits[">10"].append(hit)

    if sf_ranks:
        sfr = np.array(sf_ranks, dtype=np.float64)
        out["same_formula"] = {
            "n": int(len(sfr)),
            "top1": float(np.mean(sfr == 1)),
            "top5": float(np.mean(sfr <= 5)),
            "top10": float(np.mean(sfr <= 10)),
            "mrr": float(np.mean(1.0 / sfr)),
        }
    out["crowding"] = {k: (float(np.mean(v) * 100.0) if v else None) for k, v in bucket_hits.items()}
    return out, ranks, all_sf_ranks


def eval_family(name: str, builder_fn, ckpt_paths: list, source: str, datasets: dict, tokenizer, device: str):
    sims_by_task = {tk: [] for tk in datasets}
    per_seed_metrics = {tk: [] for tk in datasets}

    for si, cp in enumerate(ckpt_paths):
        t0 = time.time()
        model = builder_fn(device)
        st = torch.load(cp, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        model.eval()
        print(f"  [{name} {source} s{si}] loaded {cp.name}", flush=True)

        # Cache unique molecule galleries by gallery key
        mol_emb_cache = {}
        for tk, ds in datasets.items():
            gk = ds["gallery_key"]
            if gk not in mol_emb_cache:
                mol_emb_cache[gk] = encode_mol_all(model, tokenizer, ds["g_kek"], device)
            z_s = encode_spec_all(model, ds["x"], ds["domain_id"], device)
            z_m = mol_emb_cache[gk]
            sim = (z_s @ z_m.T).numpy().astype(np.float32)
            sims_by_task[tk].append(sim)
            met, _, _ = metrics_from_sim(sim, ds["q_form"], ds["g_form"], ds["gt_idx"])
            per_seed_metrics[tk].append(met)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
        print(f"    done s{si} in {time.time()-t0:.1f}s", flush=True)

    res = {"n_seeds": len(ckpt_paths), "tasks": {}}
    ens_ranks_out = {}
    for tk, ds in datasets.items():
        ens_sim = np.mean(sims_by_task[tk], axis=0)
        ens_met, ranks, sf_ranks = metrics_from_sim(ens_sim, ds["q_form"], ds["g_form"], ds["gt_idx"])
        t1s = [m["all"]["top1"] for m in per_seed_metrics[tk]]
        mrrs = [m["all"]["mrr"] for m in per_seed_metrics[tk]]
        isos = [m["same_formula"]["top1"] for m in per_seed_metrics[tk] if "same_formula" in m]
        res["tasks"][tk] = {
            "single_mean": {
                "top1": float(np.mean(t1s)), "top1_sd": float(np.std(t1s)),
                "mrr": float(np.mean(mrrs)), "mrr_sd": float(np.std(mrrs)),
                "iso_top1": float(np.mean(isos)) if isos else None,
            },
            "per_seed": per_seed_metrics[tk],
            "ensemble": ens_met,
        }
        ens_ranks_out[tk] = (ranks, sf_ranks)
    return res, ens_ranks_out


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(str(UPGRADE_DIR / "vib2mol/models/MolTokenizer"), local_files_only=True)

    vb_dir = ROOT / "campaigns/spectraflow_20261003_remaining/derived/vibench_full"
    mol_df = pd.read_csv(UPGRADE_DIR / "data/retrieval_molecules.csv", keep_default_na=False).set_index("row")
    sp = np.load(UPGRADE_DIR / "data/retrieval_split.npz")
    te = sp["test"]

    te_smis = [mol_df.loc[int(r), "canonical_smiles"] for r in te]
    te_kek, te_form = canonical_kekule_and_formula(te_smis)
    te_kek, te_form = list(te_kek), list(te_form)

    ds_s = V2_CAMP / "data/sdbs_strict"
    s_df = pd.read_csv(ds_s / "molecules_all.csv", keep_default_na=False)
    sp_s = np.load(ds_s / "splits.npz")
    s54_idx, s178_idx = sp_s["test"], sp_s["all_strict"]
    s54_kek, s54_form = canonical_kekule_and_formula(s_df.iloc[s54_idx]["canonical_smiles"].tolist())
    s178_kek, s178_form = canonical_kekule_and_formula(s_df.iloc[s178_idx]["canonical_smiles"].tolist())

    dn = V2_CAMP / "data/nist_exp_ir"
    eir = norm01_np(np.load(dn / "exp_ir.npy"))
    ndf = pd.read_csv(dn / "molecules.csv", keep_default_na=False)
    u_idx = np.load(dn / "splits.npz")["unseen_test"]
    n_smis = ndf.iloc[u_idx]["canonical_smiles"].tolist()
    n_kek, n_form = canonical_kekule_and_formula(n_smis)
    n_kek, n_form = list(n_kek), list(n_form)

    seen = set(te_kek)
    g8_k, g8_f = list(te_kek), list(te_form)
    k2i = {k: i for i, k in enumerate(g8_k)}
    for k, f in zip(n_kek, n_form):
        if k not in seen:
            seen.add(k); k2i[k] = len(g8_k); g8_k.append(k); g8_f.append(f)
    n8_gt = np.array([k2i[k] for k in n_kek], dtype=np.int64)

    # Load existing Figure 5 hero cases to record exact matched-recipe Vib2Mol+ ranks!
    c5 = json.loads((V3_CAMP / "analysis/fig5_retrieval_cases.json").read_text())
    te_smi_to_i = {s: i for i, s in enumerate(te_smis)}
    te_kek_to_i = {k: i for i, k in enumerate(te_kek)}
    n_smi_to_i = {s: i for i, s in enumerate(n_smis)}
    n_kek_to_i = {k: i for i, k in enumerate(n_kek)}

    out = {"vib2mol_matched": {}, "vibraclip_matched": {}, "hero_ranks": {"isomer_cases": {}, "nist_cases": {}}}

    for source in ["ir", "raman"]:
        x_te = norm01_np(np.load(vb_dir / f"{source}.npy"))[te]
        s_arr = norm01_np(np.load(ds_s / ("ir_all.npy" if source == "ir" else "raman_all.npy")))
        datasets = {
            "vibench_test_8085": {
                "x": x_te, "domain_id": 0, "gallery_key": "vb_te",
                "q_form": te_form, "g_kek": te_kek, "g_form": te_form, "gt_idx": np.arange(len(te)),
            },
            "sdbs_54_dom1": {
                "x": s_arr[s54_idx], "domain_id": 1, "gallery_key": "s54",
                "q_form": list(s54_form), "g_kek": list(s54_kek), "g_form": list(s54_form), "gt_idx": np.arange(len(s54_idx)),
            },
            "sdbs_178_dom1": {
                "x": s_arr[s178_idx], "domain_id": 1, "gallery_key": "s178",
                "q_form": list(s178_form), "g_kek": list(s178_kek), "g_form": list(s178_form), "gt_idx": np.arange(len(s178_idx)),
            },
        }
        if source == "ir":
            datasets["nist_481_dom1"] = {
                "x": eir[u_idx], "domain_id": 1, "gallery_key": "n481",
                "q_form": n_form, "g_kek": n_kek, "g_form": n_form, "gt_idx": np.arange(len(u_idx)),
            }
            datasets["nist_in_8195_dom1"] = {
                "x": eir[u_idx], "domain_id": 1, "gallery_key": "n8195",
                "q_form": n_form, "g_kek": g8_k, "g_form": g8_f, "gt_idx": n8_gt,
            }

        print(f"\n=== Evaluating Vib2Mol+ Matched ({source}, 4 seeds) ===", flush=True)
        v2m_ckpts = [V3_CAMP / f"runs/pub_vib2mol_matched_{source}_s{s}/best.pt" for s in range(4)]
        v2m_res, v2m_rks = eval_family("Vib2Mol+", MatchedVib2MolRetriever, v2m_ckpts, source, datasets, tokenizer, device)
        out["vib2mol_matched"][source] = v2m_res

        if source == "raman":
            r_all, r_sf = v2m_rks["vibench_test_8085"]
            for ci, ic in enumerate(c5["top_isomer_cases"]):
                sm = ic["smiles"]
                qi = te_smi_to_i.get(sm)
                if qi is None:
                    k = canonical_kekule_and_formula([sm])[0][0]
                    qi = te_kek_to_i.get(k)
                if qi is not None:
                    out["hero_ranks"]["isomer_cases"][str(ci)] = {
                        "smiles": sm, "formula": ic["formula"], "n_isomers": ic["n_isomers"],
                        "vibrafm_direct_sf_rank": ic["rank_direct"],
                        "v2m_matched_ens_all_rank": int(r_all[qi]),
                        "v2m_matched_ens_sf_rank": int(r_sf[qi]),
                    }
        if source == "ir":
            r_all, r_sf = v2m_rks["nist_481_dom1"]
            for ci, nc in enumerate(c5["top_nist_cases"]):
                sm = nc["smiles"]
                qi = n_smi_to_i.get(sm)
                if qi is None:
                    k = canonical_kekule_and_formula([sm])[0][0]
                    qi = n_kek_to_i.get(k)
                if qi is not None:
                    out["hero_ranks"]["nist_cases"][str(ci)] = {
                        "smiles": sm, "formula": nc["formula"],
                        "v2m_matched_ens_rank": int(r_all[qi]),
                        "v2m_matched_ens_sf_rank": int(r_sf[qi]),
                    }

        print(f"\n=== Evaluating VibraCLIP+PA Matched ({source}, 2 seeds) ===", flush=True)
        vc_ckpts = [V3_CAMP / f"runs/pub_vibraclip_matched_{source}_s{s}/best.pt" for s in range(2)]
        vc_res, _ = eval_family("VibraCLIP+PA", MatchedVibraCLIPRetriever, vc_ckpts, source, datasets, tokenizer, device)
        out["vibraclip_matched"][source] = vc_res

    out["seconds"] = time.time() - t0
    out_p = V3_CAMP / "analysis/MATCHED_RETRIEVAL_BASELINES_V3.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\n[DONE] Saved {out_p} in {out['seconds']:.1f}s", flush=True)

    # Print crisp executive summary table!
    for fam in ["vib2mol_matched", "vibraclip_matched"]:
        print(f"\n===== {fam.upper()} =====")
        for src in ["ir", "raman"]:
            for tk, tv in out[fam][src]["tasks"].items():
                sm = tv["single_mean"]
                em = tv["ensemble"]
                iso_e = em.get("same_formula", {}).get("top1", 0) * 100
                print(f"  {src:5s} {tk:18s} | 1-seed={sm['top1']*100:5.2f}±{sm['top1_sd']*100:4.2f}% | Ens Top1={em['all']['top1']*100:5.2f}% MRR={em['all']['mrr']*100:5.2f}% Iso={iso_e:5.2f}% | crd={em['crowding']}")


if __name__ == "__main__":
    main()
