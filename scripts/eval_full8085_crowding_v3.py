"""Exact Full ViBench-8085 (n=8,085) Apples-to-Apples Crowding & Hero Isomer Audit
across ALL 4 Retrieval Models (100% identical gallery & formula buckets):
  - VibraFM 4-seed Direct & Gated Dual-View (IR & Raman)
  - Vib2Mol+ Matched 4-seed Ensemble (IR & Raman)
  - VibraCLIP + PA Matched 2-seed Ensemble (IR & Raman)

Computes BOTH:
  1. Full-8,085 Top-1 (%) stratified by isomer crowding (1, 2, 3-5, 6-10, >10)
  2. Same-Formula Isomer Top-1 (%) stratified by crowding (2, 3-5, 6-10, >10)
  3. Hard diverse constitutional isomer hero cases (Direct Ra >= #2, Vib2Mol+ Matched Ens >= #3, VibraFM Dual = #1!)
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

from eval_v3_master_nmi import predict_dataset
from metrics_v2 import norm01_np
from probe_dualview_retrieval import row_zscore
from retrieve_v2 import canonical_kekule_and_formula
from retrieve_v3 import VibraTransV3Retriever, load_v3_checkpoint
from run_matched_vib2mol_v3 import MatchedVib2MolRetriever
from run_vibraclip_fixed_v3 import MatchedVibraCLIPRetriever


@torch.no_grad()
def enc_spec(model, x_np, dom_id, device, bs=256):
    zs = []
    for st in range(0, len(x_np), bs):
        xb = torch.from_numpy(x_np[st:st + bs]).to(device)
        dom = torch.full((len(xb),), dom_id, dtype=torch.long, device=device)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            z = model.encode_spectrum(xb, dom)["proj_output"]
        zs.append(F.normalize(z.float(), dim=-1).cpu())
    return torch.cat(zs, dim=0)


@torch.no_grad()
def enc_mol(model, tok, keks, device, bs=256):
    zs = []
    for st in range(0, len(keks), bs):
        t = tok(keks[st:st + bs], padding=True, truncation=True, max_length=256, return_tensors="pt")
        t = {k: v.to(device) for k, v in t.items()}
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            z = model.encode_molecule(t)["proj_output"]
        zs.append(F.normalize(z.float(), dim=-1).cpu())
    return torch.cat(zs, dim=0)


def compute_ranks_and_crowding(sim, te_form):
    n = len(te_form)
    gt = np.diag(sim)
    r_all = (sim > gt[:, None]).sum(axis=1) + 1
    f2i = defaultdict(list)
    for i, f in enumerate(te_form):
        f2i[f].append(i)
    r_sf = np.zeros(n, dtype=np.int64)
    fsize = np.zeros(n, dtype=np.int64)
    for i, f in enumerate(te_form):
        cands = f2i[f]
        fsize[i] = len(cands)
        r_sf[i] = int((sim[i, cands] > gt[i]).sum()) + 1

    all_crd, sf_crd = {}, {}
    for lo, hi, lbl in [(1, 1, "1"), (2, 2, "2"), (3, 5, "3–5"), (6, 10, "6–10"), (11, 999, ">10")]:
        m = (fsize >= lo) & (fsize <= hi)
        all_crd[lbl] = {"n": int(m.sum()), "top1": float((r_all[m] == 1).mean() * 100.0)}
        if lo >= 2:
            sf_crd[lbl] = {"n": int(m.sum()), "top1": float((r_sf[m] == 1).mean() * 100.0)}
    return {
        "overall_top1": float((r_all == 1).mean() * 100.0),
        "overall_mrr": float((1.0 / r_all).mean() * 100.0),
        "iso_top1": float((r_sf[fsize >= 2] == 1).mean() * 100.0),
        "all_crowding": all_crd,
        "sf_crowding": sf_crd,
    }, r_all, r_sf, fsize


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(str(UPGRADE_DIR / "vib2mol/models/MolTokenizer"), local_files_only=True)
    master = json.loads((V3_CAMP / "analysis/MASTER_RESULTS_V3.json").read_text())
    tau_ir = float(master["retrieval_v3"]["ir"]["tau_95_fp"])
    tau_ra = float(master["retrieval_v3"]["raman"]["tau_95_fp"])
    lam_ir = float(master["retrieval_v3"]["ir"]["val_lam"])
    lam_ra = float(master["retrieval_v3"]["raman"]["val_lam"])

    vb_dir = ROOT / "campaigns/spectraflow_20261003_remaining/derived/vibench_full"
    ir_all = norm01_np(np.load(vb_dir / "ir.npy"))
    ra_all = norm01_np(np.load(vb_dir / "raman.npy"))
    mol_df = pd.read_csv(UPGRADE_DIR / "data/retrieval_molecules.csv", keep_default_na=False).set_index("row")
    te = np.load(UPGRADE_DIR / "data/retrieval_split.npz")["test"]
    te_smis = mol_df.loc[te, "canonical_smiles"].tolist()
    te_kek, te_form = canonical_kekule_and_formula(te_smis)
    te_kek, te_form = list(te_kek), list(te_form)
    x_ir, x_ra = ir_all[te], ra_all[te]

    # 1. Translate all 8,085 IR->VirtRa & Ra->VirtIR + exact u_FP using 4-seed translators
    print("[1/4] Translating 8,085 IR & Raman + u_FP on GPU...", flush=True)
    virt_ra_list, virt_ir_list, ufp_ir_list, ufp_ra_list = [], [], [], []
    for s in range(4):
        m_ir, _ = load_v3_checkpoint(str(V3_CAMP / f"runs/vt3_vb_phys_ir_s{s}/best.pt"), device)
        m_ra, _ = load_v3_checkpoint(str(V3_CAMP / f"runs/vt3_vb_phys_ra_s{s}/best.pt"), device)
        yhat_ra = predict_dataset(m_ir, x_ir, target_mode=2, domain_id=0, device=device, batch_size=256)
        xhat_ir = predict_dataset(m_ra, yhat_ra, target_mode=0, domain_id=0, device=device, batch_size=256)
        yhat_ra2 = predict_dataset(m_ir, xhat_ir, target_mode=2, domain_id=0, device=device, batch_size=256)
        ufp_ir_list.append(np.abs(yhat_ra2 - yhat_ra).mean(axis=1))
        virt_ra_list.append(yhat_ra)

        yhat_ir = predict_dataset(m_ra, x_ra, target_mode=0, domain_id=0, device=device, batch_size=256)
        xhat_ra = predict_dataset(m_ir, yhat_ir, target_mode=2, domain_id=0, device=device, batch_size=256)
        yhat_ir2 = predict_dataset(m_ra, xhat_ra, target_mode=0, domain_id=0, device=device, batch_size=256)
        ufp_ra_list.append(np.abs(yhat_ir2 - yhat_ir).mean(axis=1))
        virt_ir_list.append(yhat_ir)
        del m_ir, m_ra; torch.cuda.empty_cache()

    virt_ra = np.mean(virt_ra_list, axis=0)
    virt_ir = np.mean(virt_ir_list, axis=0)
    ufp_ir = np.mean(ufp_ir_list, axis=0)
    ufp_ra = np.mean(ufp_ra_list, axis=0)
    gate_ir = 1.0 / (1.0 + np.exp((ufp_ir - tau_ir) / (0.25 * tau_ir)))
    gate_ra = 1.0 / (1.0 + np.exp((ufp_ra - tau_ra) / (0.25 * tau_ra)))

    # 2. VibraFM 4-seed Direct & Gated Dual-View sims on ALL 8,085 molecules
    print("[2/4] Encoding VibraFM 4-seed IR & Raman retrievers...", flush=True)
    sim_vfm_ir_dir, sim_vfm_ra_vir = [], []
    for s in range(4):
        bb, _ = load_v3_checkpoint(str(V3_CAMP / f"runs/vt3_vb_phys_ir_s{s}/best.pt"), device)
        ret = VibraTransV3Retriever(bb, target_mode=2, device=device)
        ret.load_state_dict(torch.load(V3_CAMP / f"runs/vt3_ret_ir_s{s}/best.pt", map_location=device, weights_only=False)["model"])
        ret.eval()
        zm = enc_mol(ret, tok, te_kek, device)
        sim_vfm_ir_dir.append((enc_spec(ret, x_ir, 0, device) @ zm.T).numpy().astype(np.float32))
        sim_vfm_ra_vir.append((enc_spec(ret, virt_ir, 0, device) @ zm.T).numpy().astype(np.float32))
        del ret, bb; torch.cuda.empty_cache()

    sim_vfm_ra_dir, sim_vfm_ir_vir = [], []
    for s in range(4):
        bb, _ = load_v3_checkpoint(str(V3_CAMP / f"runs/vt3_vb_phys_ra_s{s}/best.pt"), device)
        ret = VibraTransV3Retriever(bb, target_mode=0, device=device)
        ret.load_state_dict(torch.load(V3_CAMP / f"runs/vt3_ret_ra_s{s}/best.pt", map_location=device, weights_only=False)["model"])
        ret.eval()
        zm = enc_mol(ret, tok, te_kek, device)
        sim_vfm_ra_dir.append((enc_spec(ret, x_ra, 0, device) @ zm.T).numpy().astype(np.float32))
        sim_vfm_ir_vir.append((enc_spec(ret, virt_ra, 0, device) @ zm.T).numpy().astype(np.float32))
        del ret, bb; torch.cuda.empty_cache()

    s_ir_dir = np.mean(sim_vfm_ir_dir, axis=0)
    s_ir_vir = np.mean(sim_vfm_ir_vir, axis=0)
    s_ir_dual = (1.0 - (lam_ir * gate_ir)[:, None]) * row_zscore(s_ir_dir) + (lam_ir * gate_ir)[:, None] * row_zscore(s_ir_vir)

    s_ra_dir = np.mean(sim_vfm_ra_dir, axis=0)
    s_ra_vir = np.mean(sim_vfm_ra_vir, axis=0)
    s_ra_dual = (1.0 - (lam_ra * gate_ra)[:, None]) * row_zscore(s_ra_dir) + (lam_ra * gate_ra)[:, None] * row_zscore(s_ra_vir)

    # 3. Matched Vib2Mol+ 4-seed Ensemble sims on ALL 8,085
    print("[3/4] Encoding Matched Vib2Mol+ 4-seed IR & Raman...", flush=True)
    v2m_sims = {}
    for src, x_q in [("ir", x_ir), ("raman", x_ra)]:
        ss = []
        for s in range(4):
            m = MatchedVib2MolRetriever(device)
            m.load_state_dict(torch.load(V3_CAMP / f"runs/pub_vib2mol_matched_{src}_s{s}/best.pt", map_location=device, weights_only=False)["model"])
            m.eval()
            zm = enc_mol(m, tok, te_kek, device)
            ss.append((enc_spec(m, x_q, 0, device) @ zm.T).numpy().astype(np.float32))
            del m; torch.cuda.empty_cache()
        v2m_sims[src] = np.mean(ss, axis=0)

    # 4. Matched VibraCLIP+PA 2-seed Ensemble sims on ALL 8,085
    print("[4/4] Encoding Matched VibraCLIP+PA 2-seed IR & Raman...", flush=True)
    vc_sims = {}
    for src, x_q in [("ir", x_ir), ("raman", x_ra)]:
        ss = []
        for s in range(2):
            m = MatchedVibraCLIPRetriever(device)
            m.load_state_dict(torch.load(V3_CAMP / f"runs/pub_vibraclip_matched_{src}_s{s}/best.pt", map_location=device, weights_only=False)["model"])
            m.eval()
            zm = enc_mol(m, tok, te_kek, device)
            ss.append((enc_spec(m, x_q, 0, device) @ zm.T).numpy().astype(np.float32))
            del m; torch.cuda.empty_cache()
        vc_sims[src] = np.mean(ss, axis=0)

    res = {}
    ranks_store = {}
    for name, sim in [
        ("vibrafm_ir_direct", s_ir_dir),
        ("vibrafm_ir_dual", s_ir_dual),
        ("vibrafm_ra_direct", s_ra_dir),
        ("vibrafm_ra_dual", s_ra_dual),
        ("vib2mol_matched_ir", v2m_sims["ir"]),
        ("vib2mol_matched_ra", v2m_sims["raman"]),
        ("vibraclip_matched_ir", vc_sims["ir"]),
        ("vibraclip_matched_ra", vc_sims["raman"]),
    ]:
        met, r_all, r_sf, fsize = compute_ranks_and_crowding(sim, te_form)
        res[name] = met
        ranks_store[name] = (r_all, r_sf)
        print(f"  {name:22s}: Top1={met['overall_top1']:5.2f}% Iso={met['iso_top1']:5.2f}% | AllCrd={ {k: round(v['top1'],1) for k,v in met['all_crowding'].items()} } | SfCrd={ {k: round(v['top1'],1) for k,v in met['sf_crowding'].items()} }", flush=True)

    # Mine diverse hard constitutional isomer hero cases (Direct Ra >= 2, Vib2Mol+ Matched Ra >= 3, VibraFM Dual == 1, clean carbonyl/ether/OH!)
    _, r_dir_sf = ranks_store["vibrafm_ra_direct"]
    _, r_dua_sf = ranks_store["vibrafm_ra_dual"]
    r_v2m_all, r_v2m_sf = ranks_store["vib2mol_matched_ra"]
    hero_cands = []
    for i in range(len(te)):
        if r_dua_sf[i] == 1 and r_dir_sf[i] >= 2 and r_v2m_sf[i] >= 3 and fsize[i] >= 20:
            mol = Chem.MolFromSmiles(te_smis[i])
            if mol is None or mol.GetNumHeavyAtoms() > 12:
                continue
            has_co = mol.HasSubstructMatch(Chem.MolFromSmarts("[#6]=[#8]"))
            has_eth = mol.HasSubstructMatch(Chem.MolFromSmarts("[#6]-[#8]-[#6]"))
            has_oh = mol.HasSubstructMatch(Chem.MolFromSmarts("[OX2H]"))
            hero_cands.append({
                "te_idx": int(i),
                "smiles": te_smis[i],
                "formula": te_form[i],
                "n_isomers": int(fsize[i]),
                "rank_direct_sf": int(r_dir_sf[i]),
                "rank_v2m_matched_sf": int(r_v2m_sf[i]),
                "rank_v2m_matched_all": int(r_v2m_all[i]),
                "cos_virtual": float(s_ra_vir[i, i]),
                "has_co": bool(has_co), "has_eth": bool(has_eth), "has_oh": bool(has_oh),
            })
    hero_cands.sort(key=lambda x: (-min(x["rank_v2m_matched_sf"], 10), -x["rank_direct_sf"], -x["cos_virtual"]))
    # Save spectra of top 15 hero candidates for instant Figure 5 rendering!
    top15 = hero_cands[:15]
    top15_ra = np.stack([x_ra[c["te_idx"]] for c in top15], axis=0)
    top15_vir = np.stack([virt_ir[c["te_idx"]] for c in top15], axis=0)
    np.savez(V3_CAMP / "analysis/fig5_matched_hero_iso_specs.npz", ra=top15_ra, vir_ir=top15_vir)

    out_p = V3_CAMP / "analysis/FULL8085_CROWDING_ALL_MODELS.json"
    out_p.write_text(json.dumps({"models": res, "hero_isomers_top15": top15, "seconds": time.time() - t0}, indent=2))
    print(f"\n[DONE] Saved {out_p} in {time.time()-t0:.1f}s ({len(hero_cands)} qualifying hard isomers found!)", flush=True)
    for idx, c in enumerate(top15[:10]):
        print(f"  [{idx}] {c['formula']:10s} ({c['n_isomers']:3d} iso) Dir=#{c['rank_direct_sf']} V2M+=#{c['rank_v2m_matched_sf']} (all #{c['rank_v2m_matched_all']}) vIR={c['cos_virtual']:.2f} CO={c['has_co']} ETH={c['has_eth']} OH={c['has_oh']} | {c['smiles']}")


if __name__ == "__main__":
    main()
