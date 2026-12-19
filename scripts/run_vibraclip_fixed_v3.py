"""Fixed-Temperature Matched VibraCLIP + PhysAug Baseline (`PUBLIC_VIBRACLIP_MATCHED_{IR,RA}.json`).

Fixes the random `logit_scale = exp(U(0,1))` initialization artifact in the earlier VibraCLIP run
(which caused seed 0 = 16.4% vs seed 1 = 33.8% variance) by initializing `logit_scale = ln(1/0.07)`
and adding the exact same `0.35 * loss_phys` multi-view PhysAug contrastive loss + EMA (`0.997`),
keeping the ResNet1D spectral encoder strictly single-modality CLIP (80 epochs, 2 seeds per modality).
"""
import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from torch import nn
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
from models import build_model as build_vib2mol
from physics_aug import apply_phys_aug_gpu
from retrieve_v2 import canonical_kekule_and_formula, evaluate_gallery, update_ema
from run_vibraclip_baseline_v3 import ResNet1DClipEncoder


class MatchedVibraCLIPRetriever(nn.Module):
    def __init__(self, device: str):
        super().__init__()
        self.v2m = build_vib2mol("vib2mol", spectral_channel=2, phase="align").to(device)
        for mod in [self.v2m.molecular_decoder, self.v2m.formula_encoding, self.v2m.multimodal_encoder,
                    self.v2m.spectral_encoding, self.v2m.spectral_encoder]:
            for p in mod.parameters():
                p.requires_grad_(False)
        with torch.no_grad():
            self.v2m.logit_scale.fill_(math.log(1.0 / 0.07))
        self.spec_enc = ResNet1DClipEncoder(d_proj=256).to(device)

    def encode_spectrum(self, x_1d: torch.Tensor, domain_id: torch.Tensor = None):
        return {"proj_output": self.spec_enc(x_1d)}

    def encode_molecule(self, smiles_tok: dict):
        return self.v2m.get_molecular_embeddings({"smiles": smiles_tok}, use_cls_token=True)

    def forward_clip_phys(self, x_1d: torch.Tensor, x_phys: torch.Tensor, smiles_tok: dict):
        with torch.no_grad():
            self.v2m.logit_scale.clamp_(max=math.log(100.0))
        sp_proj = self.spec_enc(x_1d)
        input_ids, attn_mask = smiles_tok["input_ids"], smiles_tok["attention_mask"]
        mol_emb = self.v2m.molecular_encoding(input_ids, use_cls_token=True)
        mol_mask = torch.cat([torch.ones(len(x_1d), 1, device=x_1d.device, dtype=attn_mask.dtype), attn_mask], dim=1)
        mol_out = self.v2m.molecular_encoder(mol_emb, mask=mol_mask)
        loss_cl, _, _ = self.v2m.compute_cl_loss(mol_out["proj_output"].float(), sp_proj.float(), return_sim=True)

        z_spec = F.normalize(sp_proj.float(), dim=-1)
        z_mol = F.normalize(mol_out["proj_output"].float(), dim=-1)
        z_phys = F.normalize(self.spec_enc(x_phys).float(), dim=-1)
        lbl = torch.arange(len(x_1d), device=x_1d.device)
        logits_pm = z_phys @ z_mol.T / 0.07
        logits_ps = z_phys @ z_spec.detach().T / 0.07
        loss_phys = 0.5 * (F.cross_entropy(logits_pm, lbl) + F.cross_entropy(logits_pm.T, lbl)) + \
                    0.25 * (F.cross_entropy(logits_ps, lbl) + F.cross_entropy(logits_ps.T, lbl))
        return loss_cl + 0.35 * loss_phys


def run_one(source: str, seed: int, epochs: int, device: str):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)

    vb_dir = ROOT / "campaigns/spectraflow_20261003_remaining/derived/vibench_full"
    x_all = norm01_np(np.load(vb_dir / f"{source}.npy"))
    mol_df = pd.read_csv(UPGRADE_DIR / "data/retrieval_molecules.csv", keep_default_na=False).set_index("row")
    sp = np.load(UPGRADE_DIR / "data/retrieval_split.npz")
    tr, va, te = sp["train"], sp["val"], sp["test"]

    tokenizer = AutoTokenizer.from_pretrained(str(UPGRADE_DIR / "vib2mol/models/MolTokenizer"), local_files_only=True)
    kek_map, form_map = {}, {}
    for r, s in mol_df["canonical_smiles"].items():
        m = Chem.MolFromSmiles(s)
        kek_map[int(r)] = Chem.MolToSmiles(m, canonical=True, kekuleSmiles=True, isomericSmiles=True)
        form_map[int(r)] = rdMolDescriptors.CalcMolFormula(m)

    all_tr_ids = {int(r): tokenizer.encode(kek_map[int(r)], add_special_tokens=True) for r in tr}
    pad_id = tokenizer.pad_token_id

    def collate_tr_tok(rows):
        seqs = [all_tr_ids[int(r)] for r in rows]
        mlen = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), mlen), pad_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), mlen), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
            mask[i, :len(s)] = 1
        return {"input_ids": ids.to(device, non_blocking=True), "attention_mask": mask.to(device, non_blocking=True)}

    va_kek = [kek_map[int(r)] for r in va]; va_form = [form_map[int(r)] for r in va]
    te_kek = [kek_map[int(r)] for r in te]; te_form = [form_map[int(r)] for r in te]

    model = MatchedVibraCLIPRetriever(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trn = sum(p.numel() for p in trainable)
    opt = torch.optim.AdamW(trainable, lr=3e-4, weight_decay=1e-4)
    warmup_ep = 5
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda ep: float(ep + 1) / warmup_ep if ep < warmup_ep
        else 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * (ep - warmup_ep) / max(1, epochs - warmup_ep)))
    )
    print(f"[Matched VibraCLIP+PA] {source} s={seed} epochs={epochs} trainable={n_trn:,}", flush=True)

    best_mrr, best_st = -1.0, None
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        order = np.random.default_rng(seed + 100003 * ep).permutation(tr)
        for st in range(0, len(order), 192):
            rows = order[st:st + 192]
            if len(rows) < 2:
                continue
            xb = torch.from_numpy(x_all[rows]).to(device, non_blocking=True)
            tok = collate_tr_tok(rows)
            with torch.no_grad():
                xb_phys = apply_phys_aug_gpu(xb, modality=source, strength=1.0)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                loss = model.forward_clip_phys(xb, xb_phys, tok)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            update_ema(ema_model, model, decay=0.997 if ep >= 5 else 0.98)
        sched.step()
        if (ep + 1) % 5 == 0 or (ep + 1) == epochs:
            for nm, me in [("raw", model), ("ema", ema_model)]:
                vr = evaluate_gallery(me, tokenizer, x_all[va], va_kek, va_form, 0, device)
                if vr["all"]["mrr"] > best_mrr:
                    best_mrr = vr["all"]["mrr"]
                    best_st = {k: v.detach().cpu().clone() for k, v in me.state_dict().items()}
            if (ep + 1) % 10 == 0 or (ep + 1) == epochs:
                print(f"  Ep {ep+1:3d}/{epochs} | best_val_MRR={best_mrr:.4f} ({time.time()-t0:.0f}s)", flush=True)

    out_ckpt = V3_CAMP / f"runs/pub_vibraclip_matched_{source}_s{seed}"
    out_ckpt.mkdir(parents=True, exist_ok=True)
    torch.save({"model": best_st, "val_mrr": best_mrr}, out_ckpt / "best.pt")

    model.load_state_dict({k: v.to(device) for k, v in best_st.items()}); model.eval()
    res = {"source": source, "seed": seed, "trainable_params": int(n_trn)}
    res["test_vibench_8085"] = evaluate_gallery(model, tokenizer, x_all[te], te_kek, te_form, 0, device)

    ds_s = V2_CAMP / "data/sdbs_strict"
    s_arr = norm01_np(np.load(ds_s / ("ir_all.npy" if source == "ir" else "raman_all.npy")))
    s_df = pd.read_csv(ds_s / "molecules_all.csv", keep_default_na=False)
    sp_s = np.load(ds_s / "splits.npz")
    for sname, sidx in [("sdbs_54", sp_s["test"]), ("sdbs_178", sp_s["all_strict"])]:
        smis = s_df.iloc[sidx]["canonical_smiles"].tolist()
        keks, forms = canonical_kekule_and_formula(smis)
        res[sname] = evaluate_gallery(model, tokenizer, s_arr[sidx], list(keks), list(forms), 1, device)

    if source == "ir":
        dn = V2_CAMP / "data/nist_exp_ir"
        eir = norm01_np(np.load(dn / "exp_ir.npy"))
        ndf = pd.read_csv(dn / "molecules.csv", keep_default_na=False)
        u_idx = np.load(dn / "splits.npz")["unseen_test"]
        smis = ndf.iloc[u_idx]["canonical_smiles"].tolist()
        nk, nf = canonical_kekule_and_formula(smis)
        res["nist_481"] = evaluate_gallery(model, tokenizer, eir[u_idx], list(nk), list(nf), 1, device)
        seen = set(te_kek)
        g8_k, g8_f = list(te_kek), list(te_form)
        k2i = {k: i for i, k in enumerate(g8_k)}
        for k, f in zip(nk, nf):
            if k not in seen:
                seen.add(k); k2i[k] = len(g8_k); g8_k.append(k); g8_f.append(f)
        gt_idx = np.array([k2i[k] for k in nk], dtype=np.int64)
        res["nist_in_8195"] = evaluate_gallery(model, tokenizer, eir[u_idx], list(nk), list(nf), 1, device,
                                               gallery_smiles_kek=g8_k, gallery_formulas=g8_f, gt_gallery_idx=gt_idx)

    vb = res["test_vibench_8085"]
    print(f"  [DONE Matched VibraCLIP {source:5s} s={seed}] VB-8085 Top1={vb['all']['top1']:.4f} MRR={vb['all']['mrr']:.4f} Iso={vb['same_formula']['top1']:.4f} | SDBS-54 Top1={res['sdbs_54']['all']['top1']:.4f}", flush=True)
    if source == "ir":
        print(f"    NIST-481 Top1={res['nist_481']['all']['top1']:.4f} MRR={res['nist_481']['all']['mrr']:.4f} | NIST-in-8195 Top1={res['nist_in_8195']['all']['top1']:.4f}", flush=True)
    del model, ema_model
    if device == "cuda":
        torch.cuda.empty_cache()
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sources", nargs="+", default=["ir", "raman"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    out = {}
    for src in args.sources:
        runs = [run_one(src, s, args.epochs, device) for s in args.seeds]
        out[src] = {"seeds": runs}
    out["seconds"] = time.time() - t0
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"[DONE] Saved {args.out} in {out['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
