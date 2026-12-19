"""VibraTrans-v3 (SF-DiT) Cross-Modal Molecular Retrieval.

Uses the EXACT same Vib2Mol molecular encoder, tokenizer, learnable logit_scale, SSM matching head,
and 37,778 / 5,173 / 8,085 identity split for 100% fair apples-to-apples comparison
(< 81.5M trainable params; 80 epochs vs Vib2Mol's 100 epochs), initialized from our pretrained
VibraTrans-v3 (SF-DiT + Physical nu-RoPE + PhysAug) backbone.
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
from model_v3 import VibraTransV3, build_physical_rope_cache, default_wavenumbers
from models import build_model as build_vib2mol
from physics_aug import apply_phys_aug_gpu
from retrieve_v2 import AttentionPool, canonical_kekule_and_formula, evaluate_gallery, tokenize_smiles, update_ema


def load_v3_checkpoint(ckpt_path: str, device: str):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    a = ckpt.get("args", {})
    sp = ckpt.get("spec", {})
    length = int(sp.get("length", 1024))
    wn = default_wavenumbers(length)
    model = VibraTransV3(
        source_length=length,
        target_length=length,
        src_wavenumbers=wn,
        tgt_wavenumbers=wn,
        width=int(a.get("width", 384)),
        depth=int(a.get("depth", 8)),
        heads=int(a.get("heads", 6)),
        patch_size=int(sp.get("patch_size", 8 if length == 1024 else 16)),
        stem_dim=64,
        ffn_hidden=int(a.get("ffn_hidden", 800)),
        spec_dim=int(a.get("spec_dim", 192)),
        spec_groups=int(a.get("spec_groups", 6)),
        spec_modes=int(a.get("spec_modes", 32)),
        adaln_rank=int(a.get("adaln_rank", 64)),
        dropout=0.0,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    return model, ckpt


class VibraTransV3SpectralAdapter(nn.Module):
    """Wraps pretrained VibraTrans-v3 (SF-DiT) backbone to emit Vib2Mol-compatible
    token hidden_states (B, 33, 768) and contrastive proj_output (B, 256)."""

    def __init__(self, v3_backbone: VibraTransV3, target_mode: int, d_model: int = 768, d_proj: int = 256):
        super().__init__()
        self.backbone = v3_backbone
        self.target_mode = target_mode
        w = v3_backbone.width  # 384
        self.pool = AttentionPool(w, num_queries=4)
        self.tok_down = nn.Conv1d(w, w, kernel_size=4, stride=4)
        self.tok_proj = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, d_model))
        self.cls_proj = nn.Sequential(nn.LayerNorm(w * 2), nn.Linear(w * 2, d_model))
        self.out_norm = nn.LayerNorm(d_model)
        self.proj = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_proj),
        )

    def forward_tokens(self, spec_1d: torch.Tensor, domain_id: torch.Tensor):
        B = spec_1d.shape[0]
        device = spec_1d.device
        t0 = torch.zeros(B, device=device, dtype=torch.float32)
        bb = self.backbone
        x_in = torch.stack([spec_1d, spec_1d], dim=1)
        tokens, _, _ = bb.stem(x_in)
        src_wn_pos = bb.wn_embed(bb.src_tok_wn[: tokens.shape[1]]).to(tokens.dtype)
        h = tokens + src_wn_pos[None, :, :]

        mode_t = torch.full((B,), int(self.target_mode), dtype=torch.long, device=device)
        c = bb.cond_fuse(bb.time_embed(t0) + bb.mode_embed(mode_t) + bb.domain_embed(domain_id) + bb.source_encoder(spec_1d.unsqueeze(1)))
        c_base_7 = bb.adaLN_global(c)
        rc, rs = build_physical_rope_cache(bb.src_tok_wn[: tokens.shape[1]], bb.width // bb.heads)
        for blk in bb.blocks:
            h = blk(h, c, c_base_7, rc, rs)

        pooled = self.pool(h)
        cls_feat = self.cls_proj(torch.cat([pooled, h.mean(dim=1)], dim=-1))
        h_reg = self.tok_down(h.transpose(1, 2)).transpose(1, 2)
        tok_768 = self.tok_proj(h_reg)
        seq = self.out_norm(torch.cat([cls_feat.unsqueeze(1), tok_768], dim=1))
        proj = self.proj(seq[:, 0])
        return {"hidden_states": seq, "proj_output": proj}


class VibraTransV3Retriever(nn.Module):
    def __init__(self, v3_backbone: VibraTransV3, target_mode: int, device: str):
        super().__init__()
        self.v2m = build_vib2mol("vib2mol", spectral_channel=2, phase="align").to(device)
        for mod in [self.v2m.molecular_decoder, self.v2m.formula_encoding, self.v2m.multimodal_encoder,
                    self.v2m.spectral_encoding, self.v2m.spectral_encoder]:
            for p in mod.parameters():
                p.requires_grad_(False)
        self.spec_enc = VibraTransV3SpectralAdapter(v3_backbone, target_mode=target_mode).to(device)
        self.comp_enc = nn.Sequential(
            nn.Conv1d(1, 128, 7, stride=2, padding=3), nn.GELU(),
            nn.Conv1d(128, 256, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv1d(256, 384, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv1d(384, 384, 3, stride=2, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(384, 384), nn.GELU(), nn.Linear(384, 256),
        ).to(device)

    def encode_spectrum(self, x_1d: torch.Tensor, domain_id: torch.Tensor):
        return self.spec_enc.forward_tokens(x_1d, domain_id)

    def encode_molecule(self, smiles_tok: dict):
        return self.v2m.get_molecular_embeddings({"smiles": smiles_tok}, use_cls_token=True)

    def forward_align(self, x_1d: torch.Tensor, domain_id: torch.Tensor, smiles_tok: dict):
        spec_out = self.encode_spectrum(x_1d, domain_id)
        input_ids = smiles_tok["input_ids"]
        attn_mask = smiles_tok["attention_mask"]
        mol_emb = self.v2m.molecular_encoding(input_ids, use_cls_token=True)
        mol_mask = torch.cat([torch.ones(len(x_1d), 1, device=x_1d.device, dtype=attn_mask.dtype), attn_mask], dim=1)
        mol_out = self.v2m.molecular_encoder(mol_emb, mask=mol_mask)

        loss_cl, sim_m2s, sim_s2m = self.v2m.compute_cl_loss(
            mol_out["proj_output"].float(), spec_out["proj_output"].float(), return_sim=True
        )
        a = F.normalize(spec_out["proj_output"].float(), dim=-1)
        b = F.normalize(mol_out["proj_output"].float(), dim=-1)

        with torch.no_grad():
            bs = len(a)
            eye = torch.eye(bs, dtype=torch.bool, device=a.device)
            w_s2m = F.softmax(sim_s2m.float().detach(), dim=1).masked_fill(eye, 0.0)
            w_m2s = F.softmax(sim_m2s.float().detach(), dim=1).masked_fill(eye, 0.0)
            neg_m_idx = torch.multinomial(w_s2m + 1e-8, 1).squeeze(1)
            neg_s_idx = torch.multinomial(w_m2s + 1e-8, 1).squeeze(1)

        spec_hs = spec_out["hidden_states"]
        mol_neg_emb = torch.cat([mol_emb, mol_emb[neg_m_idx]], dim=0)
        mol_neg_mask = torch.cat([mol_mask, mol_mask[neg_m_idx]], dim=0)
        spec_neg_hs = torch.cat([spec_hs[neg_s_idx], spec_hs], dim=0)

        pos_out = self.v2m.molecular_encoder(
            mol_emb, memory=spec_hs, src_mask=None, tgt_mask=mol_mask, multimodal=True
        )["proj_output"]
        neg_out = self.v2m.molecular_encoder(
            mol_neg_emb, memory=spec_neg_hs, src_mask=None, tgt_mask=mol_neg_mask, multimodal=True
        )["proj_output"]

        ssm_logits = torch.cat([pos_out, neg_out], dim=0)
        ssm_labels = torch.cat([
            torch.ones(len(a), dtype=torch.long, device=a.device),
            torch.zeros(2 * len(a), dtype=torch.long, device=a.device),
        ])
        loss_ssm = F.cross_entropy(ssm_logits, ssm_labels)
        return loss_cl + loss_ssm, a, b


def train_retrieval_v3(args):
    device = args.device
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    if device == "cuda": torch.cuda.manual_seed_all(args.seed)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    source = args.source
    other = "raman" if source == "ir" else "ir"
    target_mode = 2 if source == "ir" else 0

    vb_dir = ROOT / "campaigns/spectraflow_20261003_remaining/derived/vibench_full"
    x_all = norm01_np(np.load(vb_dir / f"{source}.npy"))
    y_all = norm01_np(np.load(vb_dir / f"{other}.npy"))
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
            ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            mask[i, : len(s)] = 1
        return {"input_ids": ids.to(device, non_blocking=True), "attention_mask": mask.to(device, non_blocking=True)}

    va_kek = [kek_map[int(r)] for r in va]; va_form = [form_map[int(r)] for r in va]
    te_kek = [kek_map[int(r)] for r in te]; te_form = [form_map[int(r)] for r in te]

    v3_bb, _ = load_v3_checkpoint(args.ckpt, device)
    model = VibraTransV3Retriever(v3_bb, target_mode=target_mode, device=device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    trainable = [p for p in model.parameters() if p.requires_grad]
    bb_params = [p for n, p in model.named_parameters() if p.requires_grad and "spec_enc.backbone" in n]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and "spec_enc.backbone" not in n]
    opt = torch.optim.AdamW([
        {"params": bb_params, "lr": args.lr * 0.5, "weight_decay": 1e-4},
        {"params": head_params, "lr": args.lr, "weight_decay": 1e-4},
    ])
    epochs = args.epochs
    warmup_ep = 5
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda ep: float(ep + 1) / float(warmup_ep) if ep < warmup_ep else 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * (ep - warmup_ep) / max(1, epochs - warmup_ep))),
    )
    print(f"[VibraTrans-v3 SF-DiT Retrieve] {source} s={args.seed} epochs={epochs} trainable={sum(p.numel() for p in trainable):,}", flush=True)

    best_mrr, best_src = -1.0, "raw"
    history = []
    t0 = time.time()

    for ep in range(epochs):
        model.train()
        order = np.random.default_rng(args.seed + 100003 * ep).permutation(tr)
        losses = []
        ep_t = time.time()
        for bi, st in enumerate(range(0, len(order), args.batch_size)):
            rows = order[st : st + args.batch_size]
            if len(rows) < 2: continue
            xb = torch.from_numpy(x_all[rows]).to(device, non_blocking=True)
            yb = torch.from_numpy(y_all[rows]).to(device, non_blocking=True)
            tok = collate_tr_tok(rows)
            dom0 = torch.zeros(len(rows), dtype=torch.long, device=device)
            dom1 = torch.ones(len(rows), dtype=torch.long, device=device)
            with torch.no_grad():
                xb_phys = apply_phys_aug_gpu(xb, modality=source, strength=1.0)

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                loss_main, z_spec, z_mol = model.forward_align(xb, dom0, tok)
                z_comp = F.normalize(model.comp_enc(yb.unsqueeze(1)).float(), dim=-1)
                lbl = torch.arange(len(rows), device=device)
                logits_sc = z_spec @ z_comp.T / 0.07
                logits_cm = z_comp @ z_mol.T / 0.07
                loss_cross = 0.5 * (F.cross_entropy(logits_sc, lbl) + F.cross_entropy(logits_sc.T, lbl)) + \
                             0.5 * (F.cross_entropy(logits_cm, lbl) + F.cross_entropy(logits_cm.T, lbl))

                z_phys = F.normalize(model.encode_spectrum(xb_phys, dom1)["proj_output"].float(), dim=-1)
                logits_pm = z_phys @ z_mol.T / 0.07
                logits_ps = z_phys @ z_spec.detach().T / 0.07
                loss_phys = 0.5 * (F.cross_entropy(logits_pm, lbl) + F.cross_entropy(logits_pm.T, lbl)) + \
                            0.25 * (F.cross_entropy(logits_ps, lbl) + F.cross_entropy(logits_ps.T, lbl))

                loss = loss_main + 0.25 * loss_cross + 0.35 * loss_phys

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite retrieval loss at epoch {ep+1} batch {bi}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            update_ema(ema_model, model, decay=0.997 if ep >= 5 else 0.98)
            losses.append(float(loss.detach()))
        sched.step()
        ep_sec = time.time() - ep_t
        rec = {"epoch": ep + 1, "loss": float(np.mean(losses)), "seconds": ep_sec}
        if (ep + 1) == 1 or (ep + 1) % 5 == 0 or (ep + 1) == epochs:
            val_raw = evaluate_gallery(model, tokenizer, x_all[va], va_kek, va_form, domain_id=0, device=device)
            val_ema = evaluate_gallery(ema_model, tokenizer, x_all[va], va_kek, va_form, domain_id=0, device=device)
            rec["val_raw"] = val_raw
            rec["val_ema"] = val_ema
            for tag, vm, mdl in [("raw", val_raw, model), ("ema", val_ema, ema_model)]:
                if vm["all"]["mrr"] > best_mrr:
                    best_mrr, best_src = vm["all"]["mrr"], tag
                    torch.save({"model": mdl.state_dict(), "epoch": ep + 1, "src": tag, "val": vm}, out_dir / "best.pt")
            print(
                f"  Ep {ep+1:3d}/{epochs} | loss={rec['loss']:.3f} | "
                f"raw Top1={val_raw['all']['top1']:.4f} MRR={val_raw['all']['mrr']:.4f} | "
                f"ema Top1={val_ema['all']['top1']:.4f} MRR={val_ema['all']['mrr']:.4f} Iso={val_ema['same_formula']['top1']:.4f} "
                f"| best={best_src}:{best_mrr:.4f} ({ep_sec:.1f}s)",
                flush=True,
            )
        history.append(rec)

    best = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best["model"]); model.eval()
    test_vb = evaluate_gallery(model, tokenizer, x_all[te], te_kek, te_form, domain_id=0, device=device)

    ds = V2_CAMP / "data/sdbs_strict"
    sdbs_arr = norm01_np(np.load(ds / f"{source}_all.npy"))
    sdbs_mol = pd.read_csv(ds / "molecules_all.csv", keep_default_na=False)
    sp_s = np.load(ds / "splits.npz")
    s54_idx, s178_idx = sp_s["test"], sp_s["all_strict"]
    s54_kek, s54_form = canonical_kekule_and_formula(sdbs_mol.iloc[s54_idx]["canonical_smiles"].tolist())
    s178_kek, s178_form = canonical_kekule_and_formula(sdbs_mol.iloc[s178_idx]["canonical_smiles"].tolist())

    sdbs_54_dom1 = evaluate_gallery(model, tokenizer, sdbs_arr[s54_idx], s54_kek, s54_form, domain_id=1, device=device)
    sdbs_54_dom0 = evaluate_gallery(model, tokenizer, sdbs_arr[s54_idx], s54_kek, s54_form, domain_id=0, device=device)
    sdbs_178_dom1 = evaluate_gallery(model, tokenizer, sdbs_arr[s178_idx], s178_kek, s178_form, domain_id=1, device=device)
    sdbs_178_dom0 = evaluate_gallery(model, tokenizer, sdbs_arr[s178_idx], s178_kek, s178_form, domain_id=0, device=device)

    nist_481_dom1 = nist_481_dom0 = nist_large_dom1 = None
    if source == "ir":
        dn = V2_CAMP / "data/nist_exp_ir"
        eir = norm01_np(np.load(dn / "exp_ir.npy"))
        nmol = pd.read_csv(dn / "molecules.csv", keep_default_na=False)
        u_idx = np.load(dn / "splits.npz")["unseen_test"]
        n_kek, n_form = canonical_kekule_and_formula(nmol.iloc[u_idx]["canonical_smiles"].tolist())
        nist_481_dom1 = evaluate_gallery(model, tokenizer, eir[u_idx], n_kek, n_form, domain_id=1, device=device)
        nist_481_dom0 = evaluate_gallery(model, tokenizer, eir[u_idx], n_kek, n_form, domain_id=0, device=device)

        te_set = {s: i for i, s in enumerate(te_kek)}
        comb_kek, comb_form, gt_idx = list(te_kek), list(te_form), []
        for s, fm in zip(n_kek, n_form):
            if s in te_set:
                gt_idx.append(te_set[s])
            else:
                te_set[s] = len(comb_kek); gt_idx.append(len(comb_kek))
                comb_kek.append(s); comb_form.append(fm)
        nist_large_dom1 = evaluate_gallery(
            model, tokenizer, eir[u_idx], n_kek, n_form, domain_id=1, device=device,
            gallery_smiles_kek=comb_kek, gallery_formulas=comb_form, gt_gallery_idx=np.array(gt_idx),
        )

    summary = {
        "arch": "VibraTransV3_SFDiT_Retriever",
        "source": source, "seed": args.seed, "ckpt": args.ckpt,
        "trainable_params": int(sum(p.numel() for p in trainable)),
        "selected_epoch": best["epoch"], "selected_src": best["src"],
        "val": best["val"],
        "test_vibench_8085": test_vb,
        "sdbs_54_dom1": sdbs_54_dom1, "sdbs_54_dom0": sdbs_54_dom0,
        "sdbs_178_dom1": sdbs_178_dom1, "sdbs_178_dom0": sdbs_178_dom0,
        "nist_481_dom1": nist_481_dom1, "nist_481_dom0": nist_481_dom0,
        "nist_in_8195_dom1": nist_large_dom1,
        "seconds": time.time() - t0,
    }
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"[DONE VT3 RETRIEVE {source} s={args.seed}] VB-8085 Top1={test_vb['all']['top1']:.4f} Top5={test_vb['all']['top5']:.4f} MRR={test_vb['all']['mrr']:.4f} "
        f"IsoTop1={test_vb['same_formula']['top1']:.4f} | SDBS-54(d1) Top1={sdbs_54_dom1['all']['top1']:.4f} MRR={sdbs_54_dom1['all']['mrr']:.4f}",
        flush=True,
    )
    if nist_481_dom1 is not None:
        print(
            f"  NIST-481(d1) Top1={nist_481_dom1['all']['top1']:.4f} MRR={nist_481_dom1['all']['mrr']:.4f} | "
            f"NIST-in-8195 Top1={nist_large_dom1['all']['top1']:.4f} MRR={nist_large_dom1['all']['mrr']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, choices=["ir", "raman"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--device", default="cuda")
    train_retrieval_v3(p.parse_args())
