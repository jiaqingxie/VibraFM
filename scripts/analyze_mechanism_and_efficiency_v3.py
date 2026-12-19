"""NMI Mechanistic Interpretability & Efficiency Audit for VibraTrans-v3 (SF-DiT):

  1. Layer-by-Layer Internal Spectral-Fourier vs RoPE-Attention Division-of-Labor Audit:
     Measures ||g_spec * SpecFourier(h)||_2 vs ||g_attn * RoPEAttn(h)||_2 across layers 1..8
     on BOTH clean DFT (ViBench, dom=0) and real experimental FT-IR/Raman (NIST & SDBS, dom=1).
  2. Refined Molecule-Specific Causal C=C Conjugation Intervention on QM9S 38 Matched Ketone Pairs:
     Strictly masks each molecule's alkene C=C band below min(1665, nu_CO - 35) cm^-1 (zero C=O overlap!)
     and extracts exact nu-RoPE C=O -> C=C attention enrichment (works on both v3 and v2).
  3. Unified Inference Efficiency Benchmark (Params, VRAM, Latency ms/spec, Throughput spectra/sec):
     VibraTrans-v3 (SF-DiT) vs VibraTrans-v2 vs Spectral FNO-1D vs 1D U-Net.
"""
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from scipy.stats import mannwhitneyu, wilcoxon

V3_CODE = Path(__file__).resolve().parent
V3_CAMP = V3_CODE.parent
ROOT = V3_CAMP.parent.parent
V2_CAMP = ROOT / "campaigns/vibratrans_v2_experimental_20261210"
sys.path.insert(0, str(V3_CODE))
sys.path.insert(0, str(V2_CAMP / "code"))

from baselines_extra import SpectralFNO1D, SpectralUNet1D
from exp_adapt import load_v2_checkpoint
from metrics_v2 import norm01_np, per_sample_spectral_metrics, summarize_metrics
from model_v2 import VibraTransV2
from model_v3 import VibraTransV3, apply_rope, build_physical_rope_cache, count_parameters, default_wavenumbers
from probe_mechanistic_attention_and_nfe import mask_window_smooth
from retrieve_v3 import load_v3_checkpoint
from train_v2 import load_dataset_spec, predict_dataset


@torch.no_grad()
def forward_v3_layer_diagnostics(model: VibraTransV3, source: torch.Tensor, target_mode: int, domain_id: int, return_attn: bool = False):
    """Exact VibraTransV3 forward pass returning per-layer ||g_attn*Attn|| vs ||g_spec*Spec|| norms and optional attn."""
    model.eval()
    B = source.shape[0]
    device = source.device
    t0 = torch.zeros(B, device=device, dtype=torch.float32)
    mode_t = torch.full((B,), int(target_mode), dtype=torch.long, device=device)
    dom_t = torch.full((B,), int(domain_id), dtype=torch.long, device=device)

    src = model.in_adapter(source) if model.in_adapter is not None else source
    x_in = torch.stack([src, src], dim=1)
    tokens, hi_skip, _ = model.stem(x_in)
    h = tokens + model.wn_embed(model.src_tok_wn[: tokens.shape[1]]).to(tokens.dtype)[None, :, :]
    c = model.cond_fuse(model.time_embed(t0) + model.mode_embed(mode_t) + model.domain_embed(dom_t) + model.source_encoder(src.unsqueeze(1)))
    c_base_7 = model.adaLN_global(c)
    rc, rs = build_physical_rope_cache(model.src_tok_wn[: tokens.shape[1]], model.width // model.heads)

    layer_stats = []
    attn_layers = []
    for li, blk in enumerate(model.blocks):
        mod = c_base_7 + blk.adaLN_table + blk.adaLN_delta(c)
        s1, sc1, g_attn, g_spec, s2, sc2, g_mlp = mod.chunk(7, dim=1)
        hn = blk.norm1(h) * (1.0 + sc1[:, None, :]) + s1[:, None, :]

        if return_attn:
            N, D = hn.shape[1], hn.shape[2]
            qkv = blk.attn.qkv(hn).reshape(B, N, 3, blk.attn.num_heads, blk.attn.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            q = apply_rope(blk.attn.q_norm(q), rc, rs)
            k = apply_rope(blk.attn.k_norm(k), rc, rs)
            logits = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(blk.attn.head_dim)
            probs = torch.softmax(logits, dim=-1)
            attn_layers.append(probs.mean(dim=1).cpu().numpy())
            a_out = blk.attn.proj(torch.matmul(probs.to(v.dtype), v).transpose(1, 2).reshape(B, N, D))
        else:
            a_out = blk.attn(hn, rc, rs)

        s_out = blk.spec(hn)
        ga_out = g_attn[:, None, :] * a_out
        gs_out = g_spec[:, None, :] * s_out
        na = ga_out.float().norm(dim=-1).mean().item()
        ns = gs_out.float().norm(dim=-1).mean().item()
        h = h + ga_out + gs_out
        hn2 = blk.norm2(h) * (1.0 + sc2[:, None, :]) + s2[:, None, :]
        m_out = g_mlp[:, None, :] * blk.mlp(hn2)
        nm = m_out.float().norm(dim=-1).mean().item()
        h = h + m_out
        layer_stats.append({
            "layer": li + 1,
            "attn_norm": float(na),
            "spec_norm": float(ns),
            "mlp_norm": float(nm),
            "spec_share": float(ns / (na + ns + 1e-8)),
            "g_attn_abs_mean": float(g_attn.float().abs().mean().item()),
            "g_spec_abs_mean": float(g_spec.float().abs().mean().item()),
        })

    vel = model.refiner(h, c, hi_skip, model.target_length)
    gate = torch.sigmoid(model.skip_gate(c))
    pred = gate * source.float() + vel.float().clamp(-2.0, 2.0)
    if model.out_adapter is not None:
        pred = model.out_adapter(pred)
    pred = pred.clamp(0.0, 1.0).cpu().numpy()
    if return_attn:
        return pred, layer_stats, np.stack(attn_layers, axis=0)
    return pred, layer_stats


def audit_sfdit_division_of_labor(device: str):
    print("\n================ 1. SF-DiT LAYER-BY-LAYER FOURIER VS ATTENTION AUDIT ================", flush=True)
    vb_spec = load_dataset_spec("vibench_full")
    vb_te = np.load(vb_spec["split_file"])["test"][:512]
    vb_ir = norm01_np(np.load(vb_spec["data_dir"] / "ir.npy", mmap_mode="r")[vb_te])
    vb_ra = norm01_np(np.load(vb_spec["data_dir"] / "raman.npy", mmap_mode="r")[vb_te])

    dn = V2_CAMP / "data/nist_exp_ir"
    n_u = np.load(dn / "splits.npz")["unseen_test"]
    nist_ir = norm01_np(np.load(dn / "exp_ir.npy")[n_u])

    ds = V2_CAMP / "data/sdbs_strict"
    s178 = np.load(ds / "splits.npz")["all_strict"]
    sdbs_ra = norm01_np(np.load(ds / "raman_all.npy")[s178])

    out = {}
    for src, tag, tmode, X_dft, X_exp, exp_name in [
        ("ir", "ir", 2, vb_ir, nist_ir, "nist_exp_dom1"),
        ("raman", "ra", 0, vb_ra, sdbs_ra, "sdbs_exp_dom1"),
    ]:
        seeds = [s for s in range(4) if (V3_CAMP / f"runs/vt3_vb_phys_{tag}_s{s}/best.pt").exists()]
        dft_all, exp_all = [], []
        for s in seeds:
            m, _ = load_v3_checkpoint(str(V3_CAMP / f"runs/vt3_vb_phys_{tag}_s{s}/best.pt"), device)
            _, st_d = forward_v3_layer_diagnostics(m, torch.from_numpy(X_dft).to(device), tmode, domain_id=0)
            _, st_e = forward_v3_layer_diagnostics(m, torch.from_numpy(X_exp).to(device), tmode, domain_id=1)
            dft_all.append(st_d); exp_all.append(st_e)
            del m; torch.cuda.empty_cache()

        agg_d, agg_e = [], []
        print(f"  [{src.upper()} ({len(seeds)} seeds)] Layer-wise Spectral-Fourier Share = ||g_spec*Spec|| / (||g_spec*Spec|| + ||g_attn*Attn||):", flush=True)
        for li in range(8):
            sd_m = float(np.mean([x[li]["spec_share"] for x in dft_all]))
            se_m = float(np.mean([x[li]["spec_share"] for x in exp_all]))
            ad_m = float(np.mean([x[li]["attn_norm"] for x in dft_all]))
            fd_m = float(np.mean([x[li]["spec_norm"] for x in dft_all]))
            ae_m = float(np.mean([x[li]["attn_norm"] for x in exp_all]))
            fe_m = float(np.mean([x[li]["spec_norm"] for x in exp_all]))
            agg_d.append({"layer": li + 1, "spec_share": sd_m, "spec_norm": fd_m, "attn_norm": ad_m})
            agg_e.append({"layer": li + 1, "spec_share": se_m, "spec_norm": fe_m, "attn_norm": ae_m})
            print(f"    L{li+1}: DFT(dom=0) SpecShare={sd_m*100:5.1f}% (Spec={fd_m:.2f}, Attn={ad_m:.2f}) | {exp_name} SpecShare={se_m*100:5.1f}% (Spec={fe_m:.2f}, Attn={ae_m:.2f})", flush=True)
        out[src] = {"n_seeds": len(seeds), "dft_dom0": agg_d, exp_name: agg_e}
    return out


def audit_refined_qm9s_causal_conjugation(device: str):
    print("\n================ 2. REFINED MOLECULE-SPECIFIC QM9S CAUSAL CONJUGATION AUDIT ================", flush=True)
    qm_spec = load_dataset_spec("qm9s")
    te_rows = np.load(qm_spec["split_file"])["test"]
    pos_map = {int(r): i for i, r in enumerate(te_rows)}
    wn = np.load(ROOT / "data/qm9s/paired/wavenumbers.npy")
    ir_te = norm01_np(np.load(ROOT / "data/qm9s/paired/ir.npy", mmap_mode="r")[te_rows])
    ra_te = norm01_np(np.load(ROOT / "data/qm9s/paired/raman.npy", mmap_mode="r")[te_rows])

    old_pairs = pd.read_csv(ROOT / "deliverables/carbonyl_structure_controls/pair_shifts.csv")
    pairs = old_pairs[old_pairs.seed == 0].copy().sort_values("pair_id").reset_index(drop=True)
    u_idx = np.array([pos_map[int(r)] for r in pairs.unsaturated_row])
    s_idx = np.array([pos_map[int(r)] for r in pairs.saturated_row])
    adj = (pairs["contrast"].str.lower().to_numpy() == "adjacent")
    non = ~adj
    w_co = (wn >= 1600.0) & (wn <= 1900.0)
    wn_co = wn[w_co]
    ref_u = wn_co[np.argmax(ir_te[u_idx][:, w_co], axis=1)]
    ref_s = wn_co[np.argmax(ir_te[s_idx][:, w_co], axis=1)]

    # Build STRICT molecule-specific Raman C=C mask strictly below (nu_CO - 35 cm^-1) so C=O peak is NEVER touched!
    X_u = ra_te[u_idx]
    X_s = ra_te[s_idx]
    X_u_clean_mask_cc = np.empty_like(X_u)
    X_u_clean_mask_ctrl = np.empty_like(X_u)
    for i in range(len(X_u)):
        hi_cut = min(1665.0, float(ref_u[i]) - 35.0)
        lo_cut = max(1540.0, hi_cut - 105.0)
        X_u_clean_mask_cc[i] = mask_window_smooth(X_u[i : i + 1], wn, lo_cut, hi_cut, taper_cm1=8.0)[0]
        X_u_clean_mask_ctrl[i] = mask_window_smooth(X_u[i : i + 1], wn, 2100.0, 2205.0, taper_cm1=8.0)[0]

    # Evaluate on available pristine v3 QM9S checkpoints (preferring vt3_qm9s_phys_ra_s2_ckpt for s=2 if present!)
    def _qm9s_ra_ckpt(s):
        if s == 2 and (V3_CAMP / "runs/vt3_qm9s_phys_ra_s2_ckpt/best.pt").exists():
            return V3_CAMP / "runs/vt3_qm9s_phys_ra_s2_ckpt/best.pt"
        return V3_CAMP / f"runs/vt3_qm9s_phys_ra_s{s}/best.pt"

    v3_seeds = [s for s in range(4) if _qm9s_ra_ckpt(s).exists()]
    use_v3 = len(v3_seeds) > 0
    seeds = v3_seeds if use_v3 else list(range(4))
    tag = f"VibraTrans-v3 ({len(seeds)} seeds)" if use_v3 else "VibraTrans-v2 (4 seeds)"

    wn_pad = np.pad(wn, (0, 3504 - len(wn)), mode="edge")
    tok_wn = wn_pad.reshape(219, 16).mean(axis=1)
    q_co = (tok_wn >= 1660) & (tok_wn <= 1830)
    k_cc = (tok_wn >= 1550) & (tok_wn <= 1665)

    bs_adj_s, bs_non_s, bs_ctrl_s, att_u_s, att_s_s = [], [], [], [], []
    for s in seeds:
        if use_v3:
            m, _ = load_v3_checkpoint(str(_qm9s_ra_ckpt(s)), device)
            pu, _, au = forward_v3_layer_diagnostics(m, torch.from_numpy(X_u).to(device), 0, 0, return_attn=True)
            ps, _, as_ = forward_v3_layer_diagnostics(m, torch.from_numpy(X_s).to(device), 0, 0, return_attn=True)
        else:
            from probe_mechanistic_attention_and_nfe import forward_with_attention
            m, _ = load_v2_checkpoint(str(V2_CAMP / f"runs/computed/qm9s_phys_ra_s{s}/best.pt"), device)
            pu, au = forward_with_attention(m, torch.from_numpy(X_u).to(device), 0, 0)
            ps, as_ = forward_with_attention(m, torch.from_numpy(X_s).to(device), 0, 0)

        pu_cc = predict_dataset(m, X_u_clean_mask_cc, target_mode=0, domain_id=0, device=device)
        pu_ct = predict_dataset(m, X_u_clean_mask_ctrl, target_mode=0, domain_id=0, device=device)

        nu_u = wn_co[np.argmax(pu[:, w_co], axis=1)]
        nu_cc = wn_co[np.argmax(pu_cc[:, w_co], axis=1)]
        nu_ct = wn_co[np.argmax(pu_ct[:, w_co], axis=1)]
        bs_adj_s.append(nu_cc[adj] - nu_u[adj])
        bs_non_s.append(nu_cc[non] - nu_u[non])
        bs_ctrl_s.append(nu_ct[adj] - nu_u[adj])

        au_d = au[2:].mean(axis=0); as_d = as_[2:].mean(axis=0)
        att_u_s.append(au_d[adj][:, q_co, :][:, :, k_cc].sum(axis=2).mean(axis=1))
        att_s_s.append(as_d[adj][:, q_co, :][:, :, k_cc].sum(axis=2).mean(axis=1))
        del m; torch.cuda.empty_cache()

    bs_adj = np.mean(bs_adj_s, axis=0)
    bs_non = np.mean(bs_non_s, axis=0)
    bs_ctrl = np.mean(bs_ctrl_s, axis=0)
    att_u = np.mean(att_u_s, axis=0)
    att_s = np.mean(att_s_s, axis=0)

    _, p_bs = wilcoxon(bs_adj) if np.any(bs_adj != 0) else (0, 1.0)
    _, p_avn = mannwhitneyu(bs_adj, bs_non, alternative="greater")
    _, p_att = wilcoxon(att_u - att_s)

    res = {
        "model_tag": tag,
        "adj_blueshift_mean_cm1": float(bs_adj.mean()),
        "adj_blueshift_pos_count": int((bs_adj > 0.5).sum()),
        "adj_blueshift_max_cm1": float(bs_adj.max()),
        "non_blueshift_mean_cm1": float(bs_non.mean()),
        "ctrl_shift_mean_cm1": float(bs_ctrl.mean()),
        "wilcoxon_p_adj_blueshift": float(p_bs),
        "mwu_p_adj_gt_non": float(p_avn),
        "attn_co_to_cc_unsat": float(att_u.mean()),
        "attn_co_to_cc_sat": float(att_s.mean()),
        "attn_ratio": float(att_u.mean() / (att_s.mean() + 1e-8)),
        "wilcoxon_p_attn": float(p_att),
        "per_pair_adj_blueshift": bs_adj.tolist(),
        "per_pair_non_blueshift": bs_non.tolist(),
    }
    print(
        f"  [{tag}] Clean C=C Mask Causal Blue-Shift: Adj(25)={res['adj_blueshift_mean_cm1']:+.2f} cm-1 ({res['adj_blueshift_pos_count']}/25 >+0.5, max +{res['adj_blueshift_max_cm1']:.1f}, p={p_bs:.2e}) | "
        f"Non-adj(13)={res['non_blueshift_mean_cm1']:+.2f} cm-1 (Adj>Non p={p_avn:.2e}) | Silent Ctrl={res['ctrl_shift_mean_cm1']:+.2f} cm-1",
        flush=True,
    )
    print(f"  [{tag}] RoPE Attn C=O->C=C: Unsat={res['attn_co_to_cc_unsat']:.4f} vs Sat={res['attn_co_to_cc_sat']:.4f} ({res['attn_ratio']:.2f}x, p={p_att:.2e})", flush=True)
    return res


def audit_sdbs_oh_mechanism_v3(device: str):
    """Native VibraTrans-v3 (SF-DiT) 4-seed SpecAdapt SDBS-54 O-H mutual exclusion causal masking + nu-RoPE attention audit."""
    import copy
    from model_v3 import composite_spectral_loss_v3
    print("\n================ 2B. SDBS REAL LAB O-H MECHANISM ON VibraTrans-v3 SpecAdapt (4 SEEDS) ================", flush=True)
    ds = V2_CAMP / "data/sdbs_strict"
    ir_all = norm01_np(np.load(ds / "ir_all.npy"))
    ra_all = norm01_np(np.load(ds / "raman_all.npy"))
    wn = np.load(ds / "wavenumbers_nominal.npy")
    mol_df = pd.read_csv(ds / "molecules_all.csv", keep_default_na=False)
    sp = np.load(ds / "splits.npz")
    tr, va, te = sp["train"], sp["val"], sp["test"]
    X_ra = ra_all[te]
    smis = mol_df.iloc[te]["canonical_smiles"].tolist()
    pat_oh = Chem.MolFromSmarts("[OX2H]")
    has_oh = np.array([Chem.MolFromSmiles(s).HasSubstructMatch(pat_oh) for s in smis], dtype=bool)
    oh_w = (wn >= 3100) & (wn <= 3680)
    tok_wn = wn.reshape(128, 8).mean(axis=1)
    q_oh = (tok_wn >= 3100) & (tok_wn <= 3680)

    source_bands = {
        "direct_oh_3100_3680": (3100, 3680),
        "co_stretch_1000_1300": (1000, 1300),
        "coh_bend_1250_1500": (1250, 1500),
        "fingerprint_600_1500": (600, 1500),
        "ch_stretch_2800_3030": (2800, 3030),
        "silent_ctrl_1900_2250": (1900, 2250),
    }

    seeds = [s for s in range(4) if (V3_CAMP / f"runs/vt3_vb_phys_ra_s{s}/best.pt").exists()]
    attn_seeds = []
    causal_drops = {b: [] for b in source_bands}
    Xtr_t = torch.from_numpy(ra_all[tr]).float().to(device)
    Ytr_t = torch.from_numpy(ir_all[tr]).float().to(device)
    for s in seeds:
        torch.manual_seed(s); np.random.seed(s)
        base_m, _ = load_v3_checkpoint(str(V3_CAMP / f"runs/vt3_vb_phys_ra_s{s}/best.pt"), device)
        m = copy.deepcopy(base_m).to(device)
        del base_m
        for p in m.parameters(): p.requires_grad_(False)
        m.attach_spec_adapt(lora_rank=16, lora_alpha=32.0, lora_dropout=0.10)
        fast_p = [p for n, p in m.named_parameters() if any(k in n for k in ["lora_", "in_adapter", "out_adapter", "skip_gate", "refiner.out_conv", "refiner.film", "domain_embed", "adaLN_table"])]
        for p in fast_p: p.requires_grad_(True)
        opt = torch.optim.AdamW(fast_p, lr=1e-3, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=250, eta_min=1e-5)
        best_r2, best_st = -1e9, None
        n_tr = len(tr)
        for ep in range(1, 251):
            m.train()
            perm = torch.randperm(n_tr, device=device)
            for st_i in range(0, n_tr, 32):
                idx = perm[st_i:st_i + 32]
                xb, yb = Xtr_t[idx], Ytr_t[idx]
                if np.random.rand() < 0.5 and len(idx) > 1:
                    lam = float(np.random.beta(0.4, 0.4))
                    p2 = torch.randperm(len(idx), device=device)
                    xb = lam * xb + (1.0 - lam) * xb[p2]
                    yb = lam * yb + (1.0 - lam) * yb[p2]
                opt.zero_grad(set_to_none=True)
                dom_t = torch.ones((len(xb),), dtype=torch.long, device=device)
                with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                    pred = m.predict(xb, target_mode=0, domain_id=dom_t, clamp_output=False)
                loss = composite_spectral_loss_v3(pred, yb, l1_frac=0.5, r2_weight=0.05, shape_weight=0.02, corr_weight=0.15, ms_weight=0.15, fft_weight=0.02)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(fast_p, 1.0)
                opt.step()
            sched.step()
            if ep % 10 == 0 or ep == 250:
                pv = predict_dataset(m, ra_all[va], 0, domain_id=1, device=device, batch_size=128)
                r2v = summarize_metrics(per_sample_spectral_metrics(pv, ir_all[va]), pv, ir_all[va])["r2"]
                if r2v > best_r2:
                    best_r2 = r2v
                    best_st = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        m.load_state_dict(best_st); m.eval()

        pred0, _, attn = forward_v3_layer_diagnostics(m, torch.from_numpy(X_ra).to(device), target_mode=0, domain_id=1, return_attn=True)
        attn_seeds.append(attn)
        oh_base_int = pred0[has_oh][:, oh_w].mean(axis=1)
        oh_base_max = pred0[has_oh][:, oh_w].max(axis=1)
        for bname, (w0, w1) in source_bands.items():
            X_m = mask_window_smooth(X_ra[has_oh], wn, w0, w1)
            pm = predict_dataset(m, X_m, target_mode=0, domain_id=1, device=device)
            oh_m_int = pm[:, oh_w].mean(axis=1)
            oh_m_max = pm[:, oh_w].max(axis=1)
            causal_drops[bname].append({
                "rel_drop_mean_pct": float((oh_m_int.mean() - oh_base_int.mean()) / (oh_base_int.mean() + 1e-8) * 100.0),
                "rel_drop_max_pct": float((oh_m_max.mean() - oh_base_max.mean()) / (oh_base_max.mean() + 1e-8) * 100.0),
                "per_mol_delta": (oh_m_int - oh_base_int),
            })
        del m; torch.cuda.empty_cache()

    attn_deep = np.mean(attn_seeds, axis=0)[2:].mean(axis=0)
    np.save(V3_CAMP / "analysis/attn_v3_sdbs54_specadapt_oh_pos.npy", attn_deep[has_oh].mean(axis=0).astype(np.float32))
    np.save(V3_CAMP / "analysis/attn_v3_sdbs54_specadapt_oh_neg.npy", attn_deep[~has_oh].mean(axis=0).astype(np.float32))

    attn_stats, causal_summary = {}, {}
    for bname, (w0, w1) in source_bands.items():
        k_band = (tok_wn >= w0) & (tok_wn <= w1)
        mass = attn_deep[:, q_oh, :][:, :, k_band].sum(axis=2).mean(axis=1)
        _, pval = mannwhitneyu(mass[has_oh], mass[~has_oh], alternative="two-sided")
        attn_stats[bname] = {
            "oh_pos_mean": float(mass[has_oh].mean()),
            "oh_neg_mean": float(mass[~has_oh].mean()),
            "ratio_pos_over_neg": float(mass[has_oh].mean() / (mass[~has_oh].mean() + 1e-8)),
            "mwu_p": float(pval),
        }
        d_mean = np.mean([x["per_mol_delta"] for x in causal_drops[bname]], axis=0)
        try:
            _, wp = wilcoxon(d_mean)
        except Exception:
            wp = 1.0
        causal_summary[bname] = {
            "rel_drop_mean_pct_4seed": float(np.mean([x["rel_drop_mean_pct"] for x in causal_drops[bname]])),
            "rel_drop_mean_pct_sd": float(np.std([x["rel_drop_mean_pct"] for x in causal_drops[bname]], ddof=1)) if len(seeds) > 1 else 0.0,
            "rel_drop_max_pct_4seed": float(np.mean([x["rel_drop_max_pct"] for x in causal_drops[bname]])),
            "wilcoxon_p": float(wp),
        }
        print(
            f"  [VT3-SA SDBS-54 {bname:22s}] Attn OH+={attn_stats[bname]['oh_pos_mean']:.4f} vs OH-={attn_stats[bname]['oh_neg_mean']:.4f} "
            f"({attn_stats[bname]['ratio_pos_over_neg']:.2f}x, p={pval:.2e}) | Causal Drop={causal_summary[bname]['rel_drop_mean_pct_4seed']:+.2f}% (p={wp:.2e})",
            flush=True,
        )
    return {"n": int(len(te)), "n_oh": int(has_oh.sum()), "n_seeds": len(seeds), "attention": attn_stats, "causal_masking": causal_summary}


@torch.no_grad()
def benchmark_efficiency(device: str):
    print("\n================ 3. UNIFIED ARCHITECTURE EFFICIENCY BENCHMARK (1024-bin, ISOLATED) ================", flush=True)
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        gpu_name = torch.cuda.get_device_name(0)
        print(f"  Device: {gpu_name}", flush=True)
    else:
        gpu_name = "cpu"
    wn = default_wavenumbers(1024)
    specs = [
        ("VibraTrans-v3 (SF-DiT)", lambda: VibraTransV3(1024, 1024, wn, wn, patch_size=8)),
        ("VibraTrans-v2 (RoPE-DiT)", lambda: VibraTransV2(1024, 1024, patch_size=8)),
        ("Spectral FNO-1D", lambda: SpectralFNO1D(1024, 1024, width=192, modes=36, depth=8)),
        ("Spectral 1D U-Net", lambda: SpectralUNet1D(1024, 1024, base_c=128)),
    ]
    out = {"gpu_name": gpu_name, "models": {}}
    for name, ctor in specs:
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        m = ctor().to(device).eval()
        nparams, _ = count_parameters(m)
        is_vt = hasattr(m, "predict")
        fn = (lambda inp: m.predict(inp, target_mode=2)) if is_vt else (lambda inp: m(inp))

        x256 = torch.rand(256, 1024, device=device)
        x1 = torch.rand(1, 1024, device=device)
        # Warmup (let cuDNN & SDPA pick fastest kernels!)
        for _ in range(15):
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                _ = fn(x256)
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            _ = fn(x256)
        if device == "cuda":
            torch.cuda.synchronize()
            peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        else:
            peak_mb = 0.0

        # Batched throughput (bs=256)
        t0 = time.perf_counter()
        n_iters = 60
        for _ in range(n_iters):
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                _ = fn(x256)
        if device == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        sps = (n_iters * 256) / dt

        # Single-spectrum interactive latency (bs=1)
        for _ in range(10):
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                _ = fn(x1)
        if device == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        for _ in range(50):
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                _ = fn(x1)
        if device == "cuda":
            torch.cuda.synchronize()
        lat1_ms = (time.perf_counter() - t1) / 50.0 * 1000.0

        out["models"][name] = {
            "params": int(nparams),
            "peak_vram_mb_bs256": float(peak_mb),
            "spectra_per_sec_bs256": float(sps),
            "ms_per_spectrum_bs256": float(1000.0 / sps),
            "ms_per_spectrum_bs1": float(lat1_ms),
        }
        print(f"  {name:26s}: params={nparams/1e6:5.2f}M | VRAM(bs=256)={peak_mb:6.1f} MB | {sps:8,.0f} spec/s ({1000/sps:.3f} ms/spec) | bs=1: {lat1_ms:.2f} ms", flush=True)
        del m, x256, x1
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    return out


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    res = {
        "device": device,
        "sfdit_division_of_labor": audit_sfdit_division_of_labor(device),
        "sdbs_oh_mechanism_v3_sa": audit_sdbs_oh_mechanism_v3(device),
        "qm9s_refined_causal": audit_refined_qm9s_causal_conjugation(device),
        "efficiency": benchmark_efficiency(device),
    }
    p = V3_CAMP / "analysis/MECHANISM_AND_EFFICIENCY_V3.json"
    p.write_text(json.dumps(res, indent=2))
    print(f"\n[DONE] Saved {p}", flush=True)


if __name__ == "__main__":
    main()
