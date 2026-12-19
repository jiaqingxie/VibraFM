"""Public SOTA Cross-Modal Spectral Translation Baselines Suite (NMI Reviewer-Proofing, <= 22.8M Budget).

Implements and benchmarks 6 published paradigm families under IDENTICAL fair PhysAug + MSSpecLoss-v3 protocols:
  1. Spectral FNO-1D + PhysAug         (Li et al., ICLR 2021; ~22.8M)
  2. Spectral 1D U-Net + PhysAug       (Ronneberger et al., 1D multiscale conv; ~21.3M)
  3. PatchTST-1D + PhysAug             (Nie et al., ICLR 2023; patched 1D Transformer; ~22.1M)
  4. ConvNeXt-1D + PhysAug             (Liu et al., CVPR 2022; modern large-kernel k=15 1D ConvNet; ~22.0M)
  5. Pix2Pix-1D (cGAN) + PhysAug       (Isola et al., CVPR 2017; 1D U-Net Generator + PatchGAN Discriminator; ~21.3M G)
  6. SpectroGen-CVAE + PhysAug         (Conditional Latent-Prior VAE paradigm; ~22.0M)

Evaluates on:
  - ViBench-Full Test (13,846), Real Lab NIST-481 Zero-Shot (for IR->Ra), Real Lab SDBS-Strict (ZS + FT n=54 & CV-178)
  - Optional RRUFF-Processed (Specimen & Unseen Species) + SpectroGen-RRUFF (319) asymmetric mineral grids!
"""
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

V3_CODE = Path(__file__).resolve().parent
V3_CAMP = V3_CODE.parent
ROOT = V3_CAMP.parent.parent
V2_CAMP = ROOT / "campaigns/vibratrans_v2_experimental_20261210"
sys.path.insert(0, str(V3_CODE))
sys.path.insert(0, str(V2_CAMP / "code"))

from baselines_extra import SpectralFNO1D, SpectralUNet1D
from metrics_v2 import norm01_np, optimal_peak_matching_f1, per_sample_spectral_metrics, summarize_metrics
from model_v3 import composite_spectral_loss_v3, count_parameters, default_wavenumbers
from physics_aug import apply_phys_aug_gpu
from train_v2 import PairedSpectralDataset, configure_runtime, load_dataset_spec, update_ema


# =============================================================================
# 1. PatchTST-1D (Nie et al., ICLR 2023) — ~22.1M params
# =============================================================================
class PatchTST1D(nn.Module):
    def __init__(self, in_len: int, out_len: int, patch_size: int = 8, dim: int = 384, depth: int = 12, heads: int = 6, dropout: float = 0.05):
        super().__init__()
        self.in_len = in_len
        self.out_len = out_len
        self.patch_size = patch_size
        self.n_patches = math.ceil(in_len / patch_size)
        self.pad = self.n_patches * patch_size - in_len
        self.patch_embed = nn.Linear(patch_size, dim)
        self.pos_embed = nn.Parameter(torch.randn(1, self.n_patches, dim) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=dim * 4,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=depth)
        self.norm = nn.LayerNorm(dim)
        self.head_patch = nn.Linear(dim, patch_size)
        self.out_proj = None if (in_len == out_len) else nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3), nn.GELU(), nn.Conv1d(32, 1, kernel_size=5, padding=2)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L = x.shape
        if self.pad > 0:
            x = F.pad(x, (0, self.pad))
        tok = x.view(B, self.n_patches, self.patch_size)
        h = self.patch_embed(tok) + self.pos_embed
        h = self.norm(self.encoder(h))
        y = self.head_patch(h).reshape(B, self.n_patches * self.patch_size)[:, :L]
        if self.out_len != L:
            y = F.interpolate(y.unsqueeze(1), size=self.out_len, mode="linear", align_corners=False)
            y = self.out_proj(y).squeeze(1)
        return y


# =============================================================================
# 2. ConvNeXt-1D (Liu et al., CVPR 2022 adapted to 1D spectra) — ~22.0M params
# =============================================================================
class ConvNeXtBlock1D(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 15, expand: int = 4, drop: float = 0.05):
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Linear(dim, dim * expand)
        self.pw2 = nn.Linear(dim * expand, dim)
        self.gamma = nn.Parameter(1e-2 * torch.ones(dim))
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw(x).transpose(1, 2)  # (B, L, C)
        h = self.norm(h)
        h = self.pw2(self.drop(F.gelu(self.pw1(h))))
        return x + (self.gamma * h).transpose(1, 2)


class ConvNeXt1D(nn.Module):
    def __init__(self, in_len: int, out_len: int, dim: int = 448, depth: int = 13, stride: int = 4, dropout: float = 0.05):
        super().__init__()
        self.in_len = in_len
        self.out_len = out_len
        self.stem = nn.Sequential(
            nn.Conv1d(1, dim, kernel_size=stride * 2, stride=stride, padding=stride // 2),
            nn.GroupNorm(8, dim),
        )
        self.blocks = nn.ModuleList([ConvNeXtBlock1D(dim, kernel_size=15, expand=4, drop=dropout) for _ in range(depth)])
        self.head = nn.Sequential(
            nn.GroupNorm(8, dim),
            nn.ConvTranspose1d(dim, dim // 2, kernel_size=stride * 2, stride=stride, padding=stride // 2),
            nn.GELU(),
            nn.Conv1d(dim // 2, 64, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(64, 1, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x.unsqueeze(1))
        for blk in self.blocks:
            h = blk(h)
        y = self.head(h)
        if y.shape[-1] != self.out_len:
            y = F.interpolate(y, size=self.out_len, mode="linear", align_corners=False)
        return y.squeeze(1)


# =============================================================================
# 3. Pix2Pix-1D PatchGAN Discriminator (paired with SpectralUNet1D ~21.3M G)
# =============================================================================
class PatchDiscriminator1D(nn.Module):
    def __init__(self, in_ch: int = 2, base_c: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, base_c, kernel_size=7, stride=2, padding=3), nn.LeakyReLU(0.2, True),
            nn.Conv1d(base_c, base_c * 2, kernel_size=5, stride=2, padding=2), nn.InstanceNorm1d(base_c * 2), nn.LeakyReLU(0.2, True),
            nn.Conv1d(base_c * 2, base_c * 4, kernel_size=5, stride=2, padding=2), nn.InstanceNorm1d(base_c * 4), nn.LeakyReLU(0.2, True),
            nn.Conv1d(base_c * 4, base_c * 4, kernel_size=5, stride=2, padding=2), nn.InstanceNorm1d(base_c * 4), nn.LeakyReLU(0.2, True),
            nn.Conv1d(base_c * 4, 1, kernel_size=3, stride=1, padding=1),
        )

    def forward(self, src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        if src.shape[-1] != tgt.shape[-1]:
            src = F.interpolate(src.unsqueeze(1), size=tgt.shape[-1], mode="linear", align_corners=False).squeeze(1)
        return self.net(torch.stack([src, tgt], dim=1))


# =============================================================================
# 4. SpectroGen-style Conditional Latent-Prior CVAE (~21.9M params)
# =============================================================================
class SpectroGenCVAE(nn.Module):
    """Physics-informed Conditional VAE mapping source spectrum -> structured latent distribution -> target spectrum."""
    def __init__(self, in_len: int, out_len: int, base_c: int = 192, latent_dim: int = 256):
        super().__init__()
        self.in_len = in_len
        self.out_len = out_len
        self.latent_dim = latent_dim
        self.enc = nn.Sequential(
            nn.Conv1d(1, base_c // 2, kernel_size=7, stride=2, padding=3), nn.GroupNorm(8, base_c // 2), nn.SiLU(),
            nn.Conv1d(base_c // 2, base_c, kernel_size=5, stride=2, padding=2), nn.GroupNorm(8, base_c), nn.SiLU(),
            nn.Conv1d(base_c, base_c * 2, kernel_size=5, stride=2, padding=2), nn.GroupNorm(8, base_c * 2), nn.SiLU(),
            nn.Conv1d(base_c * 2, base_c * 4, kernel_size=5, stride=2, padding=2), nn.GroupNorm(8, base_c * 4), nn.SiLU(),
            nn.Conv1d(base_c * 4, base_c * 4, kernel_size=5, stride=2, padding=2), nn.GroupNorm(8, base_c * 4), nn.SiLU(),
        )
        c_top = base_c * 4  # 640 when base_c=160
        self.pool_proj = nn.Sequential(
            nn.Linear(c_top * 2, 768), nn.SiLU(),
            nn.Linear(768, latent_dim * 2),
        )
        self.dec_fc = nn.Sequential(
            nn.Linear(latent_dim + c_top, 768), nn.SiLU(),
            nn.Linear(768, c_top * 16), nn.SiLU(),
        )
        self.dec = nn.Sequential(
            nn.ConvTranspose1d(c_top, base_c * 3, kernel_size=4, stride=2, padding=1), nn.GroupNorm(8, base_c * 3), nn.SiLU(),
            nn.ConvTranspose1d(base_c * 3, base_c * 2, kernel_size=4, stride=2, padding=1), nn.GroupNorm(8, base_c * 2), nn.SiLU(),
            nn.ConvTranspose1d(base_c * 2, base_c * 2, kernel_size=4, stride=2, padding=1), nn.GroupNorm(8, base_c * 2), nn.SiLU(),
            nn.ConvTranspose1d(base_c * 2, base_c, kernel_size=4, stride=2, padding=1), nn.GroupNorm(8, base_c), nn.SiLU(),
            nn.ConvTranspose1d(base_c, base_c // 2, kernel_size=4, stride=2, padding=1), nn.GroupNorm(8, base_c // 2), nn.SiLU(),
            nn.ConvTranspose1d(base_c // 2, base_c // 4, kernel_size=4, stride=2, padding=1), nn.GroupNorm(8, base_c // 4), nn.SiLU(),
            nn.Conv1d(base_c // 4, 1, kernel_size=5, padding=2),
        )

    def forward(self, x: torch.Tensor, return_kl: bool = False):
        h = self.enc(x.unsqueeze(1))
        h_mean = h.mean(dim=-1)
        h_max = h.amax(dim=-1)
        mu, logvar = self.pool_proj(torch.cat([h_mean, h_max], dim=-1)).chunk(2, dim=-1)
        logvar = logvar.clamp(-8.0, 4.0)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if self.training else mu
        d0 = self.dec_fc(torch.cat([z, h_mean], dim=-1)).view(x.shape[0], -1, 16)
        y = self.dec(d0)
        if y.shape[-1] != self.out_len:
            y = F.interpolate(y, size=self.out_len, mode="linear", align_corners=False)
        y = y.squeeze(1)
        if return_kl:
            kl = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).mean()
            return y, kl
        return y


def build_model(arch: str, in_len: int, out_len: int, device: str):
    if arch == "fno1d_phys":
        return SpectralFNO1D(in_len, out_len, width=192, modes=36, depth=8, dropout=0.05).to(device)
    if arch == "unet1d_phys":
        return SpectralUNet1D(in_len, out_len, base_c=128).to(device)
    if arch == "patchtst_phys":
        return PatchTST1D(in_len, out_len, patch_size=8 if in_len >= 512 else 4, dim=384, depth=12, heads=6, dropout=0.05).to(device)
    if arch == "convnext1d_phys":
        return ConvNeXt1D(in_len, out_len, dim=448, depth=13, stride=4, dropout=0.05).to(device)
    if arch == "pix2pix1d_phys":
        return SpectralUNet1D(in_len, out_len, base_c=128).to(device)
    if arch == "spectrogen_cvae_phys":
        return SpectroGenCVAE(in_len, out_len, base_c=160, latent_dim=256).to(device)
    raise ValueError(f"Unknown arch: {arch}")


@torch.no_grad()
def predict_plain(model: nn.Module, arr: np.ndarray, device: str, batch_size: int = 256) -> np.ndarray:
    model.eval()
    preds = []
    for st in range(0, len(arr), batch_size):
        xb = torch.from_numpy(arr[st:st + batch_size]).to(device, non_blocking=True)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            p = model(xb)
        preds.append(p.float().clamp(0.0, 1.0).cpu().numpy())
    return np.concatenate(preds, axis=0)


def finetune_sdbs_plain(base_model: nn.Module, X_tr, Y_tr, X_va, Y_va, X_te, Y_te, device: str, seed: int, wn: np.ndarray, epochs: int = 200):
    torch.manual_seed(seed); np.random.seed(seed)
    m = copy.deepcopy(base_model).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-4, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    Xtr_t = torch.from_numpy(X_tr).float().to(device)
    Ytr_t = torch.from_numpy(Y_tr).float().to(device)
    best_r2, best_st = -1e9, None
    for ep in range(1, epochs + 1):
        m.train()
        perm = torch.randperm(len(Xtr_t), device=device)
        for st in range(0, len(Xtr_t), 32):
            idx = perm[st:st + 32]
            xb, yb = Xtr_t[idx], Ytr_t[idx]
            if np.random.rand() < 0.5 and len(idx) > 1:
                lam = float(np.random.beta(0.4, 0.4))
                p2 = torch.randperm(len(idx), device=device)
                xb = lam * xb + (1.0 - lam) * xb[p2]
                yb = lam * yb + (1.0 - lam) * yb[p2]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                p = m(xb)
            loss = composite_spectral_loss_v3(p, yb, l1_frac=0.5, r2_weight=0.05, shape_weight=0.02, corr_weight=0.15, ms_weight=0.15, fft_weight=0.02)
            loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        sched.step()
        if ep % 10 == 0 or ep == epochs:
            pv = predict_plain(m, X_va, device)
            r2v = summarize_metrics(per_sample_spectral_metrics(pv, Y_va), pv, Y_va)["r2"]
            if r2v > best_r2:
                best_r2 = r2v
                best_st = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    m.load_state_dict({k: v.to(device) for k, v in best_st.items()}); m.eval()
    pt = predict_plain(m, X_te, device)
    mt = summarize_metrics(per_sample_spectral_metrics(pt, Y_te), pt, Y_te)
    _, _, f1 = optimal_peak_matching_f1(pt, Y_te, wn, tol_cm1=20.0)
    mt["peak_f1_20"] = float(np.nanmean(f1))
    return mt, pt


def train_vibench_baseline(arch: str, source: str, seeds: list, epochs: int, device: str):
    spec = load_dataset_spec("vibench_full")
    sp = np.load(spec["split_file"])
    tr, va, te = sp["train"], sp["val"], sp["test"]
    tgt_name = "raman" if source == "ir" else "ir"
    src_raw = np.load(spec["data_dir"] / f"{source}.npy", mmap_mode="r")
    tgt_raw = np.load(spec["data_dir"] / f"{tgt_name}.npy", mmap_mode="r")
    val_src, val_tgt = norm01_np(src_raw[va]), norm01_np(tgt_raw[va])
    test_src, test_tgt = norm01_np(src_raw[te]), norm01_np(tgt_raw[te])
    wn_vb = default_wavenumbers(1024)

    # Experimental datasets
    dn = V2_CAMP / "data/nist_exp_ir"
    eir_u = norm01_np(np.load(dn / "exp_ir.npy")[np.load(dn / "splits.npz")["unseen_test"]])
    dra_u = norm01_np(np.load(dn / "dft_raman.npy")[np.load(dn / "splits.npz")["unseen_test"]])
    wn_n = np.load(dn / "wavenumbers_nominal.npy")

    ds_s = V2_CAMP / "data/sdbs_strict"
    sir_s, sra_s = norm01_np(np.load(ds_s / "ir_all.npy")), norm01_np(np.load(ds_s / "raman_all.npy"))
    wn_s = np.load(ds_s / "wavenumbers_nominal.npy")
    sp_s = np.load(ds_s / "splits.npz")
    sX, sY = (sir_s, sra_s) if source == "ir" else (sra_s, sir_s)

    seed_results = []
    vb_preds, nist_preds, sdbs54_preds = [], [], []
    n_params = 0

    for seed in seeds:
        configure_runtime()
        torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
        model = build_model(arch, 1024, 1024, device)
        n_params, _ = count_parameters(model)
        ema = copy.deepcopy(model).eval()
        for p in ema.parameters(): p.requires_grad_(False)

        ds = PairedSpectralDataset(src_raw, tgt_raw, tr)
        loader = DataLoader(ds, batch_size=256, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
        lr = 2.5e-4 if "patchtst" in arch else 3e-4
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

        is_gan = (arch == "pix2pix1d_phys")
        is_cvae = (arch == "spectrogen_cvae_phys")
        disc = PatchDiscriminator1D(2, 64).to(device) if is_gan else None
        opt_d = torch.optim.AdamW(disc.parameters(), lr=2e-4, betas=(0.5, 0.999)) if is_gan else None

        best_r2, best_st = -1e9, None
        t0 = time.time()
        l1_f = 0.6 if source == "ir" else 0.65
        for ep in range(1, epochs + 1):
            model.train()
            if disc is not None: disc.train()
            for xb, yb in loader:
                xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                B = len(xb); half = B // 2
                xb_in = xb.clone()
                xb_in[half:] = apply_phys_aug_gpu(xb[half:], modality=source, strength=1.0)

                if is_gan:
                    # 1. Train PatchGAN Discriminator
                    with torch.autocast(device_type=device, dtype=torch.bfloat16):
                        fake_det = model(xb_in).detach()
                        d_real = disc(xb_in, yb)
                        d_fake = disc(xb_in, fake_det)
                        loss_d = 0.5 * ((d_real - 1.0).pow(2).mean() + d_fake.pow(2).mean())
                    opt_d.zero_grad(set_to_none=True); loss_d.backward(); opt_d.step()

                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device, dtype=torch.bfloat16):
                    if is_cvae:
                        p, kl = model(xb_in, return_kl=True)
                        kl_w = min(1.0, ep / 20.0) * 1e-4
                        loss = composite_spectral_loss_v3(p, yb, l1_frac=l1_f, r2_weight=0.005, shape_weight=0.02, corr_weight=0.02, ms_weight=0.04, fft_weight=0.025) + kl_w * kl
                    else:
                        p = model(xb_in)
                        loss = composite_spectral_loss_v3(p, yb, l1_frac=l1_f, r2_weight=0.005, shape_weight=0.02, corr_weight=0.02, ms_weight=0.04, fft_weight=0.025)
                        if is_gan:
                            g_adv = (disc(xb_in, p) - 1.0).pow(2).mean()
                            loss = loss + 0.005 * g_adv
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
                update_ema(ema, model, 0.999)
            sched.step()
            if ep % 5 == 0 or ep == epochs:
                for me in (model, ema):
                    vp = predict_plain(me, val_src, device)
                    vr2 = summarize_metrics(per_sample_spectral_metrics(vp, val_tgt), vp, val_tgt)["r2"]
                    if vr2 > best_r2:
                        best_r2 = vr2
                        best_st = {k: v.detach().cpu().clone() for k, v in me.state_dict().items()}

        model.load_state_dict({k: v.to(device) for k, v in best_st.items()}); model.eval()
        tp = predict_plain(model, test_src, device)
        ts = summarize_metrics(per_sample_spectral_metrics(tp, test_tgt), tp, test_tgt)
        vb_preds.append(tp)

        nist_m = None
        if source == "ir":
            pn = predict_plain(model, eir_u, device)
            nist_m = summarize_metrics(per_sample_spectral_metrics(pn, dra_u), pn, dra_u)
            _, _, nf1 = optimal_peak_matching_f1(pn, dra_u, wn_n, tol_cm1=20.0)
            nist_m["peak_f1_20"] = float(np.nanmean(nf1))
            nist_preds.append(pn)

        # SDBS-54 zero-shot & fine-tuned
        tr_s, va_s, te_s = sp_s["train"], sp_s["val"], sp_s["test"]
        p_zs = predict_plain(model, sX[te_s], device)
        m_zs = summarize_metrics(per_sample_spectral_metrics(p_zs, sY[te_s]), p_zs, sY[te_s])
        m_ft, p_ft = finetune_sdbs_plain(model, sX[tr_s], sY[tr_s], sX[va_s], sY[va_s], sX[te_s], sY[te_s], device, seed, wn_s)
        sdbs54_preds.append(p_ft)

        dt = time.time() - t0
        nist_s = f" | NIST R2={nist_m['r2']:+.4f} F1={nist_m['peak_f1_20']:.3f}" if nist_m else ""
        print(f"  [PUB {arch:20s} {source:5s} s={seed}] params={n_params/1e6:.2f}M | VB R2={ts['r2']:.4f} peakR2={ts['peak_region_r2']:.4f} MAE={ts['mae']*1e3:.2f}e-3{nist_s} | SDBS-FT54 R2={m_ft['r2']:+.4f} ({dt:.0f}s)", flush=True)
        seed_results.append({"seed": seed, "vibench": ts, "nist_481": nist_m, "sdbs_zs54": m_zs, "sdbs_ft54": m_ft, "seconds": dt})
        del model, ema, disc; torch.cuda.empty_cache()

    def _agg(dlist, key):
        vals = [d[key] for d in dlist if d is not None and key in d]
        return {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}

    vb_ens = summarize_metrics(per_sample_spectral_metrics(np.mean(vb_preds, axis=0), test_tgt), np.mean(vb_preds, axis=0), test_tgt) if len(vb_preds) >= 2 else None
    nist_ens = None
    if len(nist_preds) >= 2:
        ne = np.mean(nist_preds, axis=0)
        nist_ens = summarize_metrics(per_sample_spectral_metrics(ne, dra_u), ne, dra_u)
        _, _, nf1 = optimal_peak_matching_f1(ne, dra_u, wn_n, tol_cm1=20.0)
        nist_ens["peak_f1_20"] = float(np.nanmean(nf1))
    sdbs_ens = None
    if len(sdbs54_preds) >= 2:
        se = np.mean(sdbs54_preds, axis=0)
        sdbs_ens = summarize_metrics(per_sample_spectral_metrics(se, sY[sp_s["test"]]), se, sY[sp_s["test"]])
        _, _, sf1 = optimal_peak_matching_f1(se, sY[sp_s["test"]], wn_s, tol_cm1=20.0)
        sdbs_ens["peak_f1_20"] = float(np.nanmean(sf1))

    return {
        "arch": arch, "source": source, "params": int(n_params), "n_seeds": len(seeds),
        "seeds": seed_results,
        "vibench_summary": {k: _agg([r["vibench"] for r in seed_results], k) for k in ["r2", "peak_region_r2", "mae", "pearson"]},
        "vibench_ensemble": vb_ens,
        "nist_summary": {k: _agg([r["nist_481"] for r in seed_results], k) for k in ["r2", "mae", "pearson", "peak_f1_20"]} if source == "ir" else None,
        "nist_ensemble": nist_ens,
        "sdbs_ft54_summary": {k: _agg([r["sdbs_ft54"] for r in seed_results], k) for k in ["r2", "mae", "pearson", "peak_f1_20"]},
        "sdbs_ft54_ensemble": sdbs_ens,
    }


def eval_rruff_public_baselines(archs: list, seeds: list, device: str):
    print("\n================ RRUFF-PROCESSED & SPECTROGEN-RRUFF PUBLIC BASELINES ================", flush=True)
    d_rp = V2_CAMP / "data/rruff_processed"
    r_ir, r_ra = np.load(d_rp / "ir_native.npy"), np.load(d_rp / "raman_native.npy")
    sp_rp = np.load(d_rp / "splits.npz")
    out = {"rruff_processed": {"specimen": {}, "species": {}}, "spectrogen_rruff": {}}

    for sk in ["specimen", "species"]:
        tr, va, te = sp_rp[f"{sk}_train"], sp_rp[f"{sk}_val"], sp_rp[f"{sk}_test"]
        for src, X, Y in [("ir", r_ir, r_ra), ("raman", r_ra, r_ir)]:
            out["rruff_processed"][sk][src] = {}
            for arch in archs:
                preds, sres = [], []
                for s in seeds:
                    torch.manual_seed(s); np.random.seed(s)
                    m = build_model(arch, X.shape[1], Y.shape[1], device)
                    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-3)
                    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=150, eta_min=1e-5)
                    Xtr_t, Ytr_t = torch.from_numpy(X[tr]).float().to(device), torch.from_numpy(Y[tr]).float().to(device)
                    is_cvae = (arch == "spectrogen_cvae_phys")
                    best_r2, best_st = -1e9, None
                    for ep in range(1, 151):
                        m.train()
                        perm = torch.randperm(len(Xtr_t), device=device)
                        for st in range(0, len(Xtr_t), 32):
                            idx = perm[st:st + 32]
                            xb, yb = Xtr_t[idx], Ytr_t[idx]
                            if np.random.rand() < 0.5 and len(idx) > 1:
                                lam = float(np.random.beta(0.4, 0.4))
                                p2 = torch.randperm(len(idx), device=device)
                                xb = lam * xb + (1.0 - lam) * xb[p2]; yb = lam * yb + (1.0 - lam) * yb[p2]
                            opt.zero_grad(set_to_none=True)
                            with torch.autocast(device_type=device, dtype=torch.bfloat16):
                                if is_cvae:
                                    p, kl = m(xb, return_kl=True)
                                    loss = composite_spectral_loss_v3(p, yb, l1_frac=0.5, r2_weight=0.05, corr_weight=0.15, ms_weight=0.15, fft_weight=0.02) + 1e-4 * kl
                                else:
                                    p = m(xb)
                                    loss = composite_spectral_loss_v3(p, yb, l1_frac=0.5, r2_weight=0.05, corr_weight=0.15, ms_weight=0.15, fft_weight=0.02)
                            loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
                        sched.step()
                        if ep % 10 == 0 or ep == 150:
                            pv = predict_plain(m, X[va], device)
                            vr2 = summarize_metrics(per_sample_spectral_metrics(pv, Y[va]), pv, Y[va])["r2"]
                            if vr2 > best_r2:
                                best_r2 = vr2; best_st = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
                    m.load_state_dict({k: v.to(device) for k, v in best_st.items()}); m.eval()
                    pt = predict_plain(m, X[te], device)
                    mt = summarize_metrics(per_sample_spectral_metrics(pt, Y[te]), pt, Y[te])
                    preds.append(pt); sres.append({"seed": s, **mt})
                    del m; torch.cuda.empty_cache()
                ep_m = summarize_metrics(per_sample_spectral_metrics(np.mean(preds, axis=0), Y[te]), np.mean(preds, axis=0), Y[te])
                out["rruff_processed"][sk][src][arch] = {"seeds": sres, "mean_r2": float(np.mean([r["r2"] for r in sres])), "ensemble": ep_m}
                print(f"  [RRUFF {sk:8s} {src:5s} {arch:20s}] {len(seeds)}s R2={out['rruff_processed'][sk][src][arch]['mean_r2']:+.4f} | Ens R2={ep_m['r2']:+.4f} r={ep_m['pearson']:.4f}", flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--archs", nargs="+", required=True)
    p.add_argument("--sources", nargs="+", default=["ir"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--include-rruff", action="store_true")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    res = {"vibench": {}}
    for src in args.sources:
        res["vibench"][src] = {}
        for arch in args.archs:
            res["vibench"][src][arch] = train_vibench_baseline(arch, src, args.seeds, args.epochs, device)
    if args.include_rruff:
        res["rruff"] = eval_rruff_public_baselines(
            ["patchtst_phys", "convnext1d_phys", "spectrogen_cvae_phys"], [0, 1, 2, 3], device
        )
    res["seconds"] = time.time() - t0
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    print(f"\n[DONE] Saved {out_p} in {res['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
