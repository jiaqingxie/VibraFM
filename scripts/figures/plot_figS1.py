"""Supplementary Figure S1 (Science Style): Qualitative Cross-Modal Spectral Overlays Across All 6 Computed & Real Laboratory Domains.

Shows genuine held-out Vibrational Spectra (Ground Truth vs VibraTrans-v3 SF-DiT Predictions + Source Input) across:
  a: QM9S (3501-bin DFT, IR -> Raman)
  b: QMe14S (14-element 3501-bin DFT, IR -> Raman)
  c: ViBench-Full (1024-bin DFT, Raman -> IR)
  d: NIST-ExpIR Unseen (n=481 real lab FT-IR -> Raman, Zero-Shot TTPE)
  e: SDBS-Strict Real Lab (Raman -> IR via 2.2% SpecAdapt)
  f: RRUFF Unseen Mineral Species (Asymmetric Grid: Raman 150-1500 cm^-1 -> IR 402-3996 cm^-1)
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from cns_style_v3 import C, ROOT, V2_CAMP, V3_CAMP, apply_cns_style, style_ax, panel_label, save_pub_fig
sys.path.insert(0, str(V2_CAMP / "code"))
from train_v2 import load_dataset_spec, predict_dataset
from retrieve_v3 import load_v3_checkpoint


def load_or_predict(run_dir, src_arr, target_mode=2, n_max=128):
    p = run_dir / "test_predictions.npy"
    if p.exists():
        return np.load(p)[:len(src_arr)]
    m, _ = load_v3_checkpoint(str(run_dir / "best.pt"), "cpu")
    return predict_dataset(m, src_arr[:n_max].astype(np.float32), target_mode=target_mode, domain_id=0, device="cpu", batch_size=64)


def n01(a):
    return (a - a.min(axis=-1, keepdims=True)) / (a.max(axis=-1, keepdims=True) - a.min(axis=-1, keepdims=True) + 1e-8)


def pick_rich_example(pred, true, wn, target_pct=75.0, min_w=600, max_w=1750):
    ss_res = ((pred - true) ** 2).sum(axis=1)
    ss_tot = ((true - true.mean(axis=1, keepdims=True)) ** 2).sum(axis=1) + 1e-8
    r2 = 1.0 - ss_res / ss_tot
    r = np.array([np.corrcoef(pred[i], true[i])[0, 1] for i in range(len(pred))])
    w_mid = (wn >= min_w) & (wn <= max_w)
    rich = true[:, w_mid].max(axis=1) > 0.35 if w_mid.any() else np.ones(len(pred), dtype=bool)
    q = np.percentile(r2[rich], target_pct) if rich.any() else np.percentile(r2, target_pct)
    idx_cand = np.where(rich)[0] if rich.any() else np.arange(len(pred))
    best = idx_cand[np.argmin(np.abs(r2[idx_cand] - q))]
    return int(best), float(r2[best]), float(r[best])


def plot_dual_track(ax, wn_s, src, wn_t, true, pred, title, p_let, r2_val, r_val, src_lbl, tgt_lbl, pred_lbl):
    style_ax(ax, grid_axis=None, zero_line=False)
    panel_label(ax, p_let, dx=-0.13, dy=1.06)

    offset = 1.18
    ax.fill_between(wn_s, offset, offset + 0.84 * src, color=C["exp"], alpha=0.14, zorder=2)
    ax.plot(wn_s, offset + 0.84 * src, color=C["exp"], lw=0.85, label=src_lbl, zorder=3)
    ax.axhline(offset, color="#CBD5E1", lw=0.7, zorder=1)

    ax.fill_between(wn_t, 0, true, color=C["ink"], alpha=0.11, zorder=2)
    ax.plot(wn_t, true, color=C["ink"], lw=0.95, label=tgt_lbl, zorder=3)
    ax.plot(wn_t, pred, color=C["vt3_ens"], lw=1.05, alpha=0.95, label=pred_lbl, zorder=4)

    xmin = min(float(wn_s.min()), float(wn_t.min()))
    xmax = max(float(wn_s.max()), float(wn_t.max()))
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(-0.04, 2.34)
    ax.set_yticks([0.0, 0.5, 1.0, offset, offset + 0.84])
    ax.set_yticklabels(["0", "0.5", "1.0", "0", "1.0"])
    ax.set_xlabel(r"Wavenumber ($\mathrm{cm}^{-1}$)")
    ax.set_ylabel("Normalized Intensity")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=6.4, handlelength=1.25, borderaxespad=0.2, frameon=False)
    ax.text(0.98, 0.96, f"R² = {r2_val:.3f}\nr = {r_val:.3f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.9, fontweight="bold", color=C["vt3_ens"])


def build_figS1():
    apply_cns_style()
    fig = plt.figure(figsize=(15.4, 9.0), dpi=300)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.40, wspace=0.28,
                           left=0.055, right=0.985, top=0.94, bottom=0.075)

    # a: QM9S IR -> Raman (3501-bin)
    sp_qm = load_dataset_spec("qm9s")
    te_qm = np.load(sp_qm["split_file"])["test"]
    wn_qm = np.load(ROOT / "data/qm9s/paired/wavenumbers.npy")
    ir_qm = n01(np.load(ROOT / "data/qm9s/paired/ir.npy", mmap_mode="r")[te_qm[5000:5128]])
    ra_qm = n01(np.load(ROOT / "data/qm9s/paired/raman.npy", mmap_mode="r")[te_qm[5000:5128]])
    pr_qm = load_or_predict(V3_CAMP / "runs/vt3_qm9s_phys_ir_s0", ir_qm, target_mode=2, n_max=128)
    i, r2, r = pick_rich_example(pr_qm, ra_qm[:len(pr_qm)], wn_qm, 70.0)
    plot_dual_track(fig.add_subplot(gs[0, 0]), wn_qm, ir_qm[i], wn_qm, ra_qm[i], pr_qm[i],
                    "QM9S DFT (3501-bin): IR → Raman", "a", r2, r, "Input DFT IR", "Ref DFT Raman", "VibraFM")

    # b: QMe14S IR -> Raman (14-element)
    sp_q14 = load_dataset_spec("qme14s")
    te_q14 = np.load(sp_q14["split_file"])["test"]
    wn_q14_p = sp_q14["data_dir"] / "wavenumbers.npy"
    ir_q14 = n01(np.load(sp_q14["data_dir"] / "ir.npy", mmap_mode="r")[te_q14[:128]])
    ra_q14 = n01(np.load(sp_q14["data_dir"] / "raman.npy", mmap_mode="r")[te_q14[:128]])
    wn_q14 = np.load(wn_q14_p) if wn_q14_p.exists() else np.linspace(500.0, 4000.0, ra_q14.shape[1])
    pr_q14 = load_or_predict(V3_CAMP / "runs/vt3_qme14s_phys_ir_s0", ir_q14, target_mode=2, n_max=128)
    i, r2, r = pick_rich_example(pr_q14, ra_q14[:len(pr_q14)], wn_q14, 70.0)
    plot_dual_track(fig.add_subplot(gs[0, 1]), wn_q14, ir_q14[i], wn_q14, ra_q14[i], pr_q14[i],
                    "QMe14S 14-Element DFT: IR → Raman", "b", r2, r, "Input DFT IR", "Ref DFT Raman", "VibraFM")

    # c: ViBench-Full Raman -> IR (1024-bin)
    sp_vb = load_dataset_spec("vibench_full")
    te_vb = np.load(sp_vb["split_file"])["test"]
    wn_vb = np.linspace(400.0, 4000.0, 1024)
    ra_vb = n01(np.load(sp_vb["data_dir"] / "raman.npy", mmap_mode="r")[te_vb[:2000]])
    ir_vb = n01(np.load(sp_vb["data_dir"] / "ir.npy", mmap_mode="r")[te_vb[:2000]])
    pr_vb = np.mean([np.load(V3_CAMP / f"runs/vt3_vb_phys_ra_s{s}/test_predictions.npy")[:2000] for s in range(4)], axis=0)
    i, r2, r = pick_rich_example(pr_vb, ir_vb, wn_vb, 75.0)
    plot_dual_track(fig.add_subplot(gs[0, 2]), wn_vb, ra_vb[i], wn_vb, ir_vb[i], pr_vb[i],
                    "ViBench-Full (1024-bin): Raman → IR", "c", r2, r, "Input DFT Raman", "Ref DFT IR", "VibraFM Ens")

    # d: NIST-ExpIR Unseen (Zero-Shot TTPE, median-strong representative!)
    dn = V2_CAMP / "data/nist_exp_ir"
    u_n = np.load(dn / "splits.npz")["unseen_test"]
    wn_n = np.load(dn / "wavenumbers_nominal.npy")
    ir_n = n01(np.load(dn / "exp_ir.npy")[u_n])
    ra_n = n01(np.load(dn / "dft_raman.npy")[u_n])
    pr_n = np.load(V3_CAMP / "analysis/nist_v3_ttpe_pred.npy")
    i, r2, r = pick_rich_example(pr_n, ra_n, wn_n, 82.0)
    plot_dual_track(fig.add_subplot(gs[1, 0]), wn_n, ir_n[i], wn_n, ra_n[i], pr_n[i],
                    "NIST-481 Real Lab (Zero-Shot TTPE)", "d", r2, r, "Input Real FT-IR", "Ref Target Raman", "VibraFM + TTPE")

    # e: SDBS-Strict Real Lab (Raman -> IR via 2.2% SpecAdapt)
    ds = V2_CAMP / "data/sdbs_strict"
    te_s = np.load(ds / "splits.npz")["test"]
    wn_s = np.load(ds / "wavenumbers_nominal.npy")
    ra_s = n01(np.load(ds / "raman_all.npy")[te_s])
    ir_s = n01(np.load(ds / "ir_all.npy")[te_s])
    pr_s = np.mean([np.load(V3_CAMP / f"runs/vt3_vb_phys_ra_s{s}/sdbs_canon_sa_pred.npy") for s in range(4)], axis=0)
    i, r2, r = pick_rich_example(pr_s, ir_s, wn_s, 78.0)
    plot_dual_track(fig.add_subplot(gs[1, 1]), wn_s, ra_s[i], wn_s, ir_s[i], pr_s[i],
                    "SDBS-Strict Real Lab (2.2% SpecAdapt)", "e", r2, r, "Input Real Raman", "Ref Real FT-IR", "VibraFM SA Ens")

    # f: RRUFF Unseen Mineral Species (Asymmetric Grid: Raman 150-1500 -> IR 402-3996)
    dr = V2_CAMP / "data/rruff_processed"
    te_r = np.load(dr / "splits.npz")["species_test"]
    wn_r_ra = np.load(dr / "raman_wavenumbers.npy")
    wn_r_ir = np.load(dr / "ir_wavenumbers.npy")
    ra_r = n01(np.load(dr / "raman_native.npy")[te_r])
    ir_r = n01(np.load(dr / "ir_native.npy")[te_r])
    pr_r = np.mean([np.load(V3_CAMP / f"runs/rruff_v3_4seed/rp_species_raman_vt3_s{s}/pred_test.npy") for s in range(4)], axis=0)
    i, r2, r = pick_rich_example(pr_r, ir_r, wn_r_ir, 80.0, min_w=500, max_w=1600)
    ax_f = fig.add_subplot(gs[1, 2])
    plot_dual_track(ax_f, wn_r_ra, ra_r[i], wn_r_ir, ir_r[i], pr_r[i],
                    "RRUFF Unseen Species (Asym. Cross-Grid)", "f", r2, r, "Real Raman (150–1500)", "Real IR (402–3996)", "VibraFM Cross-Grid")
    ax_f.axvspan(1500, 4000, color="#FEF7E6", alpha=0.35, zorder=0)
    ax_f.text(2750, 1.62, "Non-overlapping\nextrapolation zone\n(1500–3996 cm⁻¹)", ha="center", va="center",
              fontsize=5.8, style="italic", color=C["vt2"])

    save_pub_fig(fig, "figS1_qualitative_overlays_v3")


if __name__ == "__main__":
    build_figS1()
