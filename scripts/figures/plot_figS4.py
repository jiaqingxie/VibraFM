"""Generate publication-grade Supplementary Figure S4 (`figS4_ufp_universality_sdbs_v3.pdf`):
  a) SDBS-178 real paired FT-IR -> real Raman fold-weighted risk-retention MAE curves
     (3 independent single-model Bidir-VibraFM seeds: u_FP vs u_cyc vs mean_pred y_bar,
      plus separate 4-seed unidirectional ensemble sigma_ens & Oracle).
  b) SDBS-178 real paired Raman -> real FT-IR fold-weighted risk-retention MAE curves.
  c) Zero-retraining cross-backbone u_FP universality on full ViBench-Full (n=13,846, FP32)
     across 1D U-Net, Spectral FNO-1D, RoPE-only V2, VibraFM Directional, and Bidir-VibraFM.
  d) Real experimental cross-backbone & applicability-boundary audit across NIST-481 (4 seeds),
     SDBS-178 (3 seeds), and asymmetric RRUFF minerals (4 seeds).
"""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

V3_CAMP = Path(__file__).resolve().parent.parent
ANALYSIS = V3_CAMP / "analysis"
FIG_DIR = V3_CAMP / "figures"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.0,
    "axes.titlesize": 8.8,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 6.9,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_TEAL = "#0072B2"    # u_FP (Nature blue)
C_RED = "#D55E00"     # u_cyc (vermilion)
C_AMBER = "#E69F00"   # mean_pred y_bar (amber)
C_NAVY = "#3B2F63"    # 4-seed ensemble sigma_ens (deep violet-navy)
C_GRAY = "#6C757D"    # Oracle / neutral


def compute_oracle_fold_curve(oof_npz, direction: str, ret_pcts: list) -> np.ndarray:
    """Compute 3-seed mean fold-weighted oracle MAE curve on exact same single-model predictions."""
    import sys
    ROOT = V3_CAMP.parent.parent
    V2_CAMP = ROOT / "campaigns/vibratrans_v2_experimental_20261210"
    sys.path.insert(0, str(V2_CAMP / "code"))
    from metrics_v2 import norm01_np

    ds = V2_CAMP / "data/sdbs_strict"
    sir = norm01_np(np.load(ds / "ir_all.npy"))
    sra = norm01_np(np.load(ds / "raman_all.npy"))
    rows = oof_npz["strict_rows"]
    fids = oof_npz["fold_ids"]
    y_true = sra[rows] if direction == "ir_to_ra" else sir[rows]
    pref = "i2r" if direction == "ir_to_ra" else "r2i"

    seed_curves = []
    for s in [0, 1, 2]:
        yh = oof_npz[f"s{s}_{pref}_yhat"]
        mae = np.mean(np.abs(yh - y_true), axis=1)
        vals = []
        for pct in ret_pcts:
            frac = pct / 100.0
            tot_e, tot_k = 0.0, 0
            for f in range(5):
                mf = mae[fids == f]
                kf = len(mf) if frac >= 0.999 else max(1, int(round(frac * len(mf))))
                tot_e += float(np.sort(mf)[:kf].sum())
                tot_k += kf
            vals.append(tot_e / tot_k)
        seed_curves.append(vals)
    return np.mean(seed_curves, axis=0)


def plot_sdbs_panel(ax, sdbs_json, oof_npz, direction: str, panel_tag: str, title: str):
    ret_pcts = [10 + 5 * i for i in range(19)]  # 10..100
    x = np.array(ret_pcts, dtype=float)
    seeds = sdbs_json["single_model_bidir"][direction]["seeds"]

    def get_curve_stats(sname: str):
        mat = np.array([
            [seeds[f"seed{s}"]["scores"][sname]["fold_weighted_curve"][str(p)]["weighted_mae"] for p in ret_pcts]
            for s in [0, 1, 2]
        ])
        return mat.mean(axis=0), mat.std(axis=0, ddof=1)

    m_fp, s_fp = get_curve_stats("u_fp")
    m_cy, s_cy = get_curve_stats("u_cyc")
    m_yb, s_yb = get_curve_stats("mean_pred")
    oracle = compute_oracle_fold_curve(oof_npz, direction, ret_pcts)

    ens_c = sdbs_json["ensemble_4seed_unidir_control"][direction]["scores"]["sigma_ens"]["fold_weighted_curve"]
    ens_y = np.array([ens_c[str(p)]["weighted_mae"] for p in ret_pcts])

    ax.fill_between(x, m_fp - s_fp, m_fp + s_fp, color=C_TEAL, alpha=0.18, linewidth=0)
    ax.fill_between(x, m_cy - s_cy, m_cy + s_cy, color=C_RED, alpha=0.10, linewidth=0)
    ax.fill_between(x, m_yb - s_yb, m_yb + s_yb, color=C_AMBER, alpha=0.11, linewidth=0)

    ax.plot(x, m_cy, color=C_RED, lw=1.45, ls="--", marker="s", ms=2.8, markevery=[3, 8, 13, 18],
            label="1-model input cycle $u_{\\mathrm{cyc}}$")
    ax.plot(x, m_yb, color=C_AMBER, lw=1.45, ls=":", marker="^", ms=3.0, markevery=[3, 8, 13, 18],
            label="1-model mean pred. $\\bar{\\hat{y}}$")
    ax.plot(x, m_fp, color=C_TEAL, lw=2.0, marker="o", ms=3.5, markevery=[3, 8, 13, 18],
            label="1-model Bidir $u_{\\mathrm{FP}}$ (3 seeds)")
    ax.plot(x, ens_y, color=C_NAVY, lw=1.4, ls="-.", marker="D", ms=2.6, markevery=[3, 8, 13, 18],
            label="4-seed unidir. ens. $\\sigma_{\\mathrm{ens}}$ (sep.)")
    ax.plot(x, oracle, color=C_GRAY, lw=1.1, ls=(0, (2, 2)), label="1-model oracle")

    # Highlight 25% retention point cleanly
    ax.axvline(25, color="#B0B8C1", lw=0.8, ls=":", zorder=0)
    idx25 = ret_pcts.index(25)
    y25_fp, y25_cy = m_fp[idx25], m_cy[idx25]
    if direction == "ir_to_ra":
        ax.annotate(
            f"25% ret.: {y25_fp:.4f}\nvs {y25_cy:.4f} ($u_{{\\mathrm{{cyc}}}}$)",
            xy=(25, y25_fp), xytext=(30, 0.0218),
            fontsize=6.6, color=C_TEAL, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.85, shrinkA=0, shrinkB=2.5),
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_TEAL, lw=0.65, alpha=0.96),
            zorder=8,
        )
    else:
        ax.annotate(
            f"25% ret.: {y25_fp:.4f}\nvs {y25_cy:.4f} ($u_{{\\mathrm{{cyc}}}}$)\n$\\rho=0.391\\pm 0.008$",
            xy=(25, y25_fp), xytext=(30, 0.0568),
            fontsize=6.6, color=C_TEAL, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.85, shrinkA=0, shrinkB=2.5),
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_TEAL, lw=0.65, alpha=0.96),
            zorder=8,
        )

    ax.set_xlim(10, 102)
    ax.set_xticks([10, 25, 50, 75, 100])
    ax.set_xticklabels(["10%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Within-fold retained fraction (lowest score first)")
    ax.set_ylabel("Fold-weighted whole-spectrum MAE")
    ax.set_title(title, pad=6, fontweight="bold")
    ax.text(-0.14, 1.06, panel_tag, transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.22, lw=0.5)
    ax.legend(frameon=True, facecolor="white", edgecolor="#D8DEE9", loc="lower right", borderpad=0.35, handlelength=2.1)


def plot_cross_backbone_panel(ax, cb_json):
    vb = cb_json["vibench_full_13846"]
    archs = [
        ("unet1d_clean", "1D U-Net\n(CNN)"),
        ("fno1d_clean", "FNO-1D\n(Fourier)"),
        ("rope_v2_phys", "RoPE-V2\n(Attn)"),
        ("vibrafm_dir_phys", "VibraFM\n(Dir. Pair)"),
        ("vibrafm_bidir_phys", "Bidir-VibraFM\n(1 Model)"),
    ]
    # Plot IR->Ra (solid) and Ra->IR (hatched) for u_cyc, y_bar, u_FP — clean grouped IR->Ra + Ra->IR markers!
    # Even cleaner: x-axis has 5 architectures, bars show IR->Ra (solid) and open diamond overlays show Ra->IR!
    # Wait: best visual clarity is 2 sub-bars per score or showing IR->Ra bars + Ra->IR dots clearly labeled.
    # Actually, 10 groups or 5 groups (IR->Ra solid bars, Ra->IR lighter side-bars) -> let's plot 5 architectures
    # for IR->Ra (primary direction matching Fig 6) with clean scatter diamonds showing Ra->IR u_FP & u_cyc!
    # Better yet: 5 architectures x 3 bars (u_cyc, y_bar, u_FP) averaged across IR->Ra & Ra->IR? NO, never average
    # when raw directions are cleaner! Show IR->Ra bars (solid) + Ra->IR circles (hollow white fill with colored edge)!
    x = np.arange(len(archs))
    w = 0.25

    cyc_i2r = [vb[k]["ir_to_ra"]["u_cyc"]["spearman_rho"] for k, _ in archs]
    bar_i2r = [vb[k]["ir_to_ra"]["mean_pred"]["spearman_rho"] for k, _ in archs]
    fp_i2r = [vb[k]["ir_to_ra"]["u_fp"]["spearman_rho"] for k, _ in archs]

    cyc_r2i = [vb[k]["ra_to_ir"]["u_cyc"]["spearman_rho"] for k, _ in archs]
    bar_r2i = [vb[k]["ra_to_ir"]["mean_pred"]["spearman_rho"] for k, _ in archs]
    fp_r2i = [vb[k]["ra_to_ir"]["u_fp"]["spearman_rho"] for k, _ in archs]

    b1 = ax.bar(x - w, cyc_i2r, width=w * 0.92, color=C_RED, alpha=0.82, edgecolor="none", label="IR$\\to$Ra $u_{\\mathrm{cyc}}$")
    b2 = ax.bar(x, bar_i2r, width=w * 0.92, color=C_AMBER, alpha=0.82, edgecolor="none", label="IR$\\to$Ra $\\bar{\\hat{y}}$")
    b3 = ax.bar(x + w, fp_i2r, width=w * 0.92, color=C_TEAL, alpha=0.92, edgecolor="none", label="IR$\\to$Ra $u_{\\mathrm{FP}}$")

    # Overlay Ra->IR markers cleanly on each bar column!
    ax.scatter(x - w, cyc_r2i, s=22, fc="white", ec=C_RED, lw=1.2, zorder=5, label="Ra$\\to$IR (open marker)")
    ax.scatter(x, bar_r2i, s=22, fc="white", ec=C_AMBER, lw=1.2, zorder=5)
    ax.scatter(x + w, fp_r2i, s=24, fc="white", ec=C_TEAL, lw=1.3, zorder=5)

    for i in range(len(archs)):
        ratio = fp_i2r[i] / cyc_i2r[i]
        top_y = max(fp_i2r[i], fp_r2i[i])
        ax.text(x[i] + w, top_y + 0.028, f"{fp_i2r[i]:.2f}\n({ratio:.1f}$\\times$)", ha="center", va="bottom",
                fontsize=6.3, color=C_TEAL, fontweight="bold", linespacing=0.95)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in archs], fontsize=7.0)
    ax.set_ylim(0, 1.09)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax.set_ylabel("Spearman $\\rho$ vs whole-spectrum MAE")
    ax.set_title("Cross-backbone $u_{\\mathrm{FP}}$ universality (ViBench-Full, $n=13{,}846$)", pad=6, fontweight="bold")
    ax.text(-0.14, 1.06, "c", transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.22, lw=0.5)
    ax.legend(frameon=True, facecolor="white", edgecolor="#D8DEE9", loc="upper center", ncol=2, fontsize=6.4, borderpad=0.28, columnspacing=1.0)


def plot_real_boundary_panel(ax, cb_json, sdbs_json):
    # Real experimental tasks: NIST-481 (3 backbones, 4 seeds), SDBS-178 (2 dirs, 3 seeds),
    # RRUFF Specimen Ra->IR (high R2=0.57) vs RRUFF Unseen IR->Ra (low R2=0.10 boundary)
    items = [
        ("NIST-481\nRoPE-V2\n($R^2=0.21$)",
         cb_json["nist_481"]["rope_v2_phys"]["summary"]["u_cyc_rho"],
         cb_json["nist_481"]["rope_v2_phys"]["summary"]["mean_pred_rho"],
         cb_json["nist_481"]["rope_v2_phys"]["summary"]["u_fp_rho"]),
        ("NIST-481\nVibraFM Dir.\n($R^2=0.23$)",
         cb_json["nist_481"]["vibrafm_dir_phys"]["summary"]["u_cyc_rho"],
         cb_json["nist_481"]["vibrafm_dir_phys"]["summary"]["mean_pred_rho"],
         cb_json["nist_481"]["vibrafm_dir_phys"]["summary"]["u_fp_rho"]),
        ("NIST-481\nBidir-VibraFM\n($R^2=0.23$)",
         cb_json["nist_481"]["vibrafm_bidir_phys"]["summary"]["u_cyc_rho"],
         cb_json["nist_481"]["vibrafm_bidir_phys"]["summary"]["mean_pred_rho"],
         cb_json["nist_481"]["vibrafm_bidir_phys"]["summary"]["u_fp_rho"]),
        ("SDBS-178\nRa$\\to$IR Bidir\n($R^2=0.39$)",
         sdbs_json["single_model_bidir"]["ra_to_ir"]["summary_across_seeds"]["scores"]["u_cyc"]["spearman_rho_mae_pooled"],
         sdbs_json["single_model_bidir"]["ra_to_ir"]["summary_across_seeds"]["scores"]["mean_pred"]["spearman_rho_mae_pooled"],
         sdbs_json["single_model_bidir"]["ra_to_ir"]["summary_across_seeds"]["scores"]["u_fp"]["spearman_rho_mae_pooled"]),
        ("SDBS-178\nIR$\\to$Ra Bidir\n($R^2=0.21$)",
         sdbs_json["single_model_bidir"]["ir_to_ra"]["summary_across_seeds"]["scores"]["u_cyc"]["spearman_rho_mae_pooled"],
         sdbs_json["single_model_bidir"]["ir_to_ra"]["summary_across_seeds"]["scores"]["mean_pred"]["spearman_rho_mae_pooled"],
         sdbs_json["single_model_bidir"]["ir_to_ra"]["summary_across_seeds"]["scores"]["u_fp"]["spearman_rho_mae_pooled"]),
        ("RRUFF Spec.\nRa$\\to$IR\n($R^2=0.57$)",
         cb_json["rruff_processed"]["specimen"]["ra_to_ir"]["summary"]["u_cyc_rho"],
         cb_json["rruff_processed"]["specimen"]["ra_to_ir"]["summary"]["mean_pred_rho"],
         cb_json["rruff_processed"]["specimen"]["ra_to_ir"]["summary"]["u_fp_rho"]),
        ("RRUFF Unsn.\nIR$\\to$Ra*\n($R^2=0.10$)",
         cb_json["rruff_processed"]["species"]["ir_to_ra"]["summary"]["u_cyc_rho"],
         cb_json["rruff_processed"]["species"]["ir_to_ra"]["summary"]["mean_pred_rho"],
         cb_json["rruff_processed"]["species"]["ir_to_ra"]["summary"]["u_fp_rho"]),
    ]

    x = np.arange(len(items))
    w = 0.26
    cyc_m = [it[1]["mean"] for it in items]
    cyc_s = [it[1]["sd"] for it in items]
    bar_m = [it[2]["mean"] for it in items]
    bar_s = [it[2]["sd"] for it in items]
    fp_m = [it[3]["mean"] for it in items]
    fp_s = [it[3]["sd"] for it in items]

    # Subtle shaded callout behind the final low-fidelity boundary column
    ax.axvspan(len(items) - 1.5, len(items) - 0.5, color="#FDEBD0", alpha=0.45, zorder=0)

    kw_err = dict(elinewidth=0.75, capsize=1.8, ecolor="#333333")
    ax.bar(x - w, cyc_m, yerr=cyc_s, width=w * 0.92, color=C_RED, alpha=0.82, error_kw=kw_err, label="$u_{\\mathrm{cyc}}$")
    ax.bar(x, bar_m, yerr=bar_s, width=w * 0.92, color=C_AMBER, alpha=0.82, error_kw=kw_err, label="$\\bar{\\hat{y}}$")
    ax.bar(x + w, fp_m, yerr=fp_s, width=w * 0.92, color=C_TEAL, alpha=0.92, error_kw=kw_err, label="$u_{\\mathrm{FP}}$")

    ax.text(len(items) - 1.0, 0.72, "Low-$R^2$\nboundary*", ha="center", va="top", fontsize=6.3, color="#9C4221", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([it[0] for it in items], fontsize=6.1)
    ax.set_ylim(0, 0.78)
    ax.set_ylabel("Multi-seed Spearman $\\rho$ (mean $\\pm$ s.d.)")
    ax.set_title("Real experimental cohorts & low-fidelity boundary", pad=6, fontweight="bold")
    ax.text(-0.14, 1.06, "d", transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.22, lw=0.5)
    ax.legend(frameon=True, facecolor="white", edgecolor="#D8DEE9", loc="upper left", ncol=3, fontsize=6.6, borderpad=0.3)


def main():
    sdbs_json = json.loads((ANALYSIS / "SDBS_BIDIR_UFP_CV_AUDIT_V3.json").read_text())
    cb_json = json.loads((ANALYSIS / "CROSS_BACKBONE_UFP_AUDIT_V3.json").read_text())
    oof_npz = np.load(ANALYSIS / "sdbs_bidir_ufp_oof_v3.npz")

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.7), dpi=300)
    plt.subplots_adjust(left=0.072, right=0.985, top=0.935, bottom=0.095, wspace=0.23, hspace=0.35)

    plot_sdbs_panel(
        axes[0, 0], sdbs_json, oof_npz, "ir_to_ra", "a",
        "SDBS-178 real paired IR$\\to$Raman (5-fold CV, single Bidir model)",
    )
    plot_sdbs_panel(
        axes[0, 1], sdbs_json, oof_npz, "ra_to_ir", "b",
        "SDBS-178 real paired Raman$\\to$IR (5-fold CV, single Bidir model)",
    )
    plot_cross_backbone_panel(axes[1, 0], cb_json)
    plot_real_boundary_panel(axes[1, 1], cb_json, sdbs_json)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out_p = FIG_DIR / f"figS4_ufp_universality_sdbs_v3.{ext}"
        fig.savefig(out_p, dpi=300)
        print(f"Saved {out_p}")
    plt.close(fig)


if __name__ == "__main__":
    main()
