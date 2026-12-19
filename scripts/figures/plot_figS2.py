"""Supplementary Figure S2 (Science Style): Complete 10-Descriptor Linear Property Probing Across Computed & Real Lab Domains.

Panels:
  a: NIST-ExpIR (Real Lab FT-IR, n=481) — All 10 physicochemical descriptors (Raw vs VT-v2 vs VT-v3 Ens vs Raw+VT-v3)
  b: SDBS-Strict (Real Lab FT-IR & Raman, 5-fold CV n=178) — All 10 descriptors
  c: QM9S Held-Out Test (IR & Raman, n=19,459) — All 10 descriptors (Raw vs VT-v3)
"""
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from cns_style_v3 import C, V2_CAMP, V3_CAMP, apply_cns_style, style_ax, panel_label, save_pub_fig


def build_figS2():
    apply_cns_style()
    v3 = json.loads((V3_CAMP / "analysis/MASTER_RESULTS_V3.json").read_text())
    v2 = json.loads((V2_CAMP / "analysis/MASTER_RESULTS.json").read_text())

    fig = plt.figure(figsize=(15.4, 9.2), dpi=300)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.25,
                           left=0.06, right=0.985, top=0.94, bottom=0.08)

    # =========================================================================
    # PANEL A: NIST-ExpIR All 10 Descriptors
    # =========================================================================
    ax = fig.add_subplot(gs[0, 0])
    style_ax(ax, grid_axis=None, zero_line=True)
    panel_label(ax, "a", dx=-0.11, dy=1.06)

    np3 = v3["nist_exp_ir"]["probes"]
    cols_n = [k for k in np3["raw"].keys() if k != "mean_all"]
    x = np.arange(len(cols_n))
    w = 0.25
    ax.bar(x - w, [np3["raw"][c] for c in cols_n], w, color=C["raw"], edgecolor="#111111", lw=0.55, label="Raw Real FT-IR")
    ax.bar(x, [np3["v3_ensemble"][c] for c in cols_n], w, color=C["vt3"], edgecolor="#111111", lw=0.60, label="VibraFM Ens (dom=1)")
    ax.bar(x + w, [np3["raw_plus_v3_ens"][c] for c in cols_n], w, color=C["vt3_ens"], edgecolor="#111111", lw=0.60, label="Raw + VibraFM Ens")
    ax.set_xticks(x)
    ax.set_xticklabels(cols_n, rotation=28, ha="right", fontsize=7.4)
    ax.set_ylim(-0.05, 0.92)
    ax.set_ylabel(r"Held-Out Linear Ridge $R^2$")
    ax.set_title(f"NIST-ExpIR Real FT-IR (Mean: Raw {np3['raw']['mean_all']:.3f} → Raw+VibraFM {np3['raw_plus_v3_ens']['mean_all']:.3f})")
    ax.legend(loc="upper right", fontsize=6.6, frameon=False)

    # =========================================================================
    # PANEL B: SDBS-Strict Real Lab FT-IR & Raman (5-fold CV, All 10 Descriptors)
    # =========================================================================
    ax = fig.add_subplot(gs[0, 1])
    style_ax(ax, grid_axis=None, zero_line=True)
    panel_label(ax, "b", dx=-0.11, dy=1.06)

    sp3 = v3.get("sdbs_probes_10desc")
    sp2 = v2["sdbs_probes"]
    use_v3_s = bool(sp3 and "ir" in sp3 and "raman" in sp3)
    s_src = sp3 if use_v3_s else sp2
    cols_s = [k for k in s_src["ir"]["raw"].keys() if k != "mean_all"]
    xs = np.arange(len(cols_s))
    ws = 0.20

    ir_raw = [s_src["ir"]["raw"][c] for c in cols_s]
    ra_raw = [s_src["raman"]["raw"][c] for c in cols_s]
    if use_v3_s:
        ir_vt = [sp3["ir"]["raw_plus_v3_ens"][c] for c in cols_s]
        ra_vt = [sp3["raman"]["raw_plus_v3_ens"][c] for c in cols_s]
        tag_s = "VibraFM"
    else:
        ir_vt = [sp2["ir"]["raw_plus_v2_dom1"][c]["mean"] for c in cols_s]
        ra_vt = [sp2["raman"]["raw_plus_v2_dom1"][c]["mean"] for c in cols_s]
        tag_s = "VibraFM"

    ax.bar(xs - 1.5*ws, ir_raw, ws, color=C["raw"], edgecolor="#111111", lw=0.55, label="Raw SDBS FT-IR")
    ax.bar(xs - 0.5*ws, ir_vt, ws, color=C["vt3"], edgecolor="#111111", lw=0.60, label=f"Raw + {tag_s} (IR)")
    ax.bar(xs + 0.5*ws, ra_raw, ws, color="#CBD5E1", edgecolor="#111111", lw=0.55, hatch="///", label="Raw SDBS Raman")
    ax.bar(xs + 1.5*ws, ra_vt, ws, color=C["vt3_ens"], edgecolor="#111111", lw=0.60, label=f"Raw + {tag_s} (Raman)")
    ax.set_xticks(xs)
    ax.set_xticklabels(cols_s, rotation=28, ha="right", fontsize=7.4)
    ax.set_ylim(-0.08, 0.98)
    ax.set_ylabel(r"5-Fold CV Linear Ridge $R^2$")
    ax.set_title(f"SDBS-Strict Real Lab (CV-178, {tag_s} Frozen Features)")
    ax.legend(loc="upper left", ncol=2, fontsize=6.4, frameon=False)

    # =========================================================================
    # PANELS C & D: QM9S Held-Out 10-Descriptor Probes (IR and Raman)
    # =========================================================================
    qmc = v3.get("qm9s_chemistry")
    use_v3_q = bool(qmc and "test_probes_10desc" in qmc and "ir" in qmc["test_probes_10desc"] and "raman" in qmc["test_probes_10desc"])
    qp = qmc["test_probes_10desc"] if use_v3_q else json.loads((V2_CAMP / "analysis/QM9S_CHEMISTRY_V2.json").read_text())["test_probes_10desc"]
    tag_q = "VibraFM"

    for ci, (src, p_let, title) in enumerate([
        ("ir", "c", f"QM9S Held-Out IR Features ({tag_q} vs Raw Spectrum)"),
        ("raman", "d", f"QM9S Held-Out Raman Features ({tag_q} vs Raw Spectrum)"),
    ]):
        ax = fig.add_subplot(gs[1, ci])
        style_ax(ax, grid_axis=None, zero_line=False)
        panel_label(ax, p_let, dx=-0.11, dy=1.06)

        cols_q = [k for k in qp[src]["raw"].keys() if k != "mean10"]
        xq = np.arange(len(cols_q))
        wq = 0.34
        r_vals = [qp[src]["raw"][c] for c in cols_q]
        if use_v3_q:
            m_vals = [qp[src]["v3_ensemble"][c] for c in cols_q]
            mean_m = qp[src]["v3_ensemble"]["mean10"]
        else:
            m_vals = [qp[src]["v2_phys"][c]["mean"] for c in cols_q]
            mean_m = qp[src]["v2_phys"]["mean10"]["mean"]

        ax.bar(xq - wq/2, r_vals, wq, color=C["raw"], edgecolor="#111111", lw=0.55, label=f"Raw {src.upper()} (mean {qp[src]['raw']['mean10']:.3f})")
        ax.bar(xq + wq/2, m_vals, wq, color=C["vt3"] if src == "ir" else C["vt3_ens"], edgecolor="#111111", lw=0.60,
               label=f"{tag_q} Frozen Feat (mean {mean_m:.3f})")
        for i in range(len(cols_q)):
            ax.text(xq[i] + wq/2, m_vals[i] + 0.015, f"{m_vals[i]:.2f}", ha="center", va="bottom",
                    fontsize=6.4, fontweight="bold", color=C["vt3"] if src == "ir" else C["vt3_ens"])
        ax.set_xticks(xq)
        ax.set_xticklabels(cols_q, rotation=28, ha="right", fontsize=7.4)
        ax.set_ylim(0.0, 1.14)
        ax.set_ylabel(r"Held-Out Linear Ridge $R^2$")
        ax.set_title(title)
        ax.legend(loc="upper left", fontsize=6.6, frameon=False)

    save_pub_fig(fig, "figS2_descriptor_probes_v3")


if __name__ == "__main__":
    build_figS2()
