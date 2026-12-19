"""Supplementary Figure S3 (Science Style): Granular Chemical, Few-Shot Adaptation, and Conformal Width Diagnostics.

Panels:
  a: QM9S 8 Functional Groups — Diagnostic Window Recall & Whole-Spectrum F1 (IR->Ra and Ra->IR)
  b: SDBS-Strict Few-Shot Adaptation Learning Curve (N = 0, 22, 44, 89 real lab pairs: SpecAdapt 2.2% vs Full-FT)
  c: SDBS-Strict Complete 9 Functional Groups — Experimental Diagnostic Peak Recall (@25 cm^-1)
  d: Distribution-Free 95% Conformal Band Mean Widths (MAE Bound) Across All 9 Benchmarks
"""
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from cns_style_v3 import C, V2_CAMP, V3_CAMP, apply_cns_style, style_ax, panel_label, save_pub_fig


def build_figS3():
    apply_cns_style()
    v3 = json.loads((V3_CAMP / "analysis/MASTER_RESULTS_V3.json").read_text())
    sc_p = V3_CAMP / "analysis/SCALING_AND_FEWSHOT_V3.json"
    scaling = json.loads(sc_p.read_text()) if sc_p.exists() else None

    fig = plt.figure(figsize=(15.4, 8.8), dpi=300)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.28,
                           left=0.065, right=0.985, top=0.94, bottom=0.08)

    # =========================================================================
    # PANEL A: QM9S 8 Functional Groups (Diagnostic Recall & Whole-Spec F1)
    # =========================================================================
    ax = fig.add_subplot(gs[0, 0])
    style_ax(ax, grid_axis=None, zero_line=False)
    panel_label(ax, "a", dx=-0.11, dy=1.06)

    qmc = v3.get("qm9s_chemistry")
    use_v3_q = bool(qmc and "functional_groups" in qmc and qmc["functional_groups"].get("ir_to_raman"))
    fg = qmc["functional_groups"] if use_v3_q else json.loads((V2_CAMP / "analysis/QM9S_CHEMISTRY_V2.json").read_text())["functional_groups"]
    tag_q = "VibraFM"

    gnames = list(fg["ir_to_raman"].keys())
    x = np.arange(len(gnames))
    w = 0.20
    ir_rec = [fg["ir_to_raman"][g]["window_recall_mean"] * 100 for g in gnames]
    ir_f1 = [fg["ir_to_raman"][g]["whole_spec_f1_mean"] * 100 for g in gnames]
    ra_rec = [fg["raman_to_ir"][g]["window_recall_mean"] * 100 for g in gnames]
    ra_f1 = [fg["raman_to_ir"][g]["whole_spec_f1_mean"] * 100 for g in gnames]

    ax.bar(x - 1.5*w, ir_rec, w, color=C["vt3"], edgecolor="#111111", lw=0.55, label=f"{tag_q} IR→Ra Diag. Recall")
    ax.bar(x - 0.5*w, ir_f1, w, color=C["vt3_light"], edgecolor="#111111", lw=0.55, label=f"{tag_q} IR→Ra Whole F1")
    ax.bar(x + 0.5*w, ra_rec, w, color=C["vt3_ens"], edgecolor="#111111", lw=0.55, label=f"{tag_q} Ra→IR Diag. Recall")
    ax.bar(x + 1.5*w, ra_f1, w, color=C["spec"], edgecolor="#111111", lw=0.55, alpha=0.72, label=f"{tag_q} Ra→IR Whole F1")

    ax.set_xticks(x)
    ax.set_xticklabels([g.replace("_", " ").title() for g in gnames], rotation=24, ha="right", fontsize=7.2)
    ax.set_ylim(0, 122)
    ax.set_ylabel("Peak Recovery / F1 (%)")
    ax.set_title("QM9S 8 Functional Groups Diagnostic Fidelity")
    ax.legend(loc="upper right", ncol=2, fontsize=6.4, frameon=False)

    # =========================================================================
    # PANEL B: SDBS-Strict Few-Shot Adaptation Learning Curve (N = 0, 22, 44, 89)
    # =========================================================================
    ax = fig.add_subplot(gs[0, 1])
    style_ax(ax, grid_axis=None, zero_line=True)
    panel_label(ax, "b", dx=-0.11, dy=1.06)

    if scaling and "sdbs_fewshot" in scaling:
        fs_d = scaling["sdbs_fewshot"]
        ns = [0, 22, 44, 89]
        for src_k, lbl, col, mk in [("ir", "IR → Raman (SpecAdapt 2.2% Ens)", C["vt3"], "o-"),
                                    ("raman", "Raman → IR (SpecAdapt 2.2% Ens)", C["vt3_ens"], "s-")]:
            if src_k in fs_d:
                ys = [fs_d[src_k][f"N{n}"]["ensemble"]["r2"] for n in ns]
                sds = [float(np.std([r["r2"] for r in fs_d[src_k][f"N{n}"]["seeds"]], ddof=1)) for n in ns]
                ax.errorbar(ns, ys, yerr=sds, fmt=mk, color=col, lw=1.8, markersize=5.5, capsize=2.8, label=lbl)
                for n_v, y_v in zip(ns, ys):
                    if n_v == 0 and src_k == "raman":
                        ax.text(n_v + 2.5, y_v + 0.025, f"{y_v:+.3f}", ha="left", va="bottom", fontsize=6.1, fontweight="bold", color=col)
                    elif n_v == 0 and src_k == "ir":
                        ax.text(n_v + 2.5, y_v - 0.025, f"{y_v:+.3f}", ha="left", va="top", fontsize=6.1, fontweight="bold", color=col)
                    else:
                        dy = 0.035 if src_k == "raman" else -0.065
                        va = "bottom" if src_k == "raman" else "top"
                        ax.text(n_v, y_v + dy, f"{y_v:+.3f}", ha="center", va=va, fontsize=6.1, fontweight="bold", color=col)
        ax.set_xlim(-6.0, 97.0)
        ax.set_ylim(-0.72, 0.56)
        ax.set_xticks(ns)
        ax.set_xticklabels(["0\n(Zero-shot)", "22\n(25%)", "44\n(50%)", "89\n(Full Train)"])
        ax.set_xlabel("Number of Paired Real Lab SDBS Molecules (N)")
        ax.set_ylabel(r"Held-Out SDBS-54 Test $R^2$")
        ax.legend(loc="lower right", fontsize=6.3)
    else:
        ax.text(0.5, 0.5, "Awaiting SCALING_AND_FEWSHOT_V3.json\n(Auto-populates after GPU run)",
                transform=ax.transAxes, ha="center", va="center", fontsize=8.0, color=C["subink"], style="italic")
        ax.set_xlabel("Paired Real Lab SDBS Training Molecules (N)")
        ax.set_ylabel(r"Held-Out SDBS-54 Test $R^2$")
    ax.set_title("Few-Shot Real Laboratory Calibration Curve (SDBS-54)")

    # =========================================================================
    # PANEL C: SDBS-Strict Complete 9 Functional Groups Recall@25 cm^-1
    # =========================================================================
    ax = fig.add_subplot(gs[1, 0])
    style_ax(ax, grid_axis=None, zero_line=False)
    panel_label(ax, "c", dx=-0.11, dy=1.06)

    sel = v3["sdbs_selection_rules"]
    s_groups = list(sel.keys())
    xs = np.arange(len(s_groups))
    ws = 0.34
    ir_r25 = [(sel[g]["recall_ir_25"] or 0.0) * 100 for g in s_groups]
    ra_r25 = [(sel[g]["recall_ra_25"] or 0.0) * 100 for g in s_groups]

    ax.bar(xs - ws/2, ir_r25, ws, color=C["vt3"], edgecolor="#1E293B", lw=0.5, label="Raman → IR (Pred IR Recall)")
    ax.bar(xs + ws/2, ra_r25, ws, color=C["vt3_ens"], edgecolor="#1E293B", lw=0.5, label="IR → Raman (Pred Raman Recall)")
    for i in range(len(s_groups)):
        ax.text(xs[i] - ws/2, ir_r25[i] + 1.2, f"{ir_r25[i]:.0f}%", ha="center", va="bottom", fontsize=5.7, fontweight="bold", color=C["vt3"])
        ax.text(xs[i] + ws/2, ra_r25[i] + 1.2, f"{ra_r25[i]:.0f}%", ha="center", va="bottom", fontsize=5.7, fontweight="bold", color=C["vt3_ens"])

    short_g = [g.split(" (")[0].replace("C-Cl / C-Br halogen", "C–Cl/Br").replace("Nitrile/Alkyne", "C≡N/C≡C").replace("Amine/Amide", "N–H").replace("Aliphatic C-H", "C–H") for g in s_groups]
    ax.set_xticks(xs)
    ax.set_xticklabels(short_g, rotation=24, ha="right", fontsize=6.6)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Diagnostic Window Peak Recall@25 cm⁻¹ (%)")
    ax.set_title("SDBS-Strict Real Lab: 9-Group Diagnostic Peak Recall")
    ax.legend(loc="upper right", fontsize=6.2)

    # =========================================================================
    # PANEL D: 95% Split-Conformal Mean Error Bound Widths Across 9 Benchmarks
    # =========================================================================
    ax = fig.add_subplot(gs[1, 1])
    style_ax(ax, grid_axis=None, zero_line=False)
    panel_label(ax, "d", dx=-0.14, dy=1.06)

    conf = v3["conformal_9bench"]
    order_9 = [
        ("vibench_ir2ra",        "ViBench IR→Ra"),
        ("vibench_ra2ir",        "ViBench Ra→IR"),
        ("nist_481_zs",          "NIST-481 ZS"),
        ("sdbs_cv178_ir",        "SDBS CV178 IR→Ra"),
        ("sdbs_cv178_raman",     "SDBS CV178 Ra→IR"),
        ("rruff_specimen_ir",    "RRUFF Spec IR→Ra"),
        ("rruff_specimen_raman", "RRUFF Spec Ra→IR"),
        ("rruff_species_ir",     "RRUFF Unseen IR→Ra"),
        ("rruff_species_raman",  "RRUFF Unseen Ra→IR"),
    ]
    y9 = np.arange(len(order_9))[::-1]
    bws = []
    for k, _ in order_9:
        obj = conf[k]
        bw = obj["ensemble"]["ens_std"]["conformal_95_mean_bound"] if "ensemble" in obj else obj["conformal_95_mean_bound"]
        bws.append(bw * 1e3)
    ax.barh(y9, bws, height=0.58, color=[C["vt3"] if i < 2 else C["vt3_ens"] for i in range(9)], edgecolor="#1E293B", lw=0.5, zorder=3)
    for i, val in enumerate(bws):
        ax.text(val + 1.5, y9[i], f"{val:.1f}", va="center", ha="left", fontsize=6.5, fontweight="bold", color=C["ink"])

    ax.set_yticks(y9)
    ax.set_yticklabels([lb for _, lb in order_9], fontsize=6.8)
    ax.set_xlim(0, max(bws) * 1.18)
    ax.set_xlabel(r"Mean 95% Split-Conformal MAE Bound ($\times 10^{-3}$)")
    ax.set_title("Conformal Uncertainty Band Widths Across 9 Domains")

    save_pub_fig(fig, "figS3_sdbs_polymers_nfe_v3")


if __name__ == "__main__":
    build_figS3()
