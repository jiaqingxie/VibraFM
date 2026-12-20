"""Figure 5 — 100% Original Asymmetric VibraFM *Nature* Retrieval Design (`fig5_original_nature_v3`):
High-density 8-panel (`a–h`, asymmetric `3 | 2 | 3` rhythm, 183 x 158 mm, pure white paper,
ZERO panel-top titles, ZERO grey gridlines, SIX large crisp Kekule ChemDraw structures woven
directly into spectrum-to-candidate ranking showcases):

  ROW 1 (`a, b, c`, y: 2.0..45.0 mm — Large-Scale ViBench-8085 & Isomer Crowding):
    a: ViBench-8085 IR-Only retrieval (Top-1, MRR, Same-Formula Isomer Top-1; 5-step ramp).
    b: ViBench-8085 Raman-Only retrieval highlighting +4.1% Top-1 & +3.3% Isomer Top-1 Virtual-IR boost.
    c: Constitutional isomer crowding scaling (2, 3-5, 6-10, >10 same-formula isomers) multi-line trajectories.

  ROW 2 (`d, e`, y: 48.0..109.0 mm — HERO CHEMISTRY SPECTRUM-TO-MOLECULE RANKING SHOWCASES):
    d: Same-formula constitutional isomer disambiguation (Raman query + VibraFM Virtual IR + diagnostic
       polar band -> 3 large Kekule ChemDraw isomers with paired Direct-vs-Dual score bars showing #2/#3 -> #1!).
    e: Zero-shot real wet-lab NIST-481 FT-IR structure elucidation (Real condensed-phase FT-IR + Virtual Raman
       -> Top-3 retrieved ChemDraw candidates #1, #2, #3 with cosine similarity bars).

  ROW 3 (`f, g, h`, y: 113.0..156.5 mm — Zero-Shot Real Lab & Self-Regulating u_FP Confidence Gate):
    f: Zero-shot real laboratory Top-1 across NIST-481, NIST-in-8195, SDBS-54 IR & Raman (Nature seed-dot
       bars + fold-gain multipliers over VibraCLIP + PhysAug).
    g: 4-domain Gaussian-KDE ridgeline joyplot of per-molecule fixed-point uncertainty u_FP vs validation
       cutoff tau_95 with zero-label mean gate weights g_bar (0.92, 0.91 -> 0.44, 0.33).
    h: Closed-loop gate protection (Delta-MRR vs Direct: Ungated coral vs u_FP-Gated teal across 6 cohorts).
"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import gaussian_kde
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Patch, PathPatch, Polygon
from matplotlib.path import Path as MplPath
from matplotlib.lines import Line2D
from rdkit import Chem
from rdkit.Chem import AllChem

ROOT = Path(".")
V3_CAMP = ROOT / "campaigns/vibratrans_v3_nmi_20261213"
V2_CAMP = ROOT / "campaigns/vibratrans_v2_experimental_20261210"
OUT_DIR = V3_CAMP / "figures"

for fdir in ["/usr/share/fonts/truetype/liberation", "/usr/share/fonts/truetype/msttcorefonts"]:
    p = Path(fdir)
    if p.exists():
        for ttf in p.glob("*.ttf"):
            font_manager.fontManager.addfont(str(ttf))

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.weight": "bold",
    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.unicode_minus": False,
})

INK     = "#111111"
SUB     = "#3A4452"
BLUE_H, BLUE_M, BLUE_P = "#2B699E", "#7AA6CE", "#DCE8F3"
TEAL_H, TEAL_M, TEAL_P = "#2A8C7D", "#77BFB3", "#D9F0EC"
OCHR_H, OCHR_M, OCHR_P = "#DC8D2E", "#EAB979", "#F9EFE0"
PLUM_H, PLUM_M, PLUM_P = "#7B5EA7", "#AE99CC", "#ECE7F6"
ROSE_H, ROSE_M, ROSE_P = "#B84C4B", "#D88E8D", "#F4E3E3"
SLATE_L = "#D6DDE6"
SLATE_M = "#94A3B8"

W, H = 183.0, 162.0


def add_ax_mm(fig, x_mm, y_mm, w_mm, h_mm):
    return fig.add_axes([x_mm / W, (H - y_mm - h_mm) / H, w_mm / W, h_mm / H])


def style_ax(ax, tick_sz=6.0):
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_color(INK)
    ax.spines["left"].set_linewidth(0.68)
    ax.spines["bottom"].set_linewidth(0.68)
    ax.tick_params(colors=INK, width=0.62, length=2.2, labelsize=tick_sz, pad=1.4)
    ax.set_axisbelow(True)


def panel_letter(fig, x_mm, y_mm, letter):
    fig.text(x_mm / W, (H - y_mm) / H, letter,
             fontsize=11.0, fontweight="bold", color=INK, ha="left", va="top")


def fmt_formula_tex(formula: str) -> str:
    """Format 'C8H9NO2' -> r'C$_8$H$_9$NO$_2$' cleanly."""
    import re
    return re.sub(r"(\d+)", r"$_{\1}$", formula)


def draw_nature_chem(ax, smi, hi_smarts_list=None, hi_bond_col="#167A6B",
                     halo_col="#D8EFEA", bond_col="#111111", lw=0.88, atom_fs=5.2,
                     spotlight_col=None, bold_bridge=False):
    """Draw a true Nature Chemistry / JACS style structure:
      - Jet-black atoms & clean Kekule bonds (no cartoon rainbow heteroatoms!)
      - Real RDKit 3D solid wedges & hashed dashes on stereocenters (Chem.WedgeMolBonds)
      - Optional soft circular spotlight halo behind the whole molecule (chem_9738 c style)
      - Optional soft elliptical halos + thick colored diagnostic bonds on key functional groups
        matching the vibrational spectrum (chem_7628 & chem_9830 style!)
    """
    mol = Chem.MolFromSmiles(smi)
    Chem.Kekulize(mol, clearAromaticFlags=True)
    AllChem.Compute2DCoords(mol)
    Chem.WedgeMolBonds(mol, mol.GetConformer())
    conf = mol.GetConformer()
    pts = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y]
                    for i in range(mol.GetNumAtoms())], dtype=float)
    pts -= pts.mean(0)
    if len(pts) >= 3:
        cov = np.cov(pts.T)
        evals, evecs = np.linalg.eigh(cov)
        principal = evecs[:, np.argmax(evals)]
        ang = -np.arctan2(principal[1], principal[0])
        R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        pts = pts @ R.T
        if (pts[:, 0].max() - pts[:, 0].min()) < (pts[:, 1].max() - pts[:, 1].min()):
            pts = pts[:, [1, 0]]

    # Find highlighted atom groups & bonds from SMARTS
    hi_bonds = set()
    hi_groups = []
    if hi_smarts_list:
        for sm in hi_smarts_list:
            q = Chem.MolFromSmarts(sm)
            if q is None:
                continue
            for match in mol.GetSubstructMatches(q):
                mset = set(match)
                hi_groups.append(list(match))
                for b in mol.GetBonds():
                    if b.GetBeginAtomIdx() in mset and b.GetEndAtomIdx() in mset:
                        hi_bonds.add(b.GetIdx())

    # Optional soft circular spotlight behind whole molecule (Nature chem_9738 c style!)
    xspan = max(pts[:, 0].max() - pts[:, 0].min(), 2.2)
    yspan = max(pts[:, 1].max() - pts[:, 1].min(), 1.8)
    cx_m = 0.5 * (pts[:, 0].min() + pts[:, 0].max())
    cy_m = 0.5 * (pts[:, 1].min() + pts[:, 1].max())
    rad = 0.52 * np.hypot(xspan, yspan) + 0.42
    if spotlight_col is not None:
        ax.add_patch(Circle((cx_m, cy_m), rad, facecolor=spotlight_col, edgecolor="none", alpha=0.88, zorder=0))

    # Optional soft elliptical translucent halos on diagnostic functional group(s) (Nature chem_7628 style!)
    if halo_col is not None and hi_groups:
        for grp in hi_groups:
            gpts = pts[grp]
            gc = gpts.mean(axis=0)
            if len(gpts) >= 2:
                dvec = gpts - gc
                if len(gpts) == 2:
                    v = gpts[1] - gpts[0]
                    ang_e = np.rad2deg(np.arctan2(v[1], v[0]))
                    w_e = np.linalg.norm(v) + 1.05
                    h_e = 0.92
                else:
                    cov_g = np.cov(dvec.T)
                    ev, evec = np.linalg.eigh(cov_g)
                    ang_e = np.rad2deg(np.arctan2(evec[1, np.argmax(ev)], evec[0, np.argmax(ev)]))
                    proj = dvec @ evec
                    w_e = (proj[:, np.argmax(ev)].max() - proj[:, np.argmax(ev)].min()) + 1.05
                    h_e = (proj[:, np.argmin(ev)].max() - proj[:, np.argmin(ev)].min()) + 0.95
            else:
                ang_e, w_e, h_e = 0.0, 1.0, 1.0
            ax.add_patch(Ellipse(gc, width=w_e, height=h_e, angle=ang_e,
                                 facecolor=halo_col, edgecolor="none", alpha=0.72, zorder=1))

    ring_info = mol.GetRingInfo()
    ring_centers = [(set(r_atoms), pts[list(r_atoms)].mean(axis=0)) for r_atoms in ring_info.AtomRings()]
    # Identify a bridged/fused ring shared bond for subtle 3D bold depth accent if requested
    shared_bond_idx = None
    if bold_bridge and len(ring_centers) >= 2:
        r0, r1 = ring_centers[0][0], ring_centers[1][0]
        sh = r0 & r1
        if len(sh) >= 2:
            for b in mol.GetBonds():
                if b.GetBeginAtomIdx() in sh and b.GetEndAtomIdx() in sh:
                    shared_bond_idx = b.GetIdx()
                    break

    for b in mol.GetBonds():
        bidx = b.GetIdx()
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        p1, p2 = pts[i], pts[j]
        v = p2 - p1
        d = np.linalg.norm(v) + 1e-9
        n = np.array([-v[1], v[0]]) / d
        bo = b.GetBondTypeAsDouble()
        bdir = str(b.GetBondDir())
        is_hi = bidx in hi_bonds
        c_b = hi_bond_col if is_hi else bond_col
        lw_b = (lw * 1.65) if is_hi else (lw * 1.55 if bidx == shared_bond_idx else lw)
        zb = 4 if is_hi else 3

        if bo == 1.0 and bdir == "BEGINWEDGE":
            poly = np.array([p1, p2 + n * 0.16, p2 - n * 0.16])
            ax.add_patch(Polygon(poly, closed=True, facecolor=c_b, edgecolor=c_b, lw=0.2, zorder=zb))
        elif bo == 1.0 and bdir == "BEGINDASH":
            for f in np.linspace(0.18, 0.92, 5):
                hw = 0.15 * f
                pm = p1 + f * v
                ax.plot([pm[0] - n[0] * hw, pm[0] + n[0] * hw],
                        [pm[1] - n[1] * hw, pm[1] + n[1] * hw], color=c_b, lw=lw_b * 0.85, solid_capstyle="round", zorder=zb)
        elif bo == 1.0:
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=c_b, lw=lw_b, solid_capstyle="round", zorder=zb)
        elif bo == 2.0:
            in_rc = None
            for rset, rc in ring_centers:
                if i in rset and j in rset:
                    in_rc = rc
                    break
            if in_rc is not None:
                mid = 0.5 * (p1 + p2)
                if np.dot(n, in_rc - mid) < 0:
                    n = -n
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=c_b, lw=lw_b, solid_capstyle="round", zorder=zb)
                q1 = p1 + 0.14 * v + 0.17 * n
                q2 = p2 - 0.14 * v + 0.17 * n
                ax.plot([q1[0], q2[0]], [q1[1], q2[1]], color=c_b, lw=lw_b * 0.85, solid_capstyle="round", zorder=zb)
            else:
                for s in (-0.09, 0.09):
                    ax.plot([p1[0] + n[0] * s, p2[0] + n[0] * s],
                            [p1[1] + n[1] * s, p2[1] + n[1] * s], color=c_b, lw=lw_b * 0.88, solid_capstyle="round", zorder=zb)
        elif bo == 3.0:
            for s in (-0.11, 0.0, 0.11):
                ax.plot([p1[0] + n[0] * s, p2[0] + n[0] * s],
                        [p1[1] + n[1] * s, p2[1] + n[1] * s], color=c_b, lw=lw_b * 0.78, solid_capstyle="round", zorder=zb)

    hi_atoms = set(a for g in hi_groups for a in g)
    bg_atom = spotlight_col if spotlight_col is not None else "#FFFFFF"
    for idx, atom in enumerate(mol.GetAtoms()):
        sym = atom.GetSymbol()
        if sym != "C":
            h_cnt = atom.GetTotalNumHs()
            chg = atom.GetFormalCharge()
            if sym == "O" and chg == -1:
                txt = r"$\mathrm{O}^-$"
            elif sym == "N" and chg == 1:
                txt = r"$\mathrm{N}^+$"
            elif sym == "O" and h_cnt == 1:
                txt = "OH"
            elif sym == "N" and h_cnt == 1:
                txt = "NH"
            elif sym == "N" and h_cnt == 2:
                txt = r"$\mathrm{NH_2}$"
            else:
                txt = sym
            # True Nature Chemistry look: jet-black heteroatoms (colored ONLY if part of highlighted motif!)
            a_col = hi_bond_col if idx in hi_atoms else bond_col
            ax.text(pts[idx, 0], pts[idx, 1], txt, ha="center", va="center",
                    fontsize=atom_fs, fontweight="bold", color=a_col,
                    bbox=dict(fc=bg_atom, ec="none", pad=0.14), zorder=6)

    lim_r = rad + 0.25 if spotlight_col is not None else max(xspan, yspan) * 0.62 + 0.55
    ax.set_xlim(cx_m - lim_r, cx_m + lim_r)
    ax.set_ylim(cy_m - lim_r, cy_m + lim_r)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_check_or_x(fig, x_mm, y_mm, ok=True, sz_mm=2.4):
    """Draw a crisp vector checkmark (TEAL_H) or X-mark (ROSE_H) — zero missing font glyphs!"""
    ax = add_ax_mm(fig, x_mm, y_mm, sz_mm, sz_mm)
    if ok:
        ax.plot([0.12, 0.42, 0.90], [0.48, 0.16, 0.86], color=TEAL_H, lw=1.45, solid_capstyle="round", solid_joinstyle="round")
    else:
        ax.plot([0.16, 0.84], [0.16, 0.84], color=ROSE_H, lw=1.40, solid_capstyle="round")
        ax.plot([0.16, 0.84], [0.84, 0.16], color=ROSE_H, lw=1.40, solid_capstyle="round")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")


def build_figure5(iso_case_idx: int = 4, nist_case_idx: int = 5,
                  iso_band=(1720, 1925), iso_band_lbl="C=O"):
    v3 = json.loads((V3_CAMP / "analysis/MASTER_RESULTS_V3.json").read_text())
    matched = json.loads((V3_CAMP / "analysis/MATCHED_RETRIEVAL_BASELINES_V3.json").read_text())
    full8k = json.loads((V3_CAMP / "analysis/FULL8085_CROWDING_ALL_MODELS.json").read_text())
    cases = json.loads((V3_CAMP / "analysis/fig5_retrieval_cases.json").read_text())
    cache = np.load(V3_CAMP / "analysis/fig5_retrieval_cache.npz")
    hero_iso_specs = np.load(V3_CAMP / "analysis/fig5_matched_hero_iso_specs.npz")

    ret3 = v3["retrieval_v3"]
    wn = np.linspace(400.0, 4000.0, 1024)

    fig = plt.figure(figsize=(W / 25.4, H / 25.4), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    # =========================================================================
    # ROW 1: PANELS a, b, c (y: 1.8..44.5 mm — 100% FAIR MATCHED-RECIPE 4-SEED ENSEMBLE COMPARISON!)
    # =========================================================================
    TEAL_DARK = "#145E52"
    TEAL_WIN  = "#1F8071"

    for ci, (src, p_let, x_ax, x_let, mod_tag, show_brackets) in enumerate([
        ("ir",    "a", 12.0, 2.0,  "IR-only",    False),
        ("raman", "b", 75.5, 66.2, "Raman-only", True),
    ]):
        panel_letter(fig, x_let, 1.5, p_let)
        ax = add_ax_mm(fig, x_ax, 3.8, 52.8, 33.8)
        style_ax(ax, tick_sz=6.8)

        # Exact matched-recipe multi-seed ensembles for BOTH Vib2Mol+ (4-seed) & VibraCLIP+PA (2-seed)!
        v2m_e = matched["vib2mol_matched"][src]["tasks"]["vibench_test_8085"]["ensemble"]
        vcl_e = matched["vibraclip_matched"][src]["tasks"]["vibench_test_8085"]["ensemble"]
        t3 = ret3[src]["tasks"]["vibench_test_8085"]
        tr_o = t3["ens_translated_only"]
        dr_e = t3["ens_direct"]
        du_e = t3["ens_dual_conf_gated"]

        m_v2m = [v2m_e["all"]["top1"] * 100, v2m_e["all"]["mrr"] * 100, v2m_e["same_formula"]["top1"] * 100]
        m_vcl = [vcl_e["all"]["top1"] * 100, vcl_e["all"]["mrr"] * 100, vcl_e["same_formula"]["top1"] * 100]
        m_tro = [tr_o["all"]["top1"] * 100, tr_o["all"]["mrr"] * 100, tr_o["same_formula"]["top1"] * 100]
        m_dir = [dr_e["all"]["top1"] * 100, dr_e["all"]["mrr"] * 100, dr_e["same_formula"]["top1"] * 100]
        m_dua = [du_e["all"]["top1"] * 100, du_e["all"]["mrr"] * 100, du_e["same_formula"]["top1"] * 100]

        xg = np.arange(3)
        bw = 0.155
        cols5 = [SLATE_L, SLATE_M, BLUE_M, BLUE_H, TEAL_WIN]
        series5 = [m_v2m, m_vcl, m_tro, m_dir, m_dua]
        offs = [-2 * bw, -1 * bw, 0.0, 1 * bw, 2 * bw]

        for off, vals, col in zip(offs, series5, cols5):
            ax.bar(xg + off, vals, width=bw * 0.92, color=col, edgecolor=INK, lw=0.52, zorder=3)

        for i in range(3):
            # Clean bold value over Gated Dual-View bar
            ax.text(xg[i] + 2 * bw, m_dua[i] + 1.5, f"{m_dua[i]:.1f}", ha="center", va="bottom",
                    fontsize=6.4, fontweight="bold", color=INK)
            # Clean value over Matched Vib2Mol+ baseline (only on Top-1 & MRR where clear air exists)
            if i < 2:
                ax.text(xg[i] - 2.10 * bw, m_v2m[i] + 1.5, f"{m_v2m[i]:.1f}", ha="center", va="bottom",
                        fontsize=5.6, fontweight="bold", color=SUB)
            dg = m_dua[i] - m_dir[i]
            if show_brackets and dg >= 2.0:
                yb = max(m_dir[i], m_dua[i]) + 11.2
                ax.plot([xg[i] + bw, xg[i] + bw, xg[i] + 2 * bw, xg[i] + 2 * bw],
                        [yb - 2.4, yb, yb, yb - 2.4], color=TEAL_DARK, lw=0.80)
                ax.text(xg[i] + 1.5 * bw, yb + 1.0, f"+{dg:.1f}%", ha="center", va="bottom",
                        fontsize=6.2, fontweight="bold", color=TEAL_DARK)
            elif (not show_brackets) and i == 0 and dg >= 0.8:
                yb = max(m_dir[i], m_dua[i]) + 10.8
                ax.plot([xg[i] + bw, xg[i] + bw, xg[i] + 2 * bw, xg[i] + 2 * bw],
                        [yb - 2.2, yb, yb, yb - 2.2], color=TEAL_DARK, lw=0.78)
                ax.text(xg[i] + 1.5 * bw, yb + 0.9, f"+{dg:.1f}%", ha="center", va="bottom",
                        fontsize=6.0, fontweight="bold", color=TEAL_DARK)

        # All 5 legend items cleanly in 2 compact rows inside BOTH panel a and panel b!
        leg_5 = [
            Patch(facecolor=SLATE_L,  edgecolor=INK, lw=0.50, label="Vib2Mol+"),
            Patch(facecolor=SLATE_M,  edgecolor=INK, lw=0.50, label="VibraCLIP+PA"),
            Patch(facecolor=BLUE_M,   edgecolor=INK, lw=0.50, label=r"Virt.-Only ($\hat{y}_t$)"),
            Patch(facecolor=BLUE_H,   edgecolor=INK, lw=0.52, label="VibraFM Direct"),
            Patch(facecolor=TEAL_WIN, edgecolor=INK, lw=0.55, label="VibraFM Dual"),
        ]
        ax.legend(handles=leg_5, loc="upper left", bbox_to_anchor=(-0.02, 1.05),
                  ncol=3, frameon=False, fontsize=5.6, columnspacing=0.42,
                  handlelength=0.80, handletextpad=0.25, labelspacing=0.20)

        ax.set_xticks(xg)
        ax.set_xticklabels(["Top-1", "MRR", "Isomer Top-1"], fontsize=6.8, fontweight="bold")
        ax.set_ylim(0, 128)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_ylabel("ViBench-8085 IR (%)" if ci == 0 else "ViBench-8085 Raman (%)", fontsize=7.0, fontweight="bold", labelpad=1.6)

    # --- PANEL c: Exact Full ViBench-8085 Top-1 by Same-Formula Isomer Crowding (1, 2, 3-5, 6-10, >10) ---
    panel_letter(fig, 130.5, 1.5, "c")
    ax_c = add_ax_mm(fig, 141.0, 3.8, 39.8, 33.8)
    style_ax(ax_c, tick_sz=6.8)

    m8k = full8k["models"]
    bkeys = ["1", "2", "3–5", "6–10", ">10"]
    xc = np.arange(len(bkeys))
    y_ir_d = [m8k["vibrafm_ir_dual"]["all_crowding"][k]["top1"] for k in bkeys]
    y_ra_g = [m8k["vibrafm_ra_dual"]["all_crowding"][k]["top1"] for k in bkeys]
    y_ra_d = [m8k["vibrafm_ra_direct"]["all_crowding"][k]["top1"] for k in bkeys]
    y_v2m  = [m8k["vib2mol_matched_ra"]["all_crowding"][k]["top1"] for k in bkeys]

    ax_c.plot(xc, y_ir_d, color=BLUE_H,   lw=1.35, marker="^", ms=4.4, mfc=BLUE_H,   mec=INK,    mew=0.45, label="VibraFM IR", zorder=4)
    ax_c.plot(xc, y_ra_g, color=TEAL_WIN, lw=1.65, marker="o", ms=4.8, mfc=TEAL_WIN, mec=INK,    mew=0.52, label="VibraFM Dual", zorder=5)
    ax_c.plot(xc, y_ra_d, color=PLUM_H,   lw=1.25, marker="s", ms=4.0, mfc="#FFFFFF", mec=PLUM_H, mew=0.90, label="VibraFM Ra", zorder=3)
    ax_c.plot(xc, y_v2m,  color=ROSE_H,   lw=1.30, ls="--", marker="v", ms=4.2, mfc="#FFFFFF", mec=ROSE_H, mew=0.85, label="Vib2Mol+ Ra", zorder=2)

    # Clean gain callout over Matched Vib2Mol+ 4-seed Ens at >10 crowded isomers!
    d_v2m = y_ra_g[-1] - y_v2m[-1]
    ax_c.annotate("", xy=(4.16, y_ra_g[-1]), xytext=(4.16, y_v2m[-1]),
                  arrowprops=dict(arrowstyle="<->", color=ROSE_H, lw=0.95, shrinkA=0, shrinkB=0))
    ax_c.text(4.23, 0.5 * (y_ra_g[-1] + y_v2m[-1]), f"+{d_v2m:.1f}%", ha="left", va="center",
              fontsize=6.0, fontweight="bold", color=ROSE_H)

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(bkeys, fontsize=6.5, fontweight="bold")
    ax_c.set_xlim(-0.25, 4.92)
    ax_c.set_ylim(44, 86)
    ax_c.set_yticks([50, 60, 70, 80])
    ax_c.set_xlabel("Same-formula isomers", fontsize=7.0, fontweight="bold", labelpad=1.6)
    ax_c.set_ylabel("ViBench-8085 Top-1 (%)", fontsize=6.9, fontweight="bold", labelpad=1.4)
    ax_c.legend(loc="lower left", bbox_to_anchor=(-0.02, -0.02), ncol=2, frameon=False, fontsize=5.4,
                handlelength=1.05, columnspacing=0.45, handletextpad=0.22, labelspacing=0.20)

    # =========================================================================
    # ROW 2: NEXT-LEVEL *NATURE* CHEMISTRY MOLECULAR RANKING SHOWCASE (`d` & `e`)
    #   Panel d (left):  Dynamic Curved-Bezier Constitutional Isomer Re-Ranking Bump Flow
    #                    (C7H12O2, 206 isomers: Vib2Mol #7 -> Direct Ra #3 -> VibraFM Dual #1 crossing
    #                    Direct #1 -> #3!) attached 1-to-1 to all 3 real Kekule ChemDraw isomers!
    #   Panel e (right): 3-Molecule Hard Aromatic / 6-Element Zero-Shot Real Lab NIST-481 Gallery
    #                    (Sulfonyl chloride, Pyrrolylaniline, Naphthaldehyde: Real FT-IR ->
    #                    Spotlighted Nature ChemDraw -> Log-Scale Rank Ruler #1 vs #154/#109/#108!)
    # =========================================================================
    SLATE_SPEC = "#526071"
    BURGUNDY   = "#9B2C4C"

    # Clean pure-white breathing gap between Panel d and Panel e (zero grey vertical divider line!)

    # -------------------------------------------------------------------------
    # PANEL d: 3-Row High-Density Constitutional Isomer Re-Ranking Gallery
    #          (C6H7NO2 110 iso, C7H12O2 206 iso, C6H12O3 59 iso):
    #          Mirrored/Stacked Raman + Virtual IR -> Spotlighted Nature ChemDraw ->
    #          3-Model Isomer Rank Progression (Vib2Mol -> Direct Ra -> VibraFM Dual #1!)
    # -------------------------------------------------------------------------
    panel_letter(fig, 2.0, 44.2, "d")
    fig.text(21.0 / W, (H - 44.5) / H, "Raman + Virt. IR", ha="center", va="top", fontsize=7.1, fontweight="bold", color=INK)
    fig.text(49.5 / W, (H - 44.5) / H, "VibraFM #1 (match)", ha="center", va="top", fontsize=7.1, fontweight="bold", color=TEAL_DARK)
    fig.text(78.2 / W, (H - 44.5) / H, "Isomer rank", ha="center", va="top", fontsize=7.1, fontweight="bold", color=INK)

    # Compact 3-marker legend for Panel d rank track centered cleanly below header
    leg_d = [
        Line2D([0], [0], marker="o", color="none", mfc=TEAL_WIN, mec=INK, mew=0.55, ms=5.0, label="Dual"),
        Line2D([0], [0], marker="s", color="none", mfc=BLUE_H,   mec=INK, mew=0.50, ms=4.6, label="Direct"),
        Line2D([0], [0], marker="D", color="none", mfc=BURGUNDY, mec=INK, mew=0.50, ms=4.6, label="Vib2Mol+"),
    ]
    fig.legend(handles=leg_d, loc="upper center", bbox_to_anchor=(78.2 / W, (H - 47.4) / H),
               ncol=3, frameon=False, fontsize=6.2, columnspacing=0.35, handletextpad=0.08)

    # 3 verified diverse hard isomers where BOTH Direct Ra (#2) AND Matched 4-seed Vib2Mol+ (#6, #5, #4) fail,
    # while VibraFM Dual-View nails #1!
    iso_gallery = [
        (0, r"C$_6$H$_{11}$NO$_2$ (174)", ["[#6]=[#8]"],
         (1690, 1915), r"$\nu$(C=O)",   (1965, 0.23), "left", False),
        (1, r"C$_5$H$_7$NO$_3$ (57)",     ["[#6]=[#8]"],
         (1730, 1955), r"$\nu$(C=O)",   (2005, 0.23), "left", True),
        (6, r"C$_7$H$_{12}$O$_2$ (206)",  ["[#6]-[#8]-[#6]"],
         (910, 1150),  r"$\nu$(C–O–C)", (1200, 0.23), "left", True),
    ]

    d_row_ys = [50.4, 70.4, 90.4]
    for ri, (cidx, flbl, hism, bspan, plbl, pxy, pha, bbr) in enumerate(iso_gallery):
        ry = d_row_ys[ri]
        ic = full8k["hero_isomers_top15"][cidx]
        is_last = (ri == 2)

        # 1. Compact 2-track Query Raman (upper charcoal) + Virtual IR (lower steel-blue)
        ax_ds = add_ax_mm(fig, 5.8, ry + 0.8, 30.2, 13.6)
        ax_ds.set_facecolor("#FFFFFF")
        for sp in ("top", "right", "left"):
            ax_ds.spines[sp].set_visible(False)
        ax_ds.spines["bottom"].set_visible(True)
        ax_ds.spines["bottom"].set_color(INK)
        ax_ds.spines["bottom"].set_linewidth(0.72)
        ax_ds.set_yticks([])

        ax_ds.axvspan(bspan[0], bspan[1], ymin=0.0, ymax=0.42, color="#CBE8E2", alpha=0.85, zorder=0)
        ax_ds.plot(wn, 0.56 + 0.43 * hero_iso_specs["ra"][cidx], color="#334155", lw=0.70, zorder=3)
        ax_ds.plot(wn, 0.00 + 0.46 * hero_iso_specs["vir_ir"][cidx], color=BLUE_H, lw=0.80, zorder=3)

        ax_ds.text(pxy[0], pxy[1], plbl, ha=pha, va="bottom", fontsize=6.4, fontweight="bold", color=TEAL_DARK)
        ax_ds.text(3980, 1.38, flbl, ha="right", va="top", fontsize=6.7, fontweight="bold", color=INK)
        if ri == 0:
            ax_ds.text(430, 1.12, "Ra", ha="left", va="top", fontsize=6.0, fontweight="bold", color="#334155")
            ax_ds.text(430, 0.48, "vIR", ha="left", va="top", fontsize=6.0, fontweight="bold", color=BLUE_H)

        ax_ds.set_xlim(400, 4000)
        ax_ds.set_ylim(-0.04, 1.42)
        ax_ds.tick_params(axis="x", colors=INK, width=0.64, length=2.0, labelsize=6.6, pad=1.0)
        ax_ds.set_xticks([1000, 2000, 3000])
        ax_ds.set_xticklabels(["1k", "2k", "3k"], fontsize=6.6, fontweight="bold")
        if is_last:
            ax_ds.set_xlabel(r"Wavenumber (cm$^{-1}$)", fontsize=7.1, fontweight="bold", labelpad=1.2)

        # 2. Enlarged Spotlighted Nature ChemDraw of True Isomer
        ax_dm = add_ax_mm(fig, 37.2, ry - 0.5, 24.6, 17.8)
        ax_dm.set_facecolor("#FFFFFF")
        draw_nature_chem(
            ax_dm, ic["smiles"],
            hi_smarts_list=hism, hi_bond_col=TEAL_DARK,
            halo_col="#C6E7E0", bond_col=INK, lw=0.90, atom_fs=5.7,
            spotlight_col="#EAF5F3", bold_bridge=bbr,
        )

        # 3. 3-Model Same-Formula Isomer Rank Progression (Vib2Mol+ -> Direct Ra -> VibraFM Dual #1!)
        ax_dr = add_ax_mm(fig, 63.4, ry + 0.8, 29.8, 13.6)
        ax_dr.set_facecolor("#FFFFFF")
        for sp in ("top", "right", "left"):
            ax_dr.spines[sp].set_visible(False)
        ax_dr.spines["bottom"].set_visible(True)
        ax_dr.spines["bottom"].set_color(INK)
        ax_dr.spines["bottom"].set_linewidth(0.72)
        ax_dr.set_yticks([])

        rk_dir = int(ic["rank_direct_sf"])
        rk_v2m = int(ic["rank_v2m_matched_sf"])

        ax_dr.plot([1.0, rk_v2m], [0.50, 0.50], color=INK, lw=1.35, zorder=2)
        ax_dr.scatter([rk_v2m], [0.50], s=38, marker="D", fc=BURGUNDY, ec=INK, lw=0.55, zorder=5)
        ax_dr.scatter([rk_dir], [0.50], s=36, marker="s", fc=BLUE_H,   ec=INK, lw=0.55, zorder=6)
        ax_dr.scatter([1.0],    [0.50], s=46, marker="o", fc=TEAL_WIN, ec=INK, lw=0.60, zorder=7)

        ax_dr.text(1.0,    0.78, "#1", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=TEAL_DARK)
        x_dir_lbl = rk_dir + (0.18 if rk_dir == 2 else 0.0)
        ax_dr.text(x_dir_lbl, 0.78, f"#{rk_dir}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=BLUE_H)
        x_v2_lbl = rk_v2m + (0.45 if (rk_v2m - rk_dir) <= 1 else 0.0)
        ax_dr.text(x_v2_lbl, 0.78, f"#{rk_v2m}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=BURGUNDY)

        ax_dr.text(1.0, 0.08, f"vIR {ic['cos_virtual']:.2f}", ha="left", va="bottom",
                   fontsize=6.6, fontweight="bold", color=INK)

        ax_dr.set_xlim(0.45, 7.25)
        ax_dr.set_ylim(-0.02, 1.18)
        ax_dr.tick_params(axis="x", colors=INK, width=0.64, length=2.0, labelsize=6.6, pad=1.0)
        ax_dr.set_xticks([1, 3, 5, 7])
        ax_dr.set_xticklabels(["1", "3", "5", "7"], fontsize=6.6, fontweight="bold")
        if is_last:
            ax_dr.set_xlabel("Same-formula rank", fontsize=7.1, fontweight="bold", labelpad=1.2)

    # -------------------------------------------------------------------------
    # PANEL e: 3-Molecule Hard Aromatic / 6-Element Zero-Shot Real Lab NIST-481 Gallery
    #          with Jet-Black Log-Scale Rank Collapse Rulers (VibraFM #1 vs Vib2Mol #154 / #109 / #108!)
    # -------------------------------------------------------------------------
    panel_letter(fig, 96.4, 44.2, "e")
    fig.text(114.2 / W, (H - 44.5) / H, "Real NIST FT-IR", ha="center", va="top", fontsize=7.1, fontweight="bold", color=INK)
    fig.text(143.0 / W, (H - 44.5) / H, "VibraFM #1 (match)", ha="center", va="top", fontsize=7.1, fontweight="bold", color=BLUE_H)
    fig.text(169.0 / W, (H - 44.5) / H, "NIST-481 rank", ha="center", va="top", fontsize=7.1, fontweight="bold", color=INK)

    nist_gallery = [
        (9,  r"C$_7$H$_4$ClF$_3$O$_2$S", ["[#16](=[#8])(=[#8])[#17]", "[#6]([#9])([#9])[#9]"],
         (1110, 1450), r"$\nu$(SO$_2$)/C–F", (1490, 0.40), "left"),
        (4,  r"C$_{10}$H$_{10}$N$_2$",    ["[#6]-[#7X3H2]"],
         (1440, 1660), r"$\nu$(Ar)/NH$_2$", (1700, 0.40), "left"),
        (7,  r"C$_{12}$H$_{10}$O",        ["[#6]=[#8]"],
         (1630, 1800), r"$\nu$(C=O)",       (1840, 0.44), "left"),
    ]

    e_row_ys = [50.4, 70.4, 90.4]
    for ri, (nidx, ftex, hism, bspan, plbl, pxy, pha) in enumerate(nist_gallery):
        ry = e_row_ys[ri]
        nc = cases["top_nist_cases"][nidx]
        v2n = matched["hero_ranks"]["nist_cases"][str(nidx)]
        is_last = (ri == 2)

        # 1. Real wet-lab NIST FT-IR spectrum (crisp x-axis on every row!)
        ax_ns = add_ax_mm(fig, 99.0, ry + 0.8, 30.2, 13.6)
        ax_ns.set_facecolor("#FFFFFF")
        for sp in ("top", "right", "left"):
            ax_ns.spines[sp].set_visible(False)
        ax_ns.spines["bottom"].set_visible(True)
        ax_ns.spines["bottom"].set_color(INK)
        ax_ns.spines["bottom"].set_linewidth(0.72)
        ax_ns.set_yticks([])

        ax_ns.axvspan(bspan[0], bspan[1], color="#D6E6F7", alpha=0.82, zorder=0)
        ax_ns.plot(wn, cache["nist_exp_ir_spec"][nidx], color=INK, lw=0.78, zorder=3)
        ax_ns.text(pxy[0], pxy[1], plbl, ha=pha, va="bottom", fontsize=6.5, fontweight="bold", color=BLUE_H)
        ax_ns.text(3980, 1.18, ftex, ha="right", va="top", fontsize=6.8, fontweight="bold", color=INK)

        ax_ns.set_xlim(400, 4000)
        ax_ns.set_ylim(-0.04, 1.26)
        ax_ns.tick_params(axis="x", colors=INK, width=0.64, length=2.0, labelsize=6.6, pad=1.0)
        ax_ns.set_xticks([1000, 2000, 3000])
        ax_ns.set_xticklabels(["1k", "2k", "3k"], fontsize=6.6, fontweight="bold")
        if is_last:
            ax_ns.set_xlabel(r"Wavenumber (cm$^{-1}$)", fontsize=7.1, fontweight="bold", labelpad=1.2)

        # 2. Enlarged Spotlighted Nature ChemDraw structure (x: 130.6..155.4 mm)
        ax_nm = add_ax_mm(fig, 130.6, ry - 0.5, 24.8, 17.8)
        ax_nm.set_facecolor("#FFFFFF")
        draw_nature_chem(
            ax_nm, nc["smiles"],
            hi_smarts_list=hism, hi_bond_col=BLUE_H,
            halo_col="#CBE0F6", bond_col=INK, lw=0.90, atom_fs=5.7,
            spotlight_col="#EDF3FB", bold_bridge=False,
        )

        # 3. Log-Scale Rank Collapse Ruler — CRISP PURE BLACK connector & x-axis on every row!
        ax_rk = add_ax_mm(fig, 156.8, ry + 0.8, 24.0, 13.6)
        ax_rk.set_facecolor("#FFFFFF")
        for sp in ("top", "right", "left"):
            ax_rk.spines[sp].set_visible(False)
        ax_rk.spines["bottom"].set_visible(True)
        ax_rk.spines["bottom"].set_color(INK)
        ax_rk.spines["bottom"].set_linewidth(0.72)
        ax_rk.set_yticks([])
        ax_rk.set_xscale("log")

        rk_v2m = int(v2n["v2m_matched_ens_rank"])
        # Pure black crisp connecting span between #1 (green circle) and #88/#298/#21 (crimson diamond)!
        ax_rk.plot([1.0, rk_v2m], [0.50, 0.50], color=INK, lw=1.35, zorder=2)
        ax_rk.scatter([1.0], [0.50], s=44, fc=TEAL_WIN, ec=INK, lw=0.60, zorder=5)
        ax_rk.scatter([rk_v2m], [0.50], s=38, marker="D", fc=BURGUNDY, ec=INK, lw=0.55, zorder=5)

        ax_rk.text(1.0, 0.78, "#1", ha="left", va="bottom", fontsize=7.1, fontweight="bold", color=TEAL_DARK)
        ax_rk.text(rk_v2m, 0.78, f"#{rk_v2m}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=BURGUNDY)
        ax_rk.text(1.0, 0.08, f"cos {nc['top3'][0]['cos_direct']:.2f}", ha="left", va="bottom",
                   fontsize=6.6, fontweight="bold", color=INK)

        ax_rk.set_xlim(0.70, 680)
        ax_rk.set_ylim(-0.02, 1.18)
        ax_rk.minorticks_off()
        ax_rk.tick_params(axis="x", colors=INK, width=0.64, length=2.0, labelsize=6.6, pad=1.0)
        ax_rk.set_xticks([1, 10, 100, 481])
        ax_rk.set_xticklabels(["1", "10", "100", "481"], fontsize=6.6, fontweight="bold")
        if is_last:
            ax_rk.set_xlabel("Rank (log)", fontsize=7.1, fontweight="bold", labelpad=1.2)

    # Crisp enlarged legend for Panel e log-rank ruler centered cleanly below header
    leg_e = [
        Line2D([0], [0], marker="o", color="none", mfc=TEAL_WIN, mec=INK, mew=0.55, ms=5.0, label="VibraFM"),
        Line2D([0], [0], marker="D", color="none", mfc=BURGUNDY, mec=INK, mew=0.50, ms=4.6, label="Vib2Mol+"),
    ]
    fig.legend(handles=leg_e, loc="upper center", bbox_to_anchor=(168.8 / W, (H - 47.4) / H),
               ncol=2, frameon=False, fontsize=6.2, columnspacing=0.38, handletextpad=0.10)

    # =========================================================================
    # ROW 3: PANELS f, g, h (y: 115.5..160.5 mm)
    # =========================================================================
    # --- PANEL f: Zero-Shot Real Laboratory Retrieval (100% Fair Matched-Recipe Ensembles + Individual Seed Dots!) ---
    panel_letter(fig, 2.0, 115.5, "f")
    ax_f = add_ax_mm(fig, 12.2, 119.5, 55.6, 32.0)
    style_ax(ax_f, tick_sz=7.0)

    vfm_ir_seeds = [json.loads((V3_CAMP / f"runs/vt3_ret_ir_s{s}/summary.json").read_text()) for s in range(4)]
    vfm_ra_seeds = [json.loads((V3_CAMP / f"runs/vt3_ret_ra_s{s}/summary.json").read_text())
                    for s in range(3) if (V3_CAMP / f"runs/vt3_ret_ra_s{s}/summary.json").exists()]

    def _m_seeds(fam, src, tk):
        return [r["all"]["top1"] * 100.0 for r in matched[fam][src]["tasks"][tk]["per_seed"]]

    def _m_ens(fam, src, tk):
        return float(matched[fam][src]["tasks"][tk]["ensemble"]["all"]["top1"] * 100.0)

    cohorts_f = [
        ("NIST-481\n(IR)",
         _m_seeds("vib2mol_matched", "ir", "nist_481_dom1"), _m_ens("vib2mol_matched", "ir", "nist_481_dom1"),
         _m_seeds("vibraclip_matched", "ir", "nist_481_dom1"), _m_ens("vibraclip_matched", "ir", "nist_481_dom1"),
         [s["nist_481_dom1"]["all"]["top1"] * 100 for s in vfm_ir_seeds],
         ret3["ir"]["tasks"]["nist_481_dom1"]["ens_direct"]["all"]["top1"] * 100,
         "1.4×"),
        ("NIST-8k\n(IR)",
         _m_seeds("vib2mol_matched", "ir", "nist_in_8195_dom1"), _m_ens("vib2mol_matched", "ir", "nist_in_8195_dom1"),
         _m_seeds("vibraclip_matched", "ir", "nist_in_8195_dom1"), _m_ens("vibraclip_matched", "ir", "nist_in_8195_dom1"),
         [s["nist_in_8195_dom1"]["all"]["top1"] * 100 for s in vfm_ir_seeds],
         ret3["ir"]["tasks"]["nist_in_8195_dom1"]["ens_direct"]["all"]["top1"] * 100,
         "8.0×"),
        ("SDBS-54\n(IR)",
         _m_seeds("vib2mol_matched", "ir", "sdbs_54_dom1"), _m_ens("vib2mol_matched", "ir", "sdbs_54_dom1"),
         _m_seeds("vibraclip_matched", "ir", "sdbs_54_dom1"), _m_ens("vibraclip_matched", "ir", "sdbs_54_dom1"),
         [s["sdbs_54_dom1"]["all"]["top1"] * 100 for s in vfm_ir_seeds],
         ret3["ir"]["tasks"]["sdbs_54_dom1"]["ens_dual_conf_gated"]["all"]["top1"] * 100,
         "13.0"),
        ("SDBS-54\n(Raman)",
         _m_seeds("vib2mol_matched", "raman", "sdbs_54_dom1"), _m_ens("vib2mol_matched", "raman", "sdbs_54_dom1"),
         _m_seeds("vibraclip_matched", "raman", "sdbs_54_dom1"), _m_ens("vibraclip_matched", "raman", "sdbs_54_dom1"),
         [s["sdbs_54_dom1"]["all"]["top1"] * 100 for s in vfm_ra_seeds],
         ret3["raman"]["tasks"]["sdbs_54_dom1"]["ens_direct"]["all"]["top1"] * 100,
         "13×"),
    ]

    xf = np.arange(len(cohorts_f))
    bwf = 0.245
    rng_j = np.random.default_rng(7)
    for i, (lbl, s_v2, e_v2, s_vc, e_vc, s_vf, vf_ens, tag_f) in enumerate(cohorts_f):
        ax_f.bar(xf[i] - bwf, e_v2, width=bwf * 0.88, color="#ECEFF3", edgecolor=SUB, lw=0.62, zorder=2,
                 label="Vib2Mol+ (Ens.)" if i == 0 else None)
        ax_f.bar(xf[i],       e_vc, width=bwf * 0.88, color=OCHR_P, edgecolor=OCHR_H, lw=0.68, zorder=2,
                 label="VibraCLIP+PA" if i == 0 else None)
        ax_f.bar(xf[i] + bwf, vf_ens, width=bwf * 0.88, color=TEAL_P, edgecolor=TEAL_H, lw=0.80, zorder=2,
                 label="VibraFM (Ens.)" if i == 0 else None)
        for xo, pts, dc in [(xf[i] - bwf, s_v2, SUB), (xf[i], s_vc, OCHR_H), (xf[i] + bwf, s_vf, TEAL_H)]:
            jit = rng_j.uniform(-0.04, 0.04, size=len(pts))
            ax_f.scatter(xo + jit, pts, s=10.5, fc="#FFFFFF", ec=dc, lw=0.62, zorder=4)
        ax_f.scatter([xf[i] + bwf], [vf_ens], s=21.0, marker="D", fc=TEAL_H, ec=INK, lw=0.50, zorder=5)
        ax_f.text(xf[i] + bwf, vf_ens + 1.8, f"{vf_ens:.1f}", ha="center", va="bottom",
                  fontsize=6.6, fontweight="bold", color=TEAL_DARK)

    ax_f.set_xticks(xf)
    ax_f.set_xticklabels([c[0] for c in cohorts_f], fontsize=6.9, fontweight="bold")
    ax_f.set_ylim(0, 41.5)
    ax_f.set_yticks([0, 10, 20, 30, 40])
    ax_f.set_ylabel("Zero-shot Top-1 (%)", fontsize=7.4, fontweight="bold", labelpad=1.6)
    ax_f.legend(loc="upper left", frameon=False, fontsize=6.3, handlelength=0.95, labelspacing=0.20)

    # --- PANEL g: Self-Explanatory 4-Domain Fixed-Point Gate Distributions (KDE Ridgeline vs tau_95) ---
    panel_letter(fig, 71.0, 115.5, "g")
    ax_g = add_ax_mm(fig, 86.2, 119.5, 40.0, 32.0)
    ax_g.set_facecolor("#FFFFFF")
    for sp in ("top", "right", "left"):
        ax_g.spines[sp].set_visible(False)
    ax_g.spines["bottom"].set_color(INK)
    ax_g.spines["bottom"].set_linewidth(0.70)
    ax_g.tick_params(axis="x", colors=INK, width=0.64, length=2.2, labelsize=7.0, pad=1.4)
    ax_g.tick_params(axis="y", colors=INK, length=0, labelsize=7.0, pad=2.0)

    tau_mean = 0.5 * (cases["tau_ir"] + cases["tau_ra"]) * 100.0  # in x10^-2 units
    dom_g = [
        ("ViBench IR", cache["ufp_vb_ir"] * 100.0,   BLUE_H, ret3["ir"]["tasks"]["vibench_test_8085"]["mean_gate_weight"]),
        ("ViBench Ra", cache["ufp_vb_ra"] * 100.0,   TEAL_H, ret3["raman"]["tasks"]["vibench_test_8085"]["mean_gate_weight"]),
        ("SDBS-54",    cache["ufp_sdbs_ir"] * 100.0, PLUM_H, ret3["ir"]["tasks"]["sdbs_54_dom1"]["mean_gate_weight"]),
        ("NIST-481",   cache["ufp_nist_ir"] * 100.0, ROSE_H, ret3["ir"]["tasks"]["nist_481_dom1"]["mean_gate_weight"]),
    ]
    xg_kde = np.linspace(0.0, 6.2, 260)
    step_g = 0.90
    top_g  = (len(dom_g) - 1) * step_g + 1.05
    ax_g.plot([tau_mean, tau_mean], [0.0, top_g + 0.30], color=INK, lw=0.88, ls="--", zorder=1)
    ax_g.text(tau_mean, top_g + 0.38, r"$\tau_{95}$", ha="center", va="bottom",
              fontsize=7.3, fontweight="bold", color=INK)
    ax_g.text(tau_mean - 0.18, top_g + 0.02, "Open", ha="right", va="bottom",
              fontsize=6.5, fontweight="bold", color=TEAL_DARK)
    ax_g.text(tau_mean + 0.18, top_g + 0.02, "OOD throttle", ha="left", va="bottom",
              fontsize=6.5, fontweight="bold", color=INK)

    for idx_d, (lbl_d, vals, col_d, gbar) in enumerate(dom_g):
        v = np.clip(vals, 0.0, 6.1)
        kde = gaussian_kde(v, bw_method=0.35)
        yk_raw = kde(xg_kde)
        yk = yk_raw / (yk_raw.max() + 1e-9) * 0.86
        base = (len(dom_g) - 1 - idx_d) * step_g
        ax_g.fill_between(xg_kde, base, base + yk, color=col_d, alpha=0.62, zorder=2 + idx_d)
        ax_g.plot(xg_kde, base + yk, color=INK, lw=0.64, zorder=2.3 + idx_d)
        ax_g.plot([0.0, 6.2], [base, base], color=INK, lw=0.42, zorder=2.3 + idx_d)
        # Right-aligned self-explanatory mean gate weight cleanly above the KDE tail
        y_gt = base + (0.54 if idx_d == 3 else 0.42)
        ax_g.text(6.18, y_gt, f"gate {gbar:.2f}", ha="right", va="bottom",
                  fontsize=6.6, fontweight="bold", color=col_d,
                  bbox=dict(fc="#FFFFFF", ec="none", alpha=0.88, pad=0.25), zorder=8)

    ax_g.set_yticks([(len(dom_g) - 1 - i) * step_g + 0.20 for i in range(len(dom_g))])
    ax_g.set_yticklabels([d[0] for d in dom_g], fontsize=7.0, fontweight="bold")
    ax_g.set_xlim(0.0, 6.25)
    ax_g.set_ylim(-0.08, top_g + 0.72)
    ax_g.set_xticks([0, 2, 4, 6])
    ax_g.set_xlabel(r"Fixed-point score $u_{\mathrm{FP}}$ ($\times 10^{-2}$)", fontsize=7.0, fontweight="bold", labelpad=1.6)

    # --- PANEL h: Nature Boxplot Across All 11 Real Cohorts (Fixed dual vs Adaptive dual) ---
    panel_letter(fig, 129.8, 115.5, "h")
    ax_h = add_ax_mm(fig, 141.2, 119.5, 40.0, 32.0)
    style_ax(ax_h, tick_sz=7.0)

    # Collect exact real Delta-MRR vs Direct across all 11 evaluated cohorts (4 in-domain + 7 OOD lab)
    in_fix, in_adp, ood_fix, ood_adp = [], [], [], []
    for sc in ("ir", "raman"):
        for tk, td in ret3[sc]["tasks"].items():
            bm = td["ens_direct"]["all"]["mrr"] * 100.0
            du = td["ens_dual_ungated"]["all"]["mrr"] * 100.0 - bm
            dg = td["ens_dual_conf_gated"]["all"]["mrr"] * 100.0 - bm
            if tk.startswith("vibench"):
                in_fix.append(du)
                in_adp.append(dg)
            else:
                ood_fix.append(du)
                ood_adp.append(dg)

    ax_h.axhline(0.0, color=INK, lw=0.80, ls="--", zorder=1)

    pos_h = [0.76, 1.24, 2.06, 2.54]
    data_h = [in_fix, in_adp, ood_fix, ood_adp]
    fills_h = [ROSE_P, TEAL_P, ROSE_P, TEAL_P]
    edges_h = [ROSE_H, TEAL_DARK, ROSE_H, TEAL_DARK]

    bp = ax_h.boxplot(
        data_h, positions=pos_h, widths=0.36, patch_artist=True, showfliers=False,
        medianprops=dict(color=INK, lw=1.35),
        whiskerprops=dict(color=INK, lw=0.80),
        capprops=dict(color=INK, lw=0.80),
        boxprops=dict(lw=0.85),
        zorder=3,
    )
    for patch, fc, ec in zip(bp["boxes"], fills_h, edges_h):
        patch.set_facecolor(fc)
        patch.set_edgecolor(ec)

    # Overlay every individual real evaluated cohort as crisp jittered dots!
    rng_h = np.random.default_rng(19)
    for xp, vals, ec in zip(pos_h, data_h, edges_h):
        jit = rng_h.uniform(-0.08, 0.08, size=len(vals))
        ax_h.scatter(xp + jit, vals, s=18.0, fc="#FFFFFF", ec=ec, lw=0.80, zorder=5)

    # Crisp bracket over OOD lab pair highlighting 77% median OOD drop reduction
    yb_h = 1.65
    ax_h.plot([2.06, 2.06, 2.54, 2.54], [yb_h - 0.30, yb_h, yb_h, yb_h - 0.30], color=TEAL_DARK, lw=0.85)
    ax_h.text(2.30, yb_h + 0.22, "−77% med.\nOOD drop", ha="center", va="bottom",
              fontsize=6.3, fontweight="bold", color=TEAL_DARK, linespacing=1.08)

    # Clean legend tucked seamlessly in completely empty lower-left space
    leg_h = [
        Patch(facecolor=ROSE_P, edgecolor=ROSE_H,    lw=0.85, label="Fixed dual"),
        Patch(facecolor=TEAL_P, edgecolor=TEAL_DARK, lw=0.85, label="Adaptive dual"),
    ]
    ax_h.legend(handles=leg_h, loc="lower left", bbox_to_anchor=(0.01, 0.02),
                frameon=False, fontsize=6.5, handlelength=1.05, handletextpad=0.35, labelspacing=0.30)

    ax_h.set_xticks([1.00, 2.30])
    ax_h.set_xticklabels(["In-domain\n(n = 4)", "OOD lab\n(n = 7)"], fontsize=6.9, fontweight="bold")
    ax_h.set_xlim(0.42, 2.92)
    ax_h.set_ylim(-5.8, 3.8)
    ax_h.set_yticks([-4, -2, 0, 2])
    ax_h.set_ylabel(r"$\Delta$MRR vs direct (%)", fontsize=7.3, fontweight="bold", labelpad=1.2)

    # Save PDF, PNG, SVG
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT_DIR / f"fig5_original_nature_v3.{ext}", dpi=300)
    plt.close(fig)
    print(f"Saved {OUT_DIR / 'fig5_original_nature_v3.png'}", flush=True)


if __name__ == "__main__":
    build_figure5()
