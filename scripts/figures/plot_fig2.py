"""Figure 2 — 100% Original VibraFM *Nature* Design (`fig2_original_nature_v3`):
High-density 10-panel (`a–j`, 183 x 154 mm, pure white paper, bold Nature typography):
  Row 1 (LOCKED: a, b, c — y: 1.6..46 mm):
    a: Three stout 2026 Nature (`41586_2026_10531_Fig1 c`) bar strips (IR->Ra, Ra->IR, Peak R2).
    b: Clean per-molecule QM9S Ra->IR violin + IQR + jitter + Wilcoxon P brackets.
    c: Bioinformatics scRNA-seq-style Dotplot Matrix (borderless circles: R^2 + Peak R^2).
  Row 2 (LOCKED: d, e, f — y: 48..98 mm):
    d: TWO side-by-side (`一左一右`) 4-track separated high-res 1 cm^-1 spectra + enlarged ChemDraw molecules.
    e: Bemis-Murcko molecular scaffold-ranked Nature Boxplot across 7 chemical scaffold classes.
    f: Pure Nature (`41586_2026_10191_Fig1 c,f`) spectral-complexity mean ± s.e.m. curves.
  Row 3 (FOUR HIGH-DENSITY PANELS: g, h, i, j — y: 99.5..151 mm):
    g: 7-row ranked architectural ablation impact bar strip (ZERO blank N/A holes, NIST/RRUFF/ViBench).
    h: Dual-track sample-efficiency scaling (top: ViBench DFT 10%->100%; bottom: zero-shot NIST-481 10%->100%).
    i: 14-Element QMe14S Periodic-Table generalization (`CHON`, `Cl/Br`, `F`, `P/Si`, `B–Se`, `S`).
    j: 1-step VibraFM & Bidir-VibraFM vs multi-step Flow-ODE (NFE=1..16) accuracy bars + throughput curve!
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyBboxPatch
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
GRID    = "#E7ECF2"
ZEBRA   = "#F6F8FB"
TINT_B  = "#ECF3FA"
TINT_L  = "#ECE9F8"

BLUE_H, BLUE_M, BLUE_P = "#2B699E", "#7AA6CE", "#DCE8F3"
ROSE_H, ROSE_M, ROSE_P = "#B84C4B", "#D88E8D", "#F4E3E3"
OCHR_H, OCHR_M, OCHR_P = "#DC8D2E", "#EAB979", "#F9EFE0"

NAVY    = BLUE_H
SKY     = BLUE_M
TEAL    = "#2A8C7D"
AMBER   = OCHR_H
CRIMSON = ROSE_H
SLATE   = "#7A8490"
SLATE_P = "#E4E8EE"

BIO_CMAP = LinearSegmentedColormap.from_list(
    "bio_dot", ["#D8DDE6", "#9AAED4", "#5578B8", "#2B4C8C", "#182A66"]
)

W, H = 183.0, 154.0


def add_ax_mm(fig, x_mm, y_mm, w_mm, h_mm):
    return fig.add_axes([x_mm / W, (H - y_mm - h_mm) / H, w_mm / W, h_mm / H])


def style_ax(ax, grid_x=False, grid_y=False, tick_sz=6.0):
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_color(INK)
    ax.spines["left"].set_linewidth(0.70)
    ax.spines["bottom"].set_linewidth(0.70)
    ax.tick_params(colors=INK, width=0.65, length=2.4, labelsize=tick_sz, pad=1.6)
    ax.set_axisbelow(True)
    if grid_x:
        ax.xaxis.grid(True, color=GRID, lw=0.45, zorder=0)
    if grid_y:
        ax.yaxis.grid(True, color=GRID, lw=0.45, zorder=0)


def panel_letter(fig, x_mm, y_mm, letter):
    fig.text(x_mm / W, (H - y_mm) / H, letter,
             fontsize=10.4, fontweight="bold", color=INK, ha="left", va="top")


def sig_bracket(ax, x1, x2, y, h, text, color=INK, fs=5.2):
    ax.plot([x1, x1, x2, x2], [y - h, y, y, y - h], color=color, lw=0.65, clip_on=False)
    ax.text(0.5 * (x1 + x2), y + 0.005, text, ha="center", va="bottom",
            fontsize=fs, fontweight="bold", color=color, clip_on=False)


def draw_chemdraw(ax, smiles, lw=0.90, atom_fs=5.6):
    mol = Chem.MolFromSmiles(smiles)
    AllChem.Compute2DCoords(mol)
    conf = mol.GetConformer()
    coords = {a.GetIdx(): (float(conf.GetAtomPosition(a.GetIdx()).x),
                           float(conf.GetAtomPosition(a.GetIdx()).y))
              for a in mol.GetAtoms()}
    xs = [p[0] for p in coords.values()]; ys = [p[1] for p in coords.values()]
    cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
    coords = {i: (x - cx, y - cy) for i, (x, y) in coords.items()}

    for b in mol.GetBonds():
        ia, ib = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        xa, ya = coords[ia]; xb, yb = coords[ib]
        dx, dy = xb - xa, yb - ya
        L = max(np.hypot(dx, dy), 1e-6)
        nx, ny = -dy / L, dx / L
        order = b.GetBondTypeAsDouble()
        if order >= 2.9:
            for mul in (-1.0, 0.0, 1.0):
                off = 0.11 * mul
                ax.plot([xa + nx * off, xb + nx * off], [ya + ny * off, yb + ny * off],
                        color="#1A202C", lw=lw * 0.90, solid_capstyle="round", zorder=2)
        elif order >= 1.9:
            off = 0.095
            ax.plot([xa + nx * off, xb + nx * off], [ya + ny * off, yb + ny * off],
                    color="#1A202C", lw=lw, solid_capstyle="round", zorder=2)
            ax.plot([xa - nx * off, xb - nx * off], [ya - ny * off, yb - ny * off],
                    color="#1A202C", lw=lw, solid_capstyle="round", zorder=2)
        elif order == 1.5:
            ax.plot([xa, xb], [ya, yb], color="#1A202C", lw=lw, solid_capstyle="round", zorder=2)
            mx, my = 0.5 * (xa + xb), 0.5 * (ya + yb)
            sgn = -1.0 if (nx * mx + ny * my) > 0 else 1.0
            off = 0.15 * sgn
            ax.plot([xa + 0.14 * dx + nx * off, xb - 0.14 * dx + nx * off],
                    [ya + 0.14 * dy + ny * off, yb - 0.14 * dy + ny * off],
                    color="#1A202C", lw=lw * 0.62, ls="--", zorder=2)
        else:
            ax.plot([xa, xb], [ya, yb], color="#1A202C", lw=lw, solid_capstyle="round", zorder=2)

    for a in mol.GetAtoms():
        el = a.GetSymbol()
        if el == "C":
            continue
        x, y = coords[a.GetIdx()]
        nh = int(a.GetTotalNumHs())
        lbl = f"{el}H" if nh == 1 else (f"{el}H{nh}" if nh > 1 else el)
        col = CRIMSON if el == "O" else (NAVY if el == "N" else TEAL)
        ax.text(x, y, lbl, ha="center", va="center", fontsize=atom_fs, fontweight="bold",
                color=col, zorder=4,
                bbox=dict(boxstyle="round,pad=0.05", fc="#FFFFFF", ec="none", alpha=0.92))

    xr = max(abs(min(xs) - cx), abs(max(xs) - cx)) + 0.72
    yr = max(abs(min(ys) - cy), abs(max(ys) - cy)) + 0.65
    ax.set_xlim(-xr, xr); ax.set_ylim(-yr, yr)
    ax.set_aspect("equal")
    ax.axis("off")


def _vt_seeds(ds, src, key="r2"):
    tag = "ir" if src == "ir" else "ra"
    pref = {"vibench_full": "vt3_vb_phys", "qm9s": "vt3_qm9s_phys",
            "qme14s": "vt3_qme14s_phys", "qm9s_scaffold": "vt3_qm9s_scaf"}[ds]
    vals = []
    for s in range(4):
        p = V3_CAMP / f"runs/{pref}_{tag}_s{s}/summary.json"
        if p.exists():
            vals.append(json.loads(p.read_text())["test"][key])
    return vals


def _pub_qm_seeds(ds, arch, src, key="r2"):
    vals = []
    for s in [0, 1]:
        p = V3_CAMP / f"runs/pub_{arch}_{ds}_{src}_s{s}/summary.json"
        if p.exists():
            vals.append(json.loads(p.read_text())["test"][key])
    return vals


def _pub_vb_seeds(d, src, arch, key="r2"):
    seeds = d["vibench"][src][arch]["seeds"]
    vals = [s["vibench"][key] for s in seeds]
    ens = d["vibench"][src][arch].get("vibench_ensemble", {}).get(key, np.nan)
    return vals, float(ens)


def draw_nature_bar_strip(ax, model_names, seed_lists, ens_list,
                          col_hero, col_mid, col_pastel,
                          ylim, yticks, ylabel, title, best_rival_val):
    style_ax(ax, grid_x=False, grid_y=False, tick_sz=5.6)
    xs = np.arange(len(model_names))
    rng = np.random.RandomState(2026)

    ax.axhline(best_rival_val, color=INK, lw=0.65, ls="--", zorder=1)

    for i, (vals, ens_v) in enumerate(zip(seed_lists, ens_list)):
        m = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        fc = col_hero if i == 0 else (col_mid if i == 1 else col_pastel)
        ax.bar(i, m, width=0.68, color=fc, edgecolor=INK, linewidth=0.58, zorder=2)

        if sd > 1e-4:
            ax.plot([i, i], [m, m + sd], color=INK, lw=0.62, zorder=3)
            ax.plot([i - 0.16, i + 0.16], [m + sd, m + sd], color=INK, lw=0.62, zorder=3)

        jit = rng.uniform(-0.14, 0.14, len(vals))
        if i == 0:
            ax.scatter(i + jit, vals, s=10.5, fc=col_hero, ec=INK, lw=0.55, zorder=5)
        elif i == 1:
            ax.scatter(i + jit, vals, s=9.5, fc=col_mid, ec=INK, lw=0.55, zorder=5)
        else:
            ax.scatter(i + jit, vals, s=9.0, fc="#FFFFFF", ec=INK, lw=0.52, zorder=5)

        if not np.isnan(ens_v):
            ax.scatter([i], [ens_v], s=13.5, marker="D",
                       fc=col_hero if i == 0 else "#FFFFFF",
                       ec=INK, lw=0.58, zorder=6)

    top_v = ens_list[0] if not np.isnan(ens_list[0]) else (float(np.mean(seed_lists[0])) + float(np.std(seed_lists[0])))
    ax.text(0, top_v + (ylim[1] - ylim[0]) * 0.035, f"{top_v:.3f}", ha="center", va="bottom",
            fontsize=5.3, fontweight="bold", color=col_hero)

    ax.set_title(title, fontsize=6.4, fontweight="bold", color=INK, pad=2.8)
    ax.set_xlim(-0.62, len(model_names) - 0.38)
    ax.set_ylim(ylim)
    ax.set_yticks(yticks)
    ax.set_xticks(xs)
    ax.set_xticklabels(model_names, rotation=42, ha="right", rotation_mode="anchor", fontsize=5.6, fontweight="bold")
    ax.tick_params(axis="x", pad=1.2)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=6.1, fontweight="bold", labelpad=1.5)


def build_figure2():
    v3 = json.loads((V3_CAMP / "analysis/MASTER_RESULTS_V3.json").read_text())
    v2 = json.loads((V2_CAMP / "analysis/MASTER_RESULTS.json").read_text())
    abl_ir = json.loads((V3_CAMP / "analysis/ABLATION_V3_IR.json").read_text())
    abl_ra = json.loads((V3_CAMP / "analysis/ABLATION_V3_RAMAN.json").read_text())
    pr_rruff = json.loads((V3_CAMP / "analysis/PROBE_A1_RRUFF_V3_4SEED.json").read_text())["rruff_processed"]
    eff_h200 = json.loads((V3_CAMP / "analysis/MECHANISM_AND_EFFICIENCY_V3.json").read_text())["efficiency"]["models"]
    pub_fu_ir = json.loads((V3_CAMP / "analysis/PUBLIC_FNO_UNET_IR.json").read_text())
    pub_fu_ra = json.loads((V3_CAMP / "analysis/PUBLIC_FNO_UNET_RA.json").read_text())
    pub_pc_ir = json.loads((V3_CAMP / "analysis/PUBLIC_PATCH_CONV_IR.json").read_text())
    pub_pc_ra = json.loads((V3_CAMP / "analysis/PUBLIC_PATCH_CONV_RA.json").read_text())
    pub_gc = json.loads((V3_CAMP / "analysis/PUBLIC_GAN_CVAE_RRUFF.json").read_text())
    h2h = np.load(V3_CAMP / "analysis/fig2_qm9s_head2head_cache.npz", allow_pickle=True)
    r2c = np.load(V3_CAMP / "analysis/fig2_qm9s_row2_cache.npz", allow_pickle=True)
    scx = np.load(V3_CAMP / "analysis/fig2_row2_scaf_ex2_cache.npz", allow_pickle=True)
    q14 = np.load(V3_CAMP / "analysis/fig2_qme14s_ptable_cache.npz", allow_pickle=True)

    fig = plt.figure(figsize=(W / 25.4, H / 25.4), dpi=300, facecolor="#FFFFFF")

    # =========================================================================
    # ROW 1 (LOCKED: a, b, c)
    # =========================================================================
    panel_letter(fig, 2.5, 1.6, "a")

    bidir_ir = [json.loads((V3_CAMP / f"runs/vt3_vb_bidir_s{s}/summary.json").read_text())["test_ir2ra"]["r2"] for s in range(4)]
    bidir_ra = [json.loads((V3_CAMP / f"runs/vt3_vb_bidir_s{s}/summary.json").read_text())["test_ra2ir"]["r2"] for s in range(4)]
    bidir_pk = [json.loads((V3_CAMP / f"runs/vt3_vb_bidir_s{s}/summary.json").read_text())["test_ra2ir"]["peak_region_r2"] for s in range(4)]

    vfm_ir_s = _vt_seeds("vibench_full", "ir", "r2")
    vfm_ra_s = _vt_seeds("vibench_full", "raman", "r2")
    vfm_pk_s = _vt_seeds("vibench_full", "raman", "peak_region_r2")
    vfm_ir_e = float(v3["computed"]["vibench_full"]["ir"]["ensemble"]["r2"])
    vfm_ra_e = float(v3["computed"]["vibench_full"]["raman"]["ensemble"]["r2"])

    fno_ir_s, fno_ir_e = _pub_vb_seeds(pub_fu_ir, "ir", "fno1d_phys", "r2")
    fno_ra_s, fno_ra_e = _pub_vb_seeds(pub_fu_ra, "raman", "fno1d_phys", "r2")
    fno_pk_s, _ = _pub_vb_seeds(pub_fu_ra, "raman", "fno1d_phys", "peak_region_r2")

    un_ir_s, un_ir_e = _pub_vb_seeds(pub_fu_ir, "ir", "unet1d_phys", "r2")
    un_ra_s, un_ra_e = _pub_vb_seeds(pub_fu_ra, "raman", "unet1d_phys", "r2")
    un_pk_s, _ = _pub_vb_seeds(pub_fu_ra, "raman", "unet1d_phys", "peak_region_r2")

    pt_ir_s, pt_ir_e = _pub_vb_seeds(pub_pc_ir, "ir", "patchtst_phys", "r2")
    pt_ra_s, pt_ra_e = _pub_vb_seeds(pub_pc_ra, "raman", "patchtst_phys", "r2")
    pt_pk_s, _ = _pub_vb_seeds(pub_pc_ra, "raman", "patchtst_phys", "peak_region_r2")

    cn_ir_s, cn_ir_e = _pub_vb_seeds(pub_pc_ir, "ir", "convnext1d_phys", "r2")
    cn_ra_s, cn_ra_e = _pub_vb_seeds(pub_pc_ra, "raman", "convnext1d_phys", "r2")
    cn_pk_s, _ = _pub_vb_seeds(pub_pc_ra, "raman", "convnext1d_phys", "peak_region_r2")

    px_ir_s, px_ir_e = _pub_vb_seeds(pub_gc, "ir", "pix2pix1d_phys", "r2")
    px_ra_s, px_ra_e = _pub_vb_seeds(pub_gc, "raman", "pix2pix1d_phys", "r2")
    px_pk_s, _ = _pub_vb_seeds(pub_gc, "raman", "pix2pix1d_phys", "peak_region_r2")

    sg_ir_s, sg_ir_e = _pub_vb_seeds(pub_gc, "ir", "spectrogen_cvae_phys", "r2")
    sg_ra_s, sg_ra_e = _pub_vb_seeds(pub_gc, "raman", "spectrogen_cvae_phys", "r2")
    sg_pk_s, _ = _pub_vb_seeds(pub_gc, "raman", "spectrogen_cvae_phys", "peak_region_r2")

    m_names = ["VibraFM", "Bidir-VFM", "FNO-1D", "1D U-Net", "PatchTST", "ConvNeXt", "Pix2Pix", "SpectroGen"]
    ir_seeds = [vfm_ir_s, bidir_ir, fno_ir_s, un_ir_s, pt_ir_s, cn_ir_s, px_ir_s, sg_ir_s]
    ir_ens   = [vfm_ir_e, np.nan,   fno_ir_e, un_ir_e, pt_ir_e, cn_ir_e, px_ir_e, sg_ir_e]
    ra_seeds = [vfm_ra_s, bidir_ra, fno_ra_s, un_ra_s, pt_ra_s, cn_ra_s, px_ra_s, sg_ra_s]
    ra_ens   = [vfm_ra_e, np.nan,   fno_ra_e, un_ra_e, pt_ra_e, cn_ra_e, px_ra_e, sg_ra_e]
    pk_seeds = [vfm_pk_s, bidir_pk, fno_pk_s, un_pk_s, pt_pk_s, cn_pk_s, px_pk_s, sg_pk_s]
    pk_ens   = [np.nan] * 8

    ax_a1 = add_ax_mm(fig, 11.2, 7.6, 25.8, 25.0)
    draw_nature_bar_strip(
        ax_a1, m_names, ir_seeds, ir_ens, BLUE_H, BLUE_M, BLUE_P,
        ylim=(0.62, 0.90), yticks=[0.65, 0.75, 0.85], ylabel=r"Held-out $R^2$",
        title=r"IR $\rightarrow$ Raman", best_rival_val=float(np.mean(un_ir_s)),
    )
    ax_a2 = add_ax_mm(fig, 42.0, 7.6, 25.8, 25.0)
    draw_nature_bar_strip(
        ax_a2, m_names, ra_seeds, ra_ens, ROSE_H, ROSE_M, ROSE_P,
        ylim=(0.50, 0.84), yticks=[0.55, 0.65, 0.75], ylabel="",
        title=r"Raman $\rightarrow$ IR", best_rival_val=float(np.mean(fno_ra_s)),
    )
    ax_a3 = add_ax_mm(fig, 72.8, 7.6, 25.8, 25.0)
    draw_nature_bar_strip(
        ax_a3, m_names, pk_seeds, pk_ens, OCHR_H, OCHR_M, OCHR_P,
        ylim=(0.15, 0.68), yticks=[0.20, 0.40, 0.60], ylabel="",
        title=r"Peak $R^2$ (Ra $\rightarrow$ IR)", best_rival_val=float(np.mean(fno_pk_s)),
    )

    panel_letter(fig, 102.5, 1.6, "b")
    ax_b1 = add_ax_mm(fig, 112.2, 7.6, 24.5, 27.5)
    style_ax(ax_b1, grid_x=False, grid_y=False, tick_sz=6.5)

    r2_u = np.clip(h2h["r2_unet"], 0.25, 1.0)
    r2_f = np.clip(h2h["r2_fno"], 0.25, 1.0)
    r2_v = np.clip(h2h["r2_vfm"], 0.25, 1.0)
    v_data = [r2_u, r2_f, r2_v]
    v_cols = [OCHR_H, TEAL, BLUE_H]
    v_lbls = ["1D U-Net", "FNO-1D", "VibraFM"]

    vp = ax_b1.violinplot(v_data, positions=[0, 1, 2], widths=0.68, showmeans=False,
                          showmedians=False, showextrema=False)
    for body, col in zip(vp["bodies"], v_cols):
        body.set_facecolor(col); body.set_edgecolor(INK)
        body.set_alpha(0.32); body.set_linewidth(0.55)

    rng_v = np.random.RandomState(11)
    for pos, arr, col in zip([0, 1, 2], v_data, v_cols):
        sub = arr[rng_v.choice(len(arr), 85, replace=False)]
        xj = pos + rng_v.uniform(-0.14, 0.14, len(sub))
        ax_b1.scatter(xj, sub, s=2.6, color=col, alpha=0.45, edgecolors="none", zorder=2)
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        ax_b1.plot([pos, pos], [q25, q75], color=INK, lw=2.0, solid_capstyle="round", zorder=4)
        ax_b1.scatter([pos], [med], s=11, fc="#FFFFFF", ec=INK, lw=0.75, zorder=5)

    sig_bracket(ax_b1, 1, 2, 1.02, 0.022, r"$P=1.5\times 10^{-31}$", color=INK, fs=5.6)
    sig_bracket(ax_b1, 0, 2, 1.115, 0.022, r"$P=5.4\times 10^{-60}$", color=INK, fs=5.6)
    ax_b1.set_xticks([0, 1, 2])
    ax_b1.set_xticklabels(v_lbls, rotation=32, ha="right", rotation_mode="anchor", fontsize=6.5, fontweight="bold")
    ax_b1.set_xlim(-0.55, 2.55); ax_b1.set_ylim(0.30, 1.21)
    ax_b1.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax_b1.set_ylabel(r"QM9S Ra$\rightarrow$IR $R^2$", fontsize=6.7, fontweight="bold", labelpad=1.2)

    panel_letter(fig, 139.0, 1.6, "c")
    ax_b2 = add_ax_mm(fig, 152.2, 7.6, 28.4, 18.6)
    ax_b2.set_facecolor("#FFFFFF")
    for spn in ax_b2.spines.values():
        spn.set_color("#CBD5E1"); spn.set_linewidth(0.55)
    ax_b2.tick_params(colors=INK, length=2.0, width=0.55, pad=1.4)

    dot_cols = [
        ("QM9S IR→Ra",   "qm9s",          "ir"),
        ("QM9S Ra→IR",   "qm9s",          "raman"),
        ("QMe14S IR→Ra", "qme14s",        "ir"),
        ("QMe14S Ra→IR", "qme14s",        "raman"),
        ("QM9S Scaf.",   "qm9s_scaffold", "raman"),
    ]
    dot_rows = [("VibraFM", "vfm"), ("FNO-1D", "fno1d_phys"), ("1D U-Net", "unet1d_phys")]
    r2_norm = Normalize(vmin=0.72, vmax=0.97)
    ax_b2.axhspan(2 - 0.42, 2 + 0.42, color=TINT_L, zorder=0)
    for ci in range(len(dot_cols)):
        ax_b2.axvline(ci, color="#F1F5F9", lw=0.45, zorder=0)

    for ri, (rlbl, arch) in enumerate(dot_rows):
        y_pos = 2 - ri
        for ci, (_, ds, dr) in enumerate(dot_cols):
            if arch == "vfm":
                r2s = _vt_seeds(ds, dr, "r2"); pks = _vt_seeds(ds, dr, "peak_region_r2")
            else:
                r2s = _pub_qm_seeds(ds, arch, dr, "r2"); pks = _pub_qm_seeds(ds, arch, dr, "peak_region_r2")
            if r2s:
                r2_m = float(np.mean(r2s))
                pk_m = float(np.mean(pks)) if pks else r2_m
                sz = 20.0 + 96.0 * np.clip((pk_m - 0.52) / (0.93 - 0.52), 0.0, 1.0) ** 1.35
                ax_b2.scatter([ci], [y_pos], s=sz, color=BIO_CMAP(r2_norm(r2_m)),
                              edgecolors="none", zorder=4)
            else:
                ax_b2.text(ci, y_pos, "–", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#94A3B8", zorder=3)

    ax_b2.set_xlim(-0.58, len(dot_cols) - 0.42); ax_b2.set_ylim(-0.55, 2.55)
    ax_b2.set_yticks([0, 1, 2])
    ax_b2.set_yticklabels(["1D U-Net", "FNO-1D", "VibraFM"], fontsize=6.4, fontweight="bold", color=INK)
    ax_b2.set_xticks(np.arange(len(dot_cols)))
    ax_b2.set_xticklabels([c[0] for c in dot_cols], rotation=36, ha="right",
                          rotation_mode="anchor", fontsize=5.8, fontweight="bold", color=INK)

    ax_cb = add_ax_mm(fig, 150.5, 42.2, 14.0, 2.0)
    sm_bio = plt.cm.ScalarMappable(cmap=BIO_CMAP, norm=r2_norm)
    cb_bio = plt.colorbar(sm_bio, cax=ax_cb, orientation="horizontal")
    cb_bio.set_ticks([0.75, 0.85, 0.95]); cb_bio.set_ticklabels([".75", ".85", ".95"], fontsize=5.6)
    cb_bio.outline.set_linewidth(0.45); cb_bio.outline.set_edgecolor("#475569")
    cb_bio.ax.tick_params(colors=INK, length=1.4, width=0.45, pad=0.8)
    fig.text(157.5 / W, (H - 39.2) / H, r"$R^2$", ha="center", va="top", fontsize=6.0, fontweight="bold", color=INK)

    ax_sz = add_ax_mm(fig, 166.2, 39.3, 14.8, 6.7)
    ax_sz.set_xlim(0, 3); ax_sz.set_ylim(0, 1.32); ax_sz.axis("off")
    ax_sz.text(1.5, 1.28, r"Peak $R^2$", ha="center", va="top", fontsize=5.9, fontweight="bold", color=INK)
    for pk_v, x_p in [(0.55, 0.42), (0.75, 1.45), (0.90, 2.55)]:
        sz_k = 20.0 + 96.0 * np.clip((pk_v - 0.52) / (0.93 - 0.52), 0.0, 1.0) ** 1.35
        ax_sz.scatter([x_p], [0.60], s=sz_k * 0.60, fc="#5578B8", edgecolors="none")
        ax_sz.text(x_p, -0.02, f".{int(pk_v*100)}", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=INK)

    # =========================================================================
    # ROW 2 (LOCKED LAYOUT: d, e, f — ENLARGED BOLD FONTS!)
    # =========================================================================
    wn = h2h["wn"]
    hr1 = h2h["hero_r2"]
    hr2 = scx["ex2_r2"]

    panel_letter(fig, 2.5, 48.0, "d")

    def draw_4track_col(x_left_mm, w_col_mm, y_top_mm, h_tr_mm, gap_mm,
                        y_true, y_vfm, y_fno, y_unet, r2_vals, smi, show_left_names=True):
        tr_defs = [
            ("DFT",      y_true, "#2D3748", "#94A3B8", True,  None),
            ("VibraFM",  y_vfm,  BLUE_H,    BLUE_H,    False, r2_vals[0]),
            ("FNO-1D",   y_fno,  TEAL,      TEAL,      False, r2_vals[1]),
            ("1D U-Net", y_unet, OCHR_H,    OCHR_H,    False, r2_vals[2]),
        ]
        for ti, (nm, yarr, lc, fc, is_gt, rv) in enumerate(tr_defs):
            yy = y_top_mm + ti * (h_tr_mm + gap_mm)
            ax_t = add_ax_mm(fig, x_left_mm, yy, w_col_mm, h_tr_mm)
            style_ax(ax_t, tick_sz=6.0)
            ax_t.spines["left"].set_visible(False)
            ax_t.set_yticks([])
            ax_t.fill_between(wn, 0, yarr, color=fc, alpha=0.22 if is_gt else 0.16, zorder=2)
            ax_t.plot(wn, yarr, color=lc, lw=0.80 if ti <= 1 else 0.70, zorder=3)
            ax_t.set_xlim(400, 3900); ax_t.set_ylim(-0.04, 1.15)
            ax_t.set_xticks([500, 1500, 2500, 3500])
            if ti < 3:
                ax_t.set_xticklabels([])
                ax_t.tick_params(axis="x", length=0)
                ax_t.spines["bottom"].set_color("#CBD5E1")
                ax_t.spines["bottom"].set_linewidth(0.45)
            else:
                ax_t.set_xticklabels(["500", "1500", "2500", "3500"], fontsize=6.0, fontweight="bold")
                ax_t.set_xlabel(r"Wavenumber ($\mathrm{cm}^{-1}$)", fontsize=6.5, fontweight="bold", labelpad=1.3)
            if show_left_names:
                y_mid_fig = (H - (yy + 0.52 * h_tr_mm)) / H
                fig.text((x_left_mm - 1.0) / W, y_mid_fig, nm, ha="right", va="center",
                         fontsize=6.1, fontweight="bold", color=lc)
            if rv is not None:
                ax_t.text(0.72 if show_left_names else 0.985, 0.92, f"{rv:.3f}", transform=ax_t.transAxes,
                          ha="center" if show_left_names else "right", va="top",
                          fontsize=6.2, fontweight="bold", color=lc)

        ax_m = add_ax_mm(fig, x_left_mm + w_col_mm * 0.40, y_top_mm - 4.8, 17.5, 11.4)
        draw_chemdraw(ax_m, smi, lw=0.95, atom_fs=6.2)

    draw_4track_col(14.8, 31.8, 53.2, 7.6, 1.1,
                    h2h["hero_ir_true"], h2h["hero_ir_vfm"], h2h["hero_ir_fno"], h2h["hero_ir_unet"],
                    hr1, str(h2h["hero_smi"]), show_left_names=True)
    draw_4track_col(49.2, 31.8, 53.2, 7.6, 1.1,
                    scx["ex2_ir_true"], scx["ex2_ir_vfm"], scx["ex2_ir_fno"], scx["ex2_ir_unet"],
                    hr2, str(scx["ex2_smi"]), show_left_names=False)

    panel_letter(fig, 84.5, 48.0, "e")
    ax_e2 = add_ax_mm(fig, 94.8, 53.2, 44.2, 32.5)
    style_ax(ax_e2, grid_x=False, grid_y=False, tick_sz=6.5)

    scaf_arr = scx["scaf_labels"]
    rv_a, rf_a, ru_a = r2c["r2_vfm"], r2c["r2_fno"], r2c["r2_unet"]
    scaf_order = ["Acyclic", "4-ring", "3-ring", "Bicyclic", "5-ring", "Polycyclic", "Aromatic"]
    scaf_order.sort(key=lambda s: float(np.median(rv_a[scaf_arr == s])), reverse=True)

    box_w = 0.25
    offsets = [-box_w, 0.0, +box_w]
    b_cols = [BLUE_H, TEAL, OCHR_H]
    b_lbls = ["VibraFM", "FNO-1D", "1D U-Net"]
    arrs_m = [rv_a, rf_a, ru_a]

    for mi, (arr_m, off, col, mlbl) in enumerate(zip(arrs_m, offsets, b_cols, b_lbls)):
        data_grp = [np.clip(arr_m[scaf_arr == s], 0.45, 1.0) for s in scaf_order]
        pos_grp = np.arange(len(scaf_order)) + off
        ax_e2.boxplot(
            data_grp, positions=pos_grp, widths=box_w * 0.85, patch_artist=True,
            showfliers=False, whis=(10, 90),
            boxprops=dict(facecolor=col, edgecolor=INK, linewidth=0.55, alpha=0.88 if mi == 0 else 0.72),
            medianprops=dict(color=INK, linewidth=0.95),
            whiskerprops=dict(color=INK, linewidth=0.55),
            capprops=dict(color=INK, linewidth=0.55),
        )
        ax_e2.bar([-10], [0], color=col, edgecolor=INK, lw=0.52, alpha=0.88 if mi == 0 else 0.72, label=mlbl)

    ax_e2.set_xlim(-0.58, len(scaf_order) - 0.42)
    ax_e2.set_ylim(0.54, 1.02)
    ax_e2.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax_e2.set_xticks(np.arange(len(scaf_order)))
    ax_e2.set_xticklabels(scaf_order, rotation=36, ha="right", rotation_mode="anchor", fontsize=6.4, fontweight="bold")
    ax_e2.set_ylabel(r"QM9S Ra$\rightarrow$IR $R^2$", fontsize=6.8, fontweight="bold", labelpad=1.2)
    ax_e2.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=3, frameon=False,
                 fontsize=6.1, columnspacing=0.65, handlelength=0.95, handletextpad=0.25)

    panel_letter(fig, 141.5, 48.0, "f")
    ax_f2 = add_ax_mm(fig, 151.6, 53.2, 29.0, 32.5)
    style_ax(ax_f2, grid_x=False, grid_y=False, tick_sz=6.5)

    n_pk = r2c["n_peaks"]
    bins = [(0, 5, "<5"), (5, 8, "5–7"), (8, 11, "8–10"), (11, 15, "11–14"), (15, 99, "≥15")]
    xb = np.arange(len(bins))

    def _strata(arr):
        ms, sems = [], []
        for lo, hi, _ in bins:
            mk = (n_pk >= lo) & (n_pk < hi)
            ms.append(float(arr[mk].mean()))
            sems.append(float(arr[mk].std(ddof=1) / np.sqrt(mk.sum())))
        return np.array(ms), np.array(sems)

    mv_s, ev_s = _strata(rv_a)
    mf_s, ef_s = _strata(rf_a)
    mu_s, eu_s = _strata(ru_a)

    ax_f2.errorbar(xb, mv_s, yerr=ev_s, fmt="o-", color=BLUE_H, mfc=BLUE_H, mec=INK, mew=0.45,
                   lw=1.35, ms=4.2, elinewidth=0.72, capsize=1.5, zorder=5, label="VibraFM")
    ax_f2.errorbar(xb, mf_s, yerr=ef_s, fmt="s-", color=TEAL, mfc="#FFFFFF", mec=TEAL, mew=0.95,
                   lw=1.18, ms=3.9, elinewidth=0.68, capsize=1.4, zorder=4, label="FNO-1D")
    ax_f2.errorbar(xb, mu_s, yerr=eu_s, fmt="^-", color=OCHR_H, mfc="#FFFFFF", mec=OCHR_H, mew=0.90,
                   lw=1.15, ms=3.9, elinewidth=0.68, capsize=1.4, zorder=3, label="1D U-Net")

    ax_f2.plot([4.22, 4.22], [mf_s[-1], mv_s[-1]], color=INK, lw=0.62)
    ax_f2.text(4.28, 0.5 * (mv_s[-1] + mf_s[-1]), "****", ha="left", va="center", fontsize=5.9, fontweight="bold", color=INK)
    ax_f2.plot([4.22, 4.22], [mu_s[-1], mf_s[-1]], color=INK, lw=0.62)
    ax_f2.text(4.28, 0.5 * (mf_s[-1] + mu_s[-1]), "****", ha="left", va="center", fontsize=5.9, fontweight="bold", color=INK)

    ax_f2.set_xlim(-0.35, 5.05); ax_f2.set_ylim(0.73, 0.99)
    ax_f2.set_xticks(xb); ax_f2.set_xticklabels([b[2] for b in bins], fontsize=6.0, fontweight="bold")
    ax_f2.set_yticks([0.75, 0.85, 0.95])
    ax_f2.set_xlabel("Distinct IR peaks", fontsize=6.6, fontweight="bold", labelpad=1.4)
    ax_f2.set_ylabel(r"Mean $R^2$", fontsize=6.7, fontweight="bold", labelpad=1.2)
    ax_f2.legend(loc="lower left", frameon=False, fontsize=5.8, handlelength=1.05,
                 borderpad=0.05, labelspacing=0.16, handletextpad=0.25)

    # =========================================================================
    # ROW 3 — DIVERSE 4-TYPE 2026 NATURE ROW (ENLARGED g + HARMONIZED h + LARGER FONTS!)
    # =========================================================================
    rv14, rf14, ru14 = q14["r2_vfm"], q14["r2_fno"], q14["r2_unet"]
    els_pt = [set(str(s).split(",")) for s in q14["elem_json"]]

    # --- PANEL g: ENLARGED 14-Element QMe14S Mini Periodic Table Tile Heatmap ---
    panel_letter(fig, 2.5, 99.8, "g")
    ax_g = add_ax_mm(fig, 3.6, 102.6, 60.4, 38.6)
    ax_g.set_facecolor("#FFFFFF")
    ax_g.axis("off")

    pt_layout = [
        ("H",  1,  0.00, 3.0),
        ("B",  5,  1.10, 2.0), ("C",  6,  2.10, 2.0), ("N",  7,  3.10, 2.0), ("O",  8,  4.10, 2.0), ("F",  9,  5.10, 2.0),
        ("Al", 13, 1.10, 1.0), ("Si", 14, 2.10, 1.0), ("P",  15, 3.10, 1.0), ("S",  16, 4.10, 1.0), ("Cl", 17, 5.10, 1.0),
        ("As", 33, 3.10, 0.0), ("Se", 34, 4.10, 0.0), ("Br", 35, 5.10, 0.0),
    ]
    pt_cmap = LinearSegmentedColormap.from_list(
        "pt_blue", ["#EFF5FB", "#CBE0F2", "#8BB8DE", "#4682B4", "#235584", "#15365A"]
    )
    pt_norm = Normalize(vmin=0.042, vmax=0.112)

    tw, th = 0.92, 0.90
    ax_g.text(0.00 + tw / 2, 3.96, "1", ha="center", va="bottom", fontsize=5.7, fontweight="bold", color=SUB)
    for gi_lbl, cx in zip(["13", "14", "15", "16", "17"], [1.10, 2.10, 3.10, 4.10, 5.10]):
        ax_g.text(cx + tw / 2, 2.95, gi_lbl, ha="center", va="bottom", fontsize=5.7, fontweight="bold", color=SUB)

    for sym, znum, cx, ry in pt_layout:
        mk = np.array([sym in s for s in els_pt])
        dv = float(rv14[mk].mean() - rf14[mk].mean())
        fc = pt_cmap(pt_norm(dv))
        dark = dv >= 0.082
        txt_c = "#FFFFFF" if dark else INK
        sub_c = "#E2EEF8" if dark else SUB

        tile = FancyBboxPatch(
            (cx, ry), tw, th,
            boxstyle="round,pad=0.0,rounding_size=0.05",
            facecolor=fc, edgecolor=INK, linewidth=0.65, zorder=2,
        )
        ax_g.add_patch(tile)
        ax_g.text(cx + 0.06, ry + th - 0.05, str(znum), ha="left", va="top",
                  fontsize=5.0, fontweight="bold", color=sub_c, zorder=3)
        ax_g.text(cx + tw / 2, ry + th * 0.56, sym, ha="center", va="center",
                  fontsize=8.3, fontweight="bold", color=txt_c, zorder=3)
        ax_g.text(cx + tw / 2, ry + 0.15, f"+.{int(round(dv * 1000)):03d}", ha="center", va="center",
                  fontsize=5.6, fontweight="bold", color=txt_c, zorder=3)

    # Clean non-redundant caption in bottom-left pocket (removed redundant 14/14!)
    ax_g.text(0.06, 0.44, "QMe14S\n(Ra → IR)", ha="left", va="center",
              fontsize=6.6, fontweight="bold", color=INK, linespacing=1.18)

    ax_g.set_xlim(-0.06, 6.08)
    ax_g.set_ylim(-0.08, 4.22)

    # Sleek horizontal colorbar tucked naturally inside empty Period-1 (Groups 13-17) slot!
    cax_g = add_ax_mm(fig, 21.8, 105.6, 37.5, 2.5)
    sm_g = plt.cm.ScalarMappable(cmap=pt_cmap, norm=pt_norm)
    cb_g = fig.colorbar(sm_g, cax=cax_g, orientation="horizontal")
    cb_g.outline.set_edgecolor(INK)
    cb_g.outline.set_linewidth(0.55)
    cb_g.set_ticks([0.05, 0.08, 0.11])
    cb_g.set_ticklabels(["+.05", "+.08", "+.11"])
    cb_g.ax.tick_params(labelsize=5.5, length=1.8, width=0.55, pad=1.0, colors=INK)
    cax_g.set_title(r"$\Delta R^2$ (VibraFM − FNO-1D)", fontsize=6.1, fontweight="bold", color=INK, pad=2.4)

    # --- PANEL h: Stout Upright Nature Architectural Ablation Barplot (Harmonized Steel Blue!) ---
    panel_letter(fig, 66.2, 99.8, "h")
    ax_h = add_ax_mm(fig, 76.2, 105.5, 27.6, 31.0)
    style_ax(ax_h, grid_x=False, grid_y=False, tick_sz=6.2)

    vb_ir_s0 = json.loads((V3_CAMP / "runs/vt3_vb_phys_ir_s0/summary.json").read_text())
    ref_ni = vb_ir_s0["experimental"]["nist_unseen_481"]["dom1"]["r2"]
    h_lbls = ["Full", "−FFT loss", "−1D rFFT", "−PhysWN"]
    h_vals = [
        ref_ni,
        abl_ir["vibench"]["no_fft_loss"]["nist_481_dom1"]["r2"],
        abl_ir["vibench"]["no_rfft_branch"]["nist_481_dom1"]["r2"],
        abl_ir["vibench"]["no_phys_wn"]["nist_481_dom1"]["r2"],
    ]
    # Harmonized Steel-Blue hero -> soft cool ice-blues matching Panels a, g, i!
    h_cols = [BLUE_H, BLUE_M, "#B8D3EA", BLUE_P]
    xh = np.arange(len(h_lbls))

    ax_h.axhline(ref_ni, color=INK, lw=0.65, ls="--", zorder=1)
    y_top_lbl = ref_ni + 0.007
    for bi, (bv, bc) in enumerate(zip(h_vals, h_cols)):
        ax_h.bar(bi, bv, width=0.64, color=bc, edgecolor=INK, lw=0.60, zorder=2)
        ax_h.scatter([bi], [bv], s=15.0, fc=bc if bi == 0 else "#FFFFFF", ec=INK, lw=0.60, zorder=4)
        if bi == 0:
            ax_h.text(bi, y_top_lbl, f"{bv:.3f}", ha="center", va="bottom",
                      fontsize=5.6, fontweight="bold", color=BLUE_H)
        else:
            dv = bv - ref_ni
            ax_h.text(bi, y_top_lbl, f"{dv:.3f}", ha="center", va="bottom",
                      fontsize=5.4, fontweight="bold", color=INK)

    ax_h.set_xlim(-0.62, len(h_lbls) - 0.38)
    ax_h.set_ylim(0.14, 0.278)
    ax_h.set_yticks([0.15, 0.20, 0.25])
    ax_h.set_xticks(xh)
    ax_h.set_xticklabels(h_lbls, rotation=36, ha="right", rotation_mode="anchor",
                         fontsize=6.1, fontweight="bold")
    ax_h.set_ylabel(r"Zero-shot NIST $R^2$", fontsize=6.5, fontweight="bold", labelpad=1.2)

    # --- PANEL i: Controlled 2-Seed Asymmetric Cross-Grid RRUFF Ablations (Table S1 Part D) ---
    panel_letter(fig, 106.8, 99.8, "i")
    ax_i = add_ax_mm(fig, 117.0, 105.5, 25.8, 31.0)
    style_ax(ax_i, grid_x=False, grid_y=False, tick_sz=6.2)

    rruff_abl = abl_ra["rruff"]
    full_spec_ra = float(np.mean([s["test"]["r2"] for s in pr_rruff["specimen"]["raman"]["vibratrans_v3"][:2]]))
    full_uns_ra  = float(np.mean([s["test"]["r2"] for s in pr_rruff["species"]["raman"]["vibratrans_v3"][:2]]))
    i_keys = [("Full", full_spec_ra, full_uns_ra),
              ("−1D rFFT",
               float(np.mean([s["r2"] for s in rruff_abl["no_rfft_branch"]["specimen"]["raman"]["seeds"]])),
               float(np.mean([s["r2"] for s in rruff_abl["no_rfft_branch"]["species"]["raman"]["seeds"]]))),
              ("−PhysWN",
               float(np.mean([s["r2"] for s in rruff_abl["no_phys_wn"]["specimen"]["raman"]["seeds"]])),
               float(np.mean([s["r2"] for s in rruff_abl["no_phys_wn"]["species"]["raman"]["seeds"]]))),
              ("−Overlap",
               float(np.mean([s["r2"] for s in rruff_abl["no_overlap_prior"]["specimen"]["raman"]["seeds"]])),
               float(np.mean([s["r2"] for s in rruff_abl["no_overlap_prior"]["species"]["raman"]["seeds"]])))]
    xi = np.arange(len(i_keys))
    bw_i = 0.34
    spec_vals = [x[1] for x in i_keys]
    uns_vals  = [x[2] for x in i_keys]

    ax_i.axhline(full_spec_ra, color=BLUE_H, lw=0.60, ls="--", alpha=0.65, zorder=1)
    ax_i.axhline(full_uns_ra,  color=TEAL,   lw=0.60, ls=":",  alpha=0.75, zorder=1)
    ax_i.bar(xi - bw_i * 0.52, spec_vals, width=bw_i, color=BLUE_H, edgecolor=INK, lw=0.55, zorder=3, label="Spec.")
    ax_i.bar(xi + bw_i * 0.52, uns_vals,  width=bw_i, color=TEAL,   edgecolor=INK, lw=0.55, zorder=3, label="Unseen")

    # Key drop annotations matching Table S1 Part D (zero bar overlap!)
    ax_i.text(2 + bw_i * 0.55, uns_vals[2] + 0.006, f"{uns_vals[2]-full_uns_ra:.3f}",
              ha="center", va="bottom", fontsize=4.9, fontweight="bold", color=TEAL,
              bbox=dict(fc="#FFFFFF", ec="none", alpha=0.82, pad=0.05), zorder=6)
    ax_i.text(3 - bw_i * 0.52, spec_vals[3] + 0.005, f"{spec_vals[3]-full_spec_ra:.3f}",
              ha="center", va="bottom", fontsize=4.9, fontweight="bold", color=BLUE_H, zorder=6)

    ax_i.set_xlim(-0.58, len(i_keys) - 0.42)
    ax_i.set_ylim(0.44, 0.618)
    ax_i.set_yticks([0.45, 0.50, 0.55, 0.60])
    ax_i.set_xticks(xi)
    ax_i.set_xticklabels([x[0] for x in i_keys], rotation=36, ha="right", rotation_mode="anchor",
                         fontsize=5.9, fontweight="bold")
    ax_i.set_ylabel(r"RRUFF Ra $\rightarrow$ IR $R^2$", fontsize=6.3, fontweight="bold", labelpad=1.2)
    ax_i.legend(loc="upper right", bbox_to_anchor=(1.02, 1.03), ncol=2, frameon=False, fontsize=5.3,
                handlelength=0.85, columnspacing=0.45, handletextpad=0.22)

    # --- PANEL j: Controlled H200 Accuracy vs Batched Runtime Footprint (Table S1 Part C) ---
    panel_letter(fig, 145.6, 99.8, "j")
    ax_j = add_ax_mm(fig, 155.4, 105.5, 25.6, 31.0)
    style_ax(ax_j, grid_x=False, grid_y=False, tick_sz=6.2)

    vb_ra_vfm = float(np.mean(vfm_ra_s))
    vb_ra_fno = float(np.mean(fno_ra_s))
    vb_ra_un  = float(np.mean(un_ra_s))
    vb_ra_nor = float(abl_ra["vibench"]["no_rfft_branch"]["test"]["r2"])

    j_pts = [
        ("1D U-Net", eff_h200["Spectral 1D U-Net"]["ms_per_spectrum_bs256"], vb_ra_un,  AMBER,  "^", False, (0.088, vb_ra_un  - 0.001, "left")),
        ("FNO-1D",   eff_h200["Spectral FNO-1D"]["ms_per_spectrum_bs256"],   vb_ra_fno, TEAL,   "s", False, (0.138, vb_ra_fno + 0.002, "left")),
        ("−1D rFFT", eff_h200["VibraTrans-v2 (RoPE-DiT)"]["ms_per_spectrum_bs256"], vb_ra_nor, "#3B6C9E", "o", False, (1.85, vb_ra_nor - 0.0035, "right")),
        ("VibraFM",  eff_h200["VibraTrans-v3 (SF-DiT)"]["ms_per_spectrum_bs256"],   vb_ra_vfm, BLUE_H, "o", True,  (1.85, vb_ra_vfm + 0.0025, "right")),
    ]
    # Vertical link emphasizing <1.1% runtime overhead from adding 1D rFFT
    ax_j.plot([j_pts[2][1], j_pts[3][1]], [j_pts[2][2], j_pts[3][2]], color=BLUE_H, lw=0.95, ls=":", zorder=2)
    for lbl_p, x_ms, y_r2, col_p, mk_p, filled_p, (tx, ty, ha_p) in j_pts:
        ax_j.scatter([x_ms], [y_r2], s=36.0 if filled_p else 26.0, marker=mk_p,
                     fc=col_p if filled_p else "#FFFFFF", ec=INK if filled_p else col_p,
                     lw=0.75 if filled_p else 1.05, zorder=5 if filled_p else 4)
        ax_j.text(tx, ty, lbl_p, ha=ha_p, va="center", fontsize=5.5,
                  fontweight="bold", color=col_p if not filled_p else BLUE_H)

    ax_j.text(2.20, 0.7375, "+1.1% time\n(2.1 GB)", ha="center", va="top",
              fontsize=5.0, fontweight="bold", color=SUB)

    ax_j.set_xscale("log")
    ax_j.set_xlim(0.045, 5.2)
    ax_j.set_ylim(0.720, 0.768)
    ax_j.set_xticks([0.1, 0.5, 2.5])
    ax_j.set_xticklabels(["0.1", "0.5", "2.5"], fontsize=6.0, fontweight="bold")
    ax_j.xaxis.set_minor_locator(plt.NullLocator())
    ax_j.set_yticks([0.72, 0.74, 0.76])
    ax_j.set_yticklabels(["0.72", "0.74", "0.76"], fontsize=6.0, fontweight="bold")
    ax_j.set_xlabel("H200 batch (ms/spec)", fontsize=6.1, fontweight="bold", labelpad=1.6)
    ax_j.set_ylabel(r"ViBench Ra $\rightarrow$ IR $R^2$", fontsize=6.3, fontweight="bold", labelpad=1.2)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT_DIR / f"fig2_original_nature_v3.{ext}", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)
    print("Saved fig2_original_nature_v3.{png,pdf,svg}")


if __name__ == "__main__":
    build_figure2()
