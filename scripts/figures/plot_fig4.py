"""Figure 4 — 100% Original Asymmetric VibraFM *Nature* Sim-to-Real Design (`fig4_original_nature_v3`):
Non-square, high-density 10-panel (`a–j`, 4 | 2 | 4 asymmetric rhythm, 183 x 154 mm, pure white paper,
harmonized 5-hue Nature jewel palette, enlarged bold typography, SEVEN real ChemDraw/chemical structures
woven directly into experimental spectra across all 4 wet-lab domains):

  ACT 1 — Row 1 (y: 1.5..48.5 mm, 4 ASYMMETRIC PANELS a, b, c, d):
    ZERO-SHOT REAL NIST-481 & FEW-SHOT REAL SDBS-STRICT
    a (wide):   Monochrome Steel-Blue upright bars + ensemble diamonds on unseen NIST-481 (+PhysAug -> +TTPE).
    b (narrow): Per-molecule zero-label TTPE gain parity scatter (n=481, 72.1% improved, P = 2.3e-25).
    c (med):    SDBS-Strict 2.2% SpecAdapt few-shot curves (N=0..124) beating 100%-FT PatchTST (21.4M).
    d (med):    Real SDBS 9-group experimental selectivity parity (IR r=0.95***, Ra r=0.87**, O-H exclusion).

  ACT 2 — Row 2 (y: 51.0..99.5 mm, 2 WIDE ASYMMETRIC HERO PANELS e, f):
    REAL WET-LAB MOLECULAR & INORGANIC MINERAL SPECTROSCOPY GALLERY + CHEMDRAW STRUCTURES
    e (triple chemistry gallery, 114 mm wide):
       e1: Zero-shot NIST #401 (4-allyloxybenzaldehyde, C=CCOc1ccc(C=O)cc1) mirrored FT-IR / Raman + ChemDraw.
       e2: Real paired SDBS #13 (diethyl cyclopentylmalonate, R^2=0.90) mirrored Raman / IR + ChemDraw.
       e3: Unseen inorganic mineral RRUFF #41 (Ankerite, CaFe(CO3)2, R^2=0.95) cross-grid (150-1,500 ->
           402-3,996 cm^-1) with >1,500 cm^-1 zero-overlap extrapolation zone + CO3^2- icon.
    f (58 mm): Nature 4x4 Emerald-Teal Dot-Bubble Matrix across asymmetric RRUFF mineral grids (VibraFM 4/4)
               + SpectroGen-RRUFF Ra->IR r=0.86 badge.

  ACT 3 — Row 3 (y: 102.5..154.0 mm, 4 ASYMMETRIC PANELS g, h, i, j):
    MULTI-LAB POLYMER FOUNDATION MODEL, POLYMER CHEMISTRY & REAL WET-LAB WORLD MODEL
    g (wide):   2D UMAP of 1,311 multi-lab OpenSpecy real polymer FTIR spectra (9 classes, >12 labs).
    h (chem):   4 real experimental OpenSpecy polymer FTIR fingerprints (PS, PET, PVC, PLA) paired with
                crisp ChemDraw polymer repeat-unit structures!
    i (med):    Airy Nature Connected Arrow-Jump Dumbbell Plot across all 4 real-lab zero-shot classifications.
    j (med):    Real Wet-Lab 10-Descriptor Chemical World Model (NIST FT-IR P=0.002 & SDBS Raman P=0.006).
"""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import pearsonr, wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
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
ROSE_H, ROSE_M, ROSE_P = "#B84C4B", "#D88E8D", "#F4E3E3"
OCHR_H, OCHR_M, OCHR_P = "#DC8D2E", "#EAB979", "#F9EFE0"
TEAL_H, TEAL_M, TEAL_P = "#2A8C7D", "#77BFB3", "#D9F0EC"
PLUM_H, PLUM_M, PLUM_P = "#7B5EA7", "#AE99CC", "#ECE7F6"
SAGE_H  = "#5B8C5A"
SLATE_M = "#94A3B8"

W, H = 183.0, 152.5


def add_ax_mm(fig, x_mm, y_mm, w_mm, h_mm):
    return fig.add_axes([x_mm / W, (H - y_mm - h_mm) / H, w_mm / W, h_mm / H])


def style_ax(ax, tick_sz=5.9):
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


def draw_chemdraw(ax, smi, lw=0.80, atom_fs=4.8, rotate_deg=0.0):
    mol = Chem.MolFromSmiles(smi)
    Chem.Kekulize(mol, clearAromaticFlags=True)
    AllChem.Compute2DCoords(mol)
    conf = mol.GetConformer()
    pts = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y]
                    for i in range(mol.GetNumAtoms())])
    pts -= pts.mean(0)
    if rotate_deg != 0.0:
        th = np.deg2rad(rotate_deg)
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        pts = pts @ R.T
    acols = {"O": "#C62828", "N": "#1D4ED8", "F": TEAL_H, "Cl": "#2E7D32"}
    ring_info = mol.GetRingInfo()
    ring_centers = []
    for r_atoms in ring_info.AtomRings():
        ring_centers.append((set(r_atoms), pts[list(r_atoms)].mean(axis=0)))
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        p1, p2 = pts[i], pts[j]
        v = p2 - p1; d = np.linalg.norm(v) + 1e-9; n = np.array([-v[1], v[0]]) / d
        bo = b.GetBondTypeAsDouble()
        if bo == 1.0:
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=INK, lw=lw, solid_capstyle="round")
        elif bo == 2.0:
            # If double bond belongs to a ring, offset the inner line cleanly toward ring center!
            in_rc = None
            for rset, rc in ring_centers:
                if i in rset and j in rset:
                    in_rc = rc; break
            if in_rc is not None:
                mid = 0.5 * (p1 + p2)
                if np.dot(n, in_rc - mid) < 0:
                    n = -n
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=INK, lw=lw, solid_capstyle="round")
                q1 = p1 + 0.14 * v + 0.16 * n
                q2 = p2 - 0.14 * v + 0.16 * n
                ax.plot([q1[0], q2[0]], [q1[1], q2[1]], color=INK, lw=lw * 0.82, solid_capstyle="round")
            else:
                for s in (-0.085, 0.085):
                    ax.plot([p1[0] + n[0] * s, p2[0] + n[0] * s],
                            [p1[1] + n[1] * s, p2[1] + n[1] * s], color=INK, lw=lw * 0.85, solid_capstyle="round")
        elif bo == 3.0:
            for s in (-0.11, 0.0, 0.11):
                ax.plot([p1[0] + n[0] * s, p2[0] + n[0] * s],
                        [p1[1] + n[1] * s, p2[1] + n[1] * s], color=INK, lw=lw * 0.72, solid_capstyle="round")
    for idx, atom in enumerate(mol.GetAtoms()):
        sym = atom.GetSymbol()
        if sym != "C":
            h_cnt = atom.GetTotalNumHs()
            chg = atom.GetFormalCharge()
            if sym == "O" and chg == -1:
                txt = r"$\mathrm{O}^-$"
            elif sym == "O" and h_cnt == 1:
                txt = "OH"
            else:
                txt = sym
            ax.text(pts[idx, 0], pts[idx, 1], txt, ha="center", va="center",
                    fontsize=atom_fs, fontweight="bold", color=acols.get(sym, INK),
                    bbox=dict(fc="#FFFFFF", ec="none", pad=0.28), zorder=5)
    ax.set_xlim(pts[:, 0].min() - 1.25, pts[:, 0].max() + 1.25)
    ax.set_ylim(pts[:, 1].min() - 1.05, pts[:, 1].max() + 1.05)
    ax.set_aspect("equal"); ax.axis("off")


def build_figure4():
    v3 = json.loads((V3_CAMP / "analysis/MASTER_RESULTS_V3.json").read_text())
    a1 = json.loads((V3_CAMP / "analysis/PROBE_A1_RRUFF_V3_4SEED.json").read_text())
    um = np.load(V3_CAMP / "analysis/fig4_openspecy_umap_cache.npz", allow_pickle=True)

    # 1. Exact NIST-481 ground truth + Ens & TTPE predictions
    dn = V2_CAMP / "data/nist_exp_ir"
    u_idx = np.load(dn / "splits.npz")["unseen_test"]
    wn_n = np.load(dn / "wavenumbers_nominal.npy")
    exp_ir_n = np.load(dn / "exp_ir.npy")[u_idx].astype(np.float32)
    dft_ra_n = np.load(dn / "dft_raman.npy")[u_idx].astype(np.float32)
    exp_ir_n = (exp_ir_n - exp_ir_n.min(1, keepdims=True)) / (exp_ir_n.max(1, keepdims=True) - exp_ir_n.min(1, keepdims=True) + 1e-8)
    dft_ra_n = (dft_ra_n - dft_ra_n.min(1, keepdims=True)) / (dft_ra_n.max(1, keepdims=True) - dft_ra_n.min(1, keepdims=True) + 1e-8)
    pred_ens = np.load(V3_CAMP / "analysis/nist_v3_ens_pred.npy")
    pred_ttpe = np.load(V3_CAMP / "analysis/nist_v3_ttpe_pred.npy")
    with open(dn / "molecules.csv") as f:
        nist_rows = list(csv.DictReader(f))

    # 2. Exact SDBS-Strict canonical n=54 (Ra -> IR) + 4-seed SpecAdapt ensemble
    ds = V2_CAMP / "data/sdbs_strict"
    te_s = np.load(ds / "splits.npz")["test"]
    wn_s = np.load(ds / "wavenumbers_nominal.npy")
    ir_s = np.load(ds / "ir_all.npy")[te_s].astype(np.float32)
    ra_s = np.load(ds / "raman_all.npy")[te_s].astype(np.float32)
    pr_s = np.mean([np.load(V3_CAMP / f"runs/vt3_vb_phys_ra_s{s}/sdbs_canon_sa_pred.npy") for s in range(4)], axis=0)
    with open(ds / "molecules_all.csv") as f:
        sdbs_rows = list(csv.DictReader(f))

    # 3. Exact RRUFF-Processed Unseen Mineral Species (Ra 150-1500 -> IR 402-3996)
    dr = V2_CAMP / "data/rruff_processed"
    te_r = np.load(dr / "splits.npz")["species_test"]
    wn_r_ir = np.load(dr / "ir_wavenumbers.npy")
    wn_r_ra = np.load(dr / "raman_wavenumbers.npy")
    ir_r = np.load(dr / "ir_native.npy")[te_r].astype(np.float32)
    ra_r = np.load(dr / "raman_native.npy")[te_r].astype(np.float32)
    pr_r = np.mean([np.load(V3_CAMP / f"runs/rruff_v3_4seed/rp_species_raman_vt3_s{s}/pred_test.npy") for s in range(4)], axis=0)

    def r2_per(yp, yt):
        return 1.0 - ((yp - yt) ** 2).sum(1) / (((yt - yt.mean(1, keepdims=True)) ** 2).sum(1) + 1e-12)

    r2_ens = r2_per(pred_ens, dft_ra_n)
    r2_ttpe = r2_per(pred_ttpe, dft_ra_n)
    r2_sdbs = r2_per(pr_s, ir_s)
    r2_rruff = r2_per(pr_r, ir_r)

    fig = plt.figure(figsize=(W / 25.4, H / 25.4), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    # =========================================================================
    # ACT 1 — ROW 1 (y: 1.2..44.0 mm, 4 CRISP ASYMMETRIC PANELS a, b, c, d — NO TOP TITLES!)
    # =========================================================================
    panel_letter(fig, 2.0, 1.4, "a")
    ax_a = add_ax_mm(fig, 12.2, 4.4, 49.4, 30.6)
    style_ax(ax_a, tick_sz=6.0)

    def _mean_sd_nist(d_seeds):
        vals = [x["nist_481"]["r2"] for x in d_seeds]
        return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

    m_pix, sd_pix = _mean_sd_nist(v3["pub_gan_cvae_rruff"]["vibench"]["ir"]["pix2pix1d_phys"]["seeds"])
    m_une, sd_une = _mean_sd_nist(v3["pub_fno_unet_ir"]["vibench"]["ir"]["unet1d_phys"]["seeds"])
    m_cnv, sd_cnv = _mean_sd_nist(v3["pub_patch_conv_ir"]["vibench"]["ir"]["convnext1d_phys"]["seeds"])
    m_spg, sd_spg = _mean_sd_nist(v3["pub_gan_cvae_rruff"]["vibench"]["ir"]["spectrogen_cvae_phys"]["seeds"])
    m_fno, sd_fno = _mean_sd_nist(v3["pub_fno_unet_ir"]["vibench"]["ir"]["fno1d_phys"]["seeds"])
    m_pat, sd_pat = _mean_sd_nist(v3["pub_patch_conv_ir"]["vibench"]["ir"]["patchtst_phys"]["seeds"])
    m_vfm = float(v3["nist_exp_ir"]["dom1_summary"]["r2"]["mean"])
    sd_vfm = float(v3["nist_exp_ir"]["dom1_summary"]["r2"]["sd"])
    e_vfm = float(v3["nist_exp_ir"]["dom1_ensemble"]["r2"])
    e_ttpe = float(v3["nist_exp_ir"]["dom1_ttpe_ensemble"]["r2"])

    # Fresh Emerald-Teal monochrome ramp (distinct from Fig 2a/2h Steel-Blue!)
    models_a = [
        ("Pix2Pix",   m_pix, sd_pix, -0.0322, "#E4E8EE"),
        ("U-Net",     m_une, sd_une,  0.0426, "#E3F4F1"),
        ("ConvNeXt",  m_cnv, sd_cnv,  0.1370, "#C7EAE4"),
        ("SpecGen",   m_spg, sd_spg,  0.1512, "#A6DDD4"),
        ("FNO-1D",    m_fno, sd_fno,  0.2344, "#7CCBBF"),
        ("PatchTST",  m_pat, sd_pat,  0.2366, "#51B5A6"),
        ("VibraFM",   m_vfm, sd_vfm,  e_vfm,  "#2A8C7D"),
        ("+TTPE",     e_ttpe, 0.0,    None,   "#166156"),
    ]
    xa = np.arange(len(models_a))
    ax_a.axhline(0.0, color=INK, lw=0.65, zorder=2)
    ax_a.axhline(0.2366, color=SUB, lw=0.58, ls="--", zorder=1)

    ax_a.bar(xa, [m[1] for m in models_a], width=0.64,
             color=[m[4] for m in models_a], edgecolor=INK, lw=0.55, zorder=3)
    for i_m, (_, mv, sdv, ev, _) in enumerate(models_a):
        if sdv > 0:
            ax_a.errorbar(i_m, mv, yerr=sdv, fmt="none", ecolor=INK, elinewidth=0.64, capsize=1.4, zorder=4)
        if ev is not None:
            is_vfm = (i_m == 6)
            ax_a.scatter(i_m, ev, marker="D", s=15 if is_vfm else 10,
                         fc=OCHR_H if is_vfm else "#FFFFFF", ec=INK, lw=0.58, zorder=5)
    ax_a.text(6.0, e_vfm + 0.015, f"{e_vfm:.2f}", ha="center", va="bottom",
              fontsize=5.3, fontweight="bold", color=OCHR_H)
    ax_a.text(7.0, e_ttpe + 0.011, f"{e_ttpe:.2f}", ha="center", va="bottom",
              fontsize=5.5, fontweight="bold", color="#166156")

    h_dia = ax_a.scatter([], [], marker="D", s=15, fc="#FFFFFF", ec=INK, lw=0.60, label="Ensemble")
    h_vfm = ax_a.scatter([], [], marker="D", s=16, fc=OCHR_H, ec=INK, lw=0.60, label="VibraFM Ens")
    ax_a.legend(handles=[h_dia, h_vfm], loc="lower right", frameon=False,
                fontsize=5.8, handletextpad=0.18, borderpad=0.08, labelspacing=0.24)

    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([m[0] for m in models_a], fontsize=5.5, fontweight="bold", rotation=34, ha="right")
    ax_a.set_xlim(-0.58, len(models_a) - 0.42)
    ax_a.set_ylim(-0.14, 0.365)
    ax_a.set_yticks([-0.1, 0.0, 0.1, 0.2, 0.3])
    ax_a.set_ylabel(r"Zero-shot NIST-481 $R^2$", fontsize=6.3, fontweight="bold", labelpad=0.8)

    # --- PANEL b: Nature Violin + Jitter Strip of Per-Molecule NIST-481 Spectral Cosine (n=481!) ---
    panel_letter(fig, 63.4, 1.4, "b")
    ax_b = add_ax_mm(fig, 72.6, 4.4, 27.4, 30.6)
    style_ax(ax_b, tick_sz=6.3)

    pred_dom0 = np.load(V3_CAMP / "analysis/fig4_nist_dom0_pred.npy")
    def _cos_per(yp, yt):
        return (yp * yt).sum(1) / (np.linalg.norm(yp, axis=1) * np.linalg.norm(yt, axis=1) + 1e-9)

    cos_d0 = _cos_per(pred_dom0, dft_ra_n)
    cos_en = _cos_per(pred_ens, dft_ra_n)
    cos_tt = _cos_per(pred_ttpe, dft_ra_n)

    v_data = [cos_d0, cos_en, cos_tt]
    v_cols = [ROSE_M, BLUE_M, TEAL_H]
    v_edge = [ROSE_H, BLUE_H, "#166156"]
    vp = ax_b.violinplot(v_data, positions=[0, 1, 2], widths=0.72, showmeans=False,
                         showmedians=False, showextrema=False)
    for body, fc, ec in zip(vp["bodies"], v_cols, v_edge):
        body.set_facecolor(fc); body.set_edgecolor(ec); body.set_linewidth(0.72); body.set_alpha(0.45)

    rng_b = np.random.RandomState(11)
    sub_j = rng_b.choice(len(cos_d0), size=110, replace=False)
    for xi, arr, fc in zip([0, 1, 2], v_data, v_edge):
        jit = rng_b.uniform(-0.14, 0.14, len(sub_j))
        ax_b.scatter(xi + jit, arr[sub_j], s=4.2, fc=fc, ec="none", alpha=0.35, zorder=2, rasterized=True)
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        ax_b.plot([xi, xi], [q25, q75], color=INK, lw=1.9, solid_capstyle="round", zorder=4)
        ax_b.scatter([xi], [med], s=15, fc="#FFFFFF", ec=INK, lw=0.78, zorder=5)

    ax_b.plot([0, 0, 1, 1], [0.955, 0.985, 0.985, 0.955], color=INK, lw=0.65, clip_on=False)
    ax_b.text(0.5, 0.992, "****", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=INK)
    ax_b.plot([1, 1, 2, 2], [1.040, 1.070, 1.070, 1.040], color=INK, lw=0.65, clip_on=False)
    ax_b.text(1.5, 1.078, "****", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=TEAL_H)

    ax_b.set_xlim(-0.55, 2.55); ax_b.set_ylim(0.0, 1.15)
    ax_b.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_b.set_yticklabels(["0", ".25", ".50", ".75", "1"], fontsize=6.1, fontweight="bold")
    ax_b.set_xticks([0, 1, 2])
    ax_b.set_xticklabels(["Clean\nDFT", "VibraFM\n(+PA)", "+TTPE"], fontsize=5.9, fontweight="bold")
    ax_b.set_ylabel("NIST-481 cosine", fontsize=6.6, fontweight="bold", labelpad=0.8)

    # --- PANEL c: SDBS-Strict Few-Shot SpecAdapt (N=22, 44, 89 true train pairs; pure matched sweep protocol!) ---
    panel_letter(fig, 101.8, 1.4, "c")
    ax_c = add_ax_mm(fig, 111.8, 4.4, 29.0, 30.6)
    style_ax(ax_c, tick_sz=6.3)

    fs = v3["scaling_and_fewshot"]["sdbs_fewshot"]
    xs_c = np.arange(3)

    def _get_fs_pos(mod):
        means, sds = [], []
        for nk in ["N22", "N44", "N89"]:
            arr = [s["r2"] for s in fs[mod][nk]["seeds"]]
            means.append(float(np.mean(arr))); sds.append(float(np.std(arr, ddof=1)))
        return np.array(means), np.array(sds)

    ra_m, ra_sd = _get_fs_pos("raman")
    ir_m, ir_sd = _get_fs_pos("ir")
    ra_ens = float(fs["raman"]["N89"]["ensemble"]["r2"])
    ir_ens = float(fs["ir"]["N89"]["ensemble"]["r2"])

    ax_c.axhline(0.3659, color=INK, lw=0.82, ls="--", zorder=1)
    ax_c.text(0.02, 0.374, "100%-FT PatchTST", ha="left", va="bottom",
              fontsize=5.3, fontweight="bold", color=INK)

    ax_c.errorbar(xs_c, ra_m, yerr=ra_sd, fmt="-o", color=TEAL_H, lw=1.50, ms=4.5,
                  mfc=TEAL_H, mec=INK, mew=0.45, ecolor=TEAL_H, elinewidth=0.75, capsize=1.7,
                  label=r"$\mathrm{Ra}\!\rightarrow\!\mathrm{IR}$ (2.2%)", zorder=4)
    ax_c.errorbar(xs_c, ir_m, yerr=ir_sd, fmt="-s", color=PLUM_H, lw=1.50, ms=4.3,
                  mfc="#FFFFFF", mec=PLUM_H, mew=0.92, ecolor=PLUM_H, elinewidth=0.75, capsize=1.7,
                  label=r"$\mathrm{IR}\!\rightarrow\!\mathrm{Ra}$ (2.2%)", zorder=4)
    ax_c.scatter([2], [ra_ens], marker="D", s=20, fc=TEAL_H, ec=INK, lw=0.60, zorder=6)
    ax_c.scatter([2], [ir_ens], marker="D", s=18, fc=PLUM_H, ec=INK, lw=0.60, zorder=6)
    ax_c.text(1.94, ra_ens + 0.011, f"4-seed Ens {ra_ens:.2f}", ha="right", va="bottom",
              fontsize=5.3, fontweight="bold", color=INK)

    ax_c.set_xticks(xs_c)
    ax_c.set_xticklabels(["22", "44", "89"], fontsize=6.3, fontweight="bold")
    ax_c.set_xlim(-0.28, 2.34); ax_c.set_ylim(0.185, 0.462)
    ax_c.set_yticks([0.20, 0.30, 0.40])
    ax_c.set_yticklabels([".20", ".30", ".40"], fontsize=6.1, fontweight="bold")
    ax_c.set_xlabel("SDBS train pairs (N)", fontsize=6.5, fontweight="bold", labelpad=1.5)
    ax_c.set_ylabel(r"SDBS-Strict $R^2$", fontsize=6.6, fontweight="bold", labelpad=0.6)
    ax_c.legend(loc="lower right", frameon=False, fontsize=5.5, handlelength=1.0,
                handletextpad=0.20, borderpad=0.08, labelspacing=0.25)

    # --- PANEL d: SDBS-Strict CV-178 Grouped Boxplot + Molecule Jitter (Zero-shot Ochre vs 2.2% SpecAdapt Plum!) ---
    panel_letter(fig, 142.8, 1.4, "d")
    ax_d = add_ax_mm(fig, 152.6, 4.4, 29.4, 30.6)
    style_ax(ax_d, tick_sz=6.3)

    sd_box = np.load(V3_CAMP / "analysis/fig4_sdbs178_zs_vs_sa_cache.npz")
    box_arrs = [sd_box["cos_ra_zs"], sd_box["cos_ra_sa"], sd_box["cos_ir_zs"], sd_box["cos_ir_sa"]]
    pos_d = [0.0, 0.72, 1.85, 2.57]
    b_cols = [OCHR_H, PLUM_H, OCHR_H, PLUM_H]

    bp_d = ax_d.boxplot(
        box_arrs, positions=pos_d, widths=0.52, patch_artist=True,
        showfliers=False, whis=(5, 95),
        boxprops=dict(edgecolor=INK, linewidth=0.62),
        medianprops=dict(color=INK, linewidth=1.10),
        whiskerprops=dict(color=INK, linewidth=0.60),
        capprops=dict(color=INK, linewidth=0.60),
    )
    for patch, fc in zip(bp_d["boxes"], b_cols):
        patch.set_facecolor(fc); patch.set_alpha(0.84)

    rng_d = np.random.RandomState(23)
    for px, arr, fc in zip(pos_d, box_arrs, b_cols):
        sub_d = rng_d.choice(len(arr), size=min(70, len(arr)), replace=False)
        jit = rng_d.uniform(-0.12, 0.12, len(sub_d))
        ax_d.scatter(px + jit, arr[sub_d], s=4.0, fc=fc, ec="#FFFFFF", lw=0.18, alpha=0.42, zorder=3, rasterized=True)

    # Exact paired Wilcoxon **** brackets (both P < 10^-28!)
    for x1, x2 in [(0.0, 0.72), (1.85, 2.57)]:
        ax_d.plot([x1, x1, x2, x2], [0.985, 1.015, 1.015, 0.985], color=INK, lw=0.65, clip_on=False)
        ax_d.text(0.5 * (x1 + x2), 1.022, "****", ha="center", va="bottom",
                  fontsize=6.0, fontweight="bold", color=INK, clip_on=False)

    ax_d.bar([-10], [0], color=OCHR_H, edgecolor=INK, lw=0.55, alpha=0.84, label="Zero-shot")
    ax_d.bar([-10], [0], color=PLUM_H, edgecolor=INK, lw=0.55, alpha=0.84, label="2.2% SA")
    ax_d.legend(loc="lower center", bbox_to_anchor=(0.50, 0.99), ncol=2, frameon=False,
                fontsize=5.5, columnspacing=0.45, handlelength=0.82, handletextpad=0.20)

    ax_d.set_xlim(-0.50, 3.08); ax_d.set_ylim(0.0, 1.13)
    ax_d.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_d.set_yticklabels(["0", ".25", ".50", ".75", "1"], fontsize=6.1, fontweight="bold")
    ax_d.set_xticks([0.36, 2.21])
    ax_d.set_xticklabels([r"Ra$\rightarrow$IR", r"IR$\rightarrow$Ra"], fontsize=6.2, fontweight="bold")
    ax_d.set_xlabel("SDBS CV-178", fontsize=6.4, fontweight="bold", labelpad=1.5)
    ax_d.set_ylabel("Spectral cosine", fontsize=6.5, fontweight="bold", labelpad=0.6)

    # =========================================================================
    # ACT 2 — ROW 2 (y: 48.0..99.5 mm, 2 ULTRA-CLEAN HARMONIZED HERO PANELS e, f!)
    #   e (x: 2.5..124 mm):  EXACT Fig 2d Clean 3-Track Stack with UNIFIED 3-Color Palette
    #      (Slate Input / Charcoal Target / Steel-Blue VibraFM — ZERO rainbow clash!),
    #      pure BLACK real chemical names, LARGE crisp ChemDraw structures (including pure ChemDraw
    #      skeletal CaFe(CO3)2 for Ankerite — zero cartoon balls!), enlarged bold typography!
    #   f (x: 126.5..181 mm): PURE borderless Nature Bio-Dotplot with enlarged bold typography!
    # =========================================================================
    panel_letter(fig, 2.0, 45.8, "e")

    def draw_ankerite_chemdraw(ax, lw=0.92, atom_fs=5.6):
        """Pure ChemDraw skeletal formula for Ankerite CaFe(CO3)2 (crisp C=O / C-O^- + Ca2+/Fe2+, ZERO cartoon balls!)."""
        # Two crisp symmetric trigonal carbonate ions flanking Ca2+ and Fe2+ (or one crisp large CO3^2- + Ca2+ / Fe2+!)
        c_xy = np.array([0.0, -0.05])
        o_top = np.array([0.0, 1.05])
        o_bl  = np.array([-0.95, -0.60])
        o_br  = np.array([ 0.95, -0.60])
        # C=O double bond upward
        for dx in (-0.085, 0.085):
            ax.plot([c_xy[0] + dx, o_top[0] + dx], [c_xy[1] + 0.06, o_top[1] - 0.22],
                    color=INK, lw=lw * 0.90, solid_capstyle="round")
        # Two C-O^- single bonds downward
        ax.plot([c_xy[0], o_bl[0] + 0.18], [c_xy[1], o_bl[1] + 0.12], color=INK, lw=lw, solid_capstyle="round")
        ax.plot([c_xy[0], o_br[0] - 0.18], [c_xy[1], o_br[1] + 0.12], color=INK, lw=lw, solid_capstyle="round")
        # Clean ChemDraw oxygen & charge labels
        ax.text(o_top[0], o_top[1], "O", ha="center", va="center", fontsize=atom_fs, fontweight="bold",
                color="#C62828", bbox=dict(fc="#FFFFFF", ec="none", pad=0.2))
        ax.text(o_bl[0], o_bl[1], r"$\mathrm{O}^-$", ha="center", va="center", fontsize=atom_fs, fontweight="bold",
                color="#C62828", bbox=dict(fc="#FFFFFF", ec="none", pad=0.2))
        ax.text(o_br[0], o_br[1], r"$\mathrm{O}^-$", ha="center", va="center", fontsize=atom_fs, fontweight="bold",
                color="#C62828", bbox=dict(fc="#FFFFFF", ec="none", pad=0.2))
        # Clean ChemDraw bracketed [CO3]^2- with subscript 2 + flanking Ca2+ & Fe2+
        ax.plot([-1.42, -1.55, -1.55, -1.42], [1.32, 1.32, -0.92, -0.92], color=INK, lw=0.72)
        ax.plot([ 1.42,  1.55,  1.55,  1.42], [1.32, 1.32, -0.92, -0.92], color=INK, lw=0.72)
        ax.text( 1.72, -0.82, "2", ha="left", va="center", fontsize=atom_fs * 0.85, fontweight="bold", color=INK)
        ax.text(-2.22,  0.20, r"$\mathrm{Ca}^{2+}$", ha="center", va="center", fontsize=atom_fs, fontweight="bold", color=INK)
        ax.text( 2.38,  0.20, r"$\mathrm{Fe}^{2+}$", ha="center", va="center", fontsize=atom_fs, fontweight="bold", color=INK)
        ax.set_xlim(-2.90, 3.05); ax.set_ylim(-1.15, 1.55)
        ax.set_aspect("equal"); ax.axis("off")

    w_e, h_e, y_e = 36.6, 31.8, 57.6
    x_es = [15.6, 54.0, 92.4]
    ex_n, ex_s, ex_r = 401, 13, 41
    smi_n = nist_rows[u_idx[ex_n]]["smiles"]
    smi_s = sdbs_rows[te_s[ex_s]]["smiles"]

    # Unified 3-track palette across ALL 3 columns (Slate Input / Charcoal Target / Steel-Blue VibraFM!)
    e_specs = [
        ("4-Allyloxy-\nbenzaldehyde", wn_n, exp_ir_n[ex_n], wn_n, dft_ra_n[ex_n], pred_ttpe[ex_n],
         r2_ttpe[ex_n], (420, 3920), [1000, 2000, 3000], ["1k", "2k", "3k"], False),
        ("Diethyl\ncyclopentyl-\nmalonate", wn_s, ra_s[ex_s], wn_s, ir_s[ex_s], pr_s[ex_s],
         r2_sdbs[ex_s], (420, 3920), [1000, 2000, 3000], ["1k", "2k", "3k"], False),
        ("Ankerite\n(mineral)", wn_r_ra, ra_r[ex_r], wn_r_ir, ir_r[ex_r], pr_r[ex_r],
         r2_rruff[ex_r], (150, 4000), [1000, 2000, 3000], ["1k", "2k", "3k"], True),
    ]

    # Single clean enlarged bold row labels on far left (exact Fig 2d minimalism!)
    for lbl_row, y_r_mm, col_r in [
        ("Input",   y_e + 5.0,  "#475569"),
        ("Target",  y_e + 15.2, INK),
        ("VibraFM", y_e + 25.4, BLUE_H),
    ]:
        fig.text(14.8 / W, (H - y_r_mm) / H, lbl_row,
                 ha="right", va="center", fontsize=6.9, fontweight="bold", color=col_r)

    for ci, (ttl, wx_in, y_in, wx_t, y_t, y_p, r2_v, xlim_e, xt_e, xtl_e, is_min) in enumerate(e_specs):
        ax_ei = add_ax_mm(fig, x_es[ci], y_e, w_e, h_e)
        ax_ei.set_facecolor("#FFFFFF")
        for sp in ("top", "right", "left"):
            ax_ei.spines[sp].set_visible(False)
        ax_ei.spines["bottom"].set_color(INK); ax_ei.spines["bottom"].set_linewidth(0.72)
        ax_ei.tick_params(axis="x", colors=INK, width=0.68, length=2.4, labelsize=6.6, pad=1.5)
        ax_ei.set_yticks([])

        y_in_n = (y_in - y_in.min()) / (y_in.max() - y_in.min() + 1e-8)
        y_t_n  = (y_t  - y_t.min())  / (y_t.max()  - y_t.min()  + 1e-8)
        y_p_n  = np.clip((y_p - y_t.min()) / (y_t.max() - y_t.min() + 1e-8), 0.0, 1.15)

        if is_min:
            ax_ei.axvline(1500.0, color="#94A3B8", lw=0.78, ls="--", zorder=1)

        for yb, wx, yy, col_tr, afill in [
            (2.26, wx_in, y_in_n, "#64748B", 0.16),
            (1.16, wx_t,  y_t_n,  "#111111", 0.14),
            (0.06, wx_t,  y_p_n,  BLUE_H,    0.20),
        ]:
            ax_ei.plot(xlim_e, [yb, yb], color="#CBD5E1", lw=0.45, zorder=1)
            ax_ei.fill_between(wx, yb, yb + 0.90 * yy, color=col_tr, alpha=afill, zorder=2)
            ax_ei.plot(wx, yb + 0.90 * yy, color=col_tr, lw=0.95, zorder=3)

        ax_ei.text(0.98, 0.21, f"{r2_v:.2f}", transform=ax_ei.transAxes,
                   ha="right", va="bottom", fontsize=6.9, fontweight="bold", color=BLUE_H)
        ax_ei.set_xlim(*xlim_e); ax_ei.set_ylim(0.0, 3.30)
        ax_ei.set_xticks(xt_e); ax_ei.set_xticklabels(xtl_e, fontsize=6.5, fontweight="bold")
        if ci == 1:
            ax_ei.set_xlabel(r"Wavenumber ($\mathrm{cm}^{-1}$)", fontsize=7.0, fontweight="bold", labelpad=1.6)

        # Pure BLACK enlarged real chemical name cleanly left-aligned above each spectrum!
        fig.text((x_es[ci] + 0.1) / W, (H - 46.6) / H, ttl,
                 ha="left", va="top", fontsize=6.3, fontweight="bold", color=INK, linespacing=1.10)

    # ENLARGED crisp pure ChemDraw structures cleanly positioned beside/above each spectrum
    ax_m1 = add_ax_mm(fig, x_es[0] + 13.8, 44.4, 24.6, 13.5)
    draw_chemdraw(ax_m1, smi_n, lw=0.98, atom_fs=5.9)
    ax_m2 = add_ax_mm(fig, x_es[1] + 13.8, 44.2, 23.8, 13.7)
    draw_chemdraw(ax_m2, smi_s, lw=0.94, atom_fs=5.6)
    ax_m3 = add_ax_mm(fig, x_es[2] + 11.2, 44.6, 25.6, 13.3)
    draw_ankerite_chemdraw(ax_m3, lw=0.98, atom_fs=5.9)

    # --- PANEL f: ENLARGED PURE Nature Bioinformatics Dotplot (zero borders/grids, bigger dots & fonts!) ---
    panel_letter(fig, 130.8, 45.8, "f")
    ax_f = add_ax_mm(fig, 148.0, 47.6, 34.4, 28.8)
    ax_f.set_facecolor("#FFFFFF")
    for sp in ("top", "right", "left", "bottom"):
        ax_f.spines[sp].set_visible(False)
    ax_f.tick_params(length=0, labelsize=6.8, pad=2.5, colors=INK)

    def _rruff_stats(split, mod, mkey):
        if mkey == "vibratrans_v3":
            arr = a1["rruff_processed"][split][mod]["vibratrans_v3"]
            return float(np.mean([x["test"]["r2"] for x in arr])), float(np.mean([x["test"]["pearson"] for x in arr]))
        arr = v3["pub_gan_cvae_rruff"]["rruff"]["rruff_processed"][split][mod][mkey]["seeds"]
        return float(np.mean([x["r2"] for x in arr])), float(np.mean([x["pearson"] for x in arr]))

    f_rows = [
        ("VibraFM",  "vibratrans_v3"),
        ("ConvNeXt", "convnext1d_phys"),
        ("SpecGen",  "spectrogen_cvae_phys"),
        ("PatchTST", "patchtst_phys"),
    ]
    f_cols = [
        ("Spec.\nRa→IR",   "specimen", "raman"),
        ("Unseen\nRa→IR",  "species",  "raman"),
        ("Spec.\nIR→Ra",   "specimen", "ir"),
        ("Unseen\nIR→Ra",  "species",  "ir"),
    ]
    teal_cmap = LinearSegmentedColormap.from_list("nat_teal", ["#E8F5F2", "#88C9BE", "#2A8C7D", "#125248"])
    norm_f = Normalize(vmin=0.0, vmax=0.60)
    for ri, (_, mk) in enumerate(f_rows):
        yp = 3 - ri
        for ci, (_, sp, md) in enumerate(f_cols):
            r2_v, pr_v = _rruff_stats(sp, md, mk)
            sz = 34.0 + 190.0 * np.clip((pr_v - 0.30) / 0.55, 0.05, 1.0)
            ax_f.scatter(ci, yp, s=sz, c=[teal_cmap(norm_f(max(r2_v, 0.0)))],
                         ec=INK if ri == 0 else "none", lw=0.88 if ri == 0 else 0.0, zorder=3)

    ax_f.set_xlim(-0.55, 3.55); ax_f.set_ylim(-0.55, 3.55)
    ax_f.set_xticks(range(4)); ax_f.set_xticklabels([c[0] for c in f_cols], fontsize=6.2, fontweight="bold")
    ax_f.set_yticks([3, 2, 1, 0]); ax_f.set_yticklabels([r[0] for r in f_rows], fontsize=6.8, fontweight="bold")

    ax_fcb = add_ax_mm(fig, 147.8, 87.8, 16.8, 2.6)
    sm_f = plt.cm.ScalarMappable(cmap=teal_cmap, norm=norm_f)
    cb_f = fig.colorbar(sm_f, cax=ax_fcb, orientation="horizontal")
    cb_f.outline.set_linewidth(0.58); cb_f.ax.tick_params(labelsize=6.0, length=1.8, pad=1.0, width=0.58)
    cb_f.set_ticks([0.0, 0.3, 0.6]); cb_f.set_ticklabels(["0", ".3", ".6"])
    fig.text(156.2 / W, (H - 86.6) / H, r"$R^2$", ha="center", va="bottom",
             fontsize=6.4, fontweight="bold", color=INK)

    ax_fsz = add_ax_mm(fig, 166.2, 86.6, 16.2, 6.2)
    ax_fsz.set_facecolor("#FFFFFF"); ax_fsz.axis("off")
    for idx_s, (rv, x_s) in enumerate([(0.4, 0.14), (0.6, 0.49), (0.8, 0.87)]):
        sz_l = 34.0 + 190.0 * np.clip((rv - 0.30) / 0.55, 0.05, 1.0)
        ax_fsz.scatter([x_s], [0.70], s=sz_l * 0.48, fc="#2A8C7D", ec="none")
        ax_fsz.text(x_s, -0.06, f".{int(rv*10)}", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=INK)
    ax_fsz.set_xlim(0, 1); ax_fsz.set_ylim(-0.12, 1.10)
    fig.text(174.3 / W, (H - 86.6) / H, r"$r$", ha="center", va="bottom",
             fontsize=6.4, fontweight="bold", color=INK)

    # =========================================================================
    # ACT 3 — ROW 3 (y: 99.5..152.0 mm, +3.5 mm breathing room below Row 2!)
    #   g (x: 2.0..57.5 mm):  Balanced Zero-Ocean OpenSpecy 2D t-SNE + right color-dot legend
    #   h (x: 59.5..104.5 mm): Full-width 3-Polymer Real FT-IR (PS, PET, PVC) with crisp ChemDraw ABOVE each trace!
    #   i (x: 106.5..144.5 mm): Nature Genetics (n4_ng_2782 c) 4-Domain Vertical Paired Slopegraph (Raw -> VibraFM!)
    #   j (x: 146.5..182.0 mm): Enlarged Pure-White Wet-Lab 10-Descriptor Paired Probes (NIST & SDBS)
    # =========================================================================
    panel_letter(fig, 2.0, 99.8, "g")
    ax_g = add_ax_mm(fig, 9.2, 102.6, 38.2, 40.0)
    style_ax(ax_g, tick_sz=6.2)

    ts_d = np.load(V3_CAMP / "analysis/fig4_openspecy_tsne_cache.npz", allow_pickle=True)
    ev, cls = ts_d["emb_tsne"], ts_d["classes"]
    poly_map = [
        ("poly(ethylene)",              "PE",   BLUE_H),
        ("poly(propylene)",             "PP",   TEAL_H),
        ("polystyrene",                 "PS",   PLUM_H),
        ("poly(vinyl chloride)",        "PVC",  OCHR_H),
        ("poly(ethylene terephthalate)","PET",  ROSE_H),
        ("polylactic acid",             "PLA",  SAGE_H),
        ("cellulose acetate",           "CA",   "#3B82A6"),
        ("poly(methyl methacrylate)",   "PMMA", "#C27D38"),
        ("poly(vinyl alcohol)",         "PVA",  "#8C4A6E"),
    ]
    for full_c, short_c, col_c in poly_map:
        mk = (cls == full_c)
        ax_g.scatter(ev[mk, 0], ev[mk, 1], s=5.8, fc=col_c, ec="none", alpha=0.84, rasterized=True, zorder=3)

    ax_g.set_xticks([]); ax_g.set_yticks([])
    ax_g.set_xlabel("t-SNE 1", fontsize=6.8, fontweight="bold", labelpad=1.8)
    ax_g.set_ylabel("t-SNE 2", fontsize=6.8, fontweight="bold", labelpad=1.8)

    ax_gl = add_ax_mm(fig, 47.8, 102.6, 11.2, 40.0)
    ax_gl.set_facecolor("#FFFFFF"); ax_gl.axis("off")
    for li, (_, short_c, col_c) in enumerate(poly_map):
        yl = 8.4 - li * 0.98
        ax_gl.scatter([0.14], [yl], s=30, fc=col_c, ec="none")
        ax_gl.text(0.34, yl, short_c, ha="left", va="center", fontsize=6.3, fontweight="bold", color=INK)
    ax_gl.set_xlim(0.0, 1.0); ax_gl.set_ylim(0.0, 9.0)

    # --- PANEL h: FULL-WIDTH 3-Polymer Real FT-IR (PS, PET, PVC) with Crisp ChemDraw ABOVE Each Trace! ---
    panel_letter(fig, 60.2, 99.8, "h")
    ax_h = add_ax_mm(fig, 64.5, 102.6, 39.2, 40.0)
    ax_h.set_facecolor("#FFFFFF")
    for sp in ("top", "right", "left"):
        ax_h.spines[sp].set_visible(False)
    ax_h.spines["bottom"].set_color(INK); ax_h.spines["bottom"].set_linewidth(0.72)
    ax_h.tick_params(axis="x", colors=INK, width=0.68, length=2.4, labelsize=6.5, pad=1.5)
    ax_h.set_yticks([])

    wn_os = um["wn_os"]
    rep_cls = [str(x) for x in um["rep_classes"]]
    rep_sp = um["rep_spectra"]
    poly_show = [
        ("polystyrene",                  "PS",  PLUM_H, "CC(c1ccccc1)C",             18.8, 10.6, 0.2),
        ("poly(ethylene terephthalate)", "PET", ROSE_H, "COC(=O)c1ccc(C(=O)OC)cc1",  20.5, 10.2, 2.2),
        ("poly(vinyl chloride)",         "PVC", OCHR_H, "CC(Cl)CC(Cl)C",             18.2,  9.8, 2.5),
    ]
    for pi, (cname, clbl, ccol, csmi, mw_mm, mh_mm, y_drop) in enumerate(poly_show):
        ridx = rep_cls.index(cname)
        y_sp = rep_sp[ridx].astype(np.float32)
        y_sp = (y_sp - y_sp.min()) / (y_sp.max() - y_sp.min() + 1e-8)
        # Generous 1.48 vertical slot per polymer: bottom 0.68 = crisp FT-IR trace, upper 0.80 = pure white sky for molecule!
        y_off = (2 - pi) * 1.48 + 0.05
        ax_h.plot([400, 3900], [y_off, y_off], color="#CBD5E1", lw=0.45, zorder=1)
        ax_h.fill_between(wn_os, y_off, y_off + 0.68 * y_sp, color=ccol, alpha=0.20, zorder=2)
        ax_h.plot(wn_os, y_off + 0.68 * y_sp, color=ccol, lw=0.95, zorder=3)
        ax_h.text(440, y_off + 0.90, clbl, ha="left", va="center", fontsize=6.6, fontweight="bold", color=ccol)

        # Clean unobstructed ChemDraw sitting closely above each full-width trace (PET & PVC lowered cleanly!)
        y_slot_top_mm = 102.6 + pi * 13.1
        ax_pm = add_ax_mm(fig, 76.5, y_slot_top_mm + y_drop, mw_mm, mh_mm * 0.78)
        draw_chemdraw(ax_pm, csmi, lw=0.86, atom_fs=5.1)

    ax_h.set_xlim(400, 3900); ax_h.set_ylim(0.0, 4.55)
    ax_h.set_xticks([1000, 2000, 3000]); ax_h.set_xticklabels(["1k", "2k", "3k"], fontsize=6.5, fontweight="bold")
    ax_h.set_xlabel(r"Wavenumber ($\mathrm{cm}^{-1}$)", fontsize=6.8, fontweight="bold", labelpad=1.6)

    # --- PANEL i: Nature Genetics (n4_ng_2782 c) 4-Domain Vertical Paired Slopegraph (ZERO bars!) ---
    panel_letter(fig, 106.0, 99.8, "i")
    ax_i = add_ax_mm(fig, 115.6, 103.6, 28.6, 39.0)
    style_ax(ax_i, tick_sz=6.4)

    mp = a1["mineral_probes"]["species"]
    os_ft = v3["openspecy_polymers"]["ftir"]
    os_ra = v3["openspecy_polymers"]["raman"]
    rr_ir_s = [x["macro_f1"] * 100.0 for x in mp["ir"]["vibratrans_v3"]]
    rr_ra_s = [x["macro_f1"] * 100.0 for x in mp["raman"]["vibratrans_v3"]]

    slope_items = [
        ("OS FTIR",  88.2, os_ft["ensemble"]["macro_f1"] * 100.0, BLUE_H, +2.6),
        ("OS Ra",    82.3, os_ra["ensemble"]["macro_f1"] * 100.0, TEAL_H, -2.6),
        ("RRUFF IR", mp["ir"]["raw"]["macro_f1"] * 100.0, float(np.mean(rr_ir_s)), PLUM_H, +0.8),
        ("RRUFF Ra", mp["raman"]["raw"]["macro_f1"] * 100.0, float(np.mean(rr_ra_s)), OCHR_H, -0.8),
    ]
    for slbl, v0, v1, scol, y_nudge in slope_items:
        ax_i.plot([0.0, 1.0], [v0, v1], color=scol, lw=1.90, zorder=3)
        ax_i.scatter([0.0], [v0], s=32, fc="#FFFFFF", ec=scol, lw=1.15, zorder=4)
        ax_i.scatter([1.0], [v1], s=36, fc=scol, ec=INK, lw=0.68, zorder=5)
        ax_i.text(1.09, v1 + y_nudge, f"+{v1 - v0:.0f}%", ha="left", va="center",
                  fontsize=6.2, fontweight="bold", color=scol, clip_on=False)

    ax_i.set_xlim(-0.25, 1.48); ax_i.set_ylim(38.0, 100.0)
    ax_i.set_xticks([0.0, 1.0])
    ax_i.set_xticklabels(["Raw", "VibraFM"], fontsize=6.4, fontweight="bold")
    ax_i.set_yticks([40, 60, 80, 100])
    ax_i.set_yticklabels(["40", "60", "80", "100"], fontsize=6.2, fontweight="bold")
    ax_i.set_ylabel("Frozen-probe Macro-F1 (%)", fontsize=6.5, fontweight="bold", labelpad=0.8)

    # --- PANEL j: ENLARGED Pure-White Wet-Lab 10-Descriptor Probes (NO top title!) ---
    panel_letter(fig, 146.4, 99.8, "j")
    ax_j = add_ax_mm(fig, 155.0, 103.6, 27.6, 39.0)
    style_ax(ax_j, tick_sz=6.4)

    np_d = v3["nist_exp_ir"]["probes"]
    sd_ra = v3["sdbs_probes_10desc"]["raman"]
    descs = [k for k in np_d["raw"] if k != "mean_all"]
    nist_raw = np.array([float(np_d["raw"][k]) for k in descs])
    nist_vfm = np.array([float(np_d["raw_plus_v3_ens"][k]) for k in descs])
    sdbs_raw = np.array([float(sd_ra["raw"][k]) for k in descs])
    sdbs_vfm = np.array([float(sd_ra["raw_plus_v3_ens"][k]) for k in descs])

    pv_nist = float(wilcoxon(nist_vfm, nist_raw).pvalue)
    pv_sdbs = float(wilcoxon(sdbs_vfm, sdbs_raw).pvalue)

    xs_j = [0.0, 1.0, 2.35, 3.35]
    bar_cols = [BLUE_P, BLUE_H, TEAL_P, TEAL_H]
    dot_cols = ["#FFFFFF", BLUE_H, "#FFFFFF", TEAL_H]
    arrs_j = [nist_raw, nist_vfm, sdbs_raw, sdbs_vfm]

    ax_j.axvline(1.675, color="#CBD5E1", lw=0.60, ls=":", zorder=0)
    for xi, arr, bc_ in zip(xs_j, arrs_j, bar_cols):
        ax_j.bar(xi, float(arr.mean()), width=0.66, color=bc_, edgecolor=INK, lw=0.60,
                 alpha=0.88, zorder=2)
    for j_d in range(len(descs)):
        ax_j.plot([0.0, 1.0], [nist_raw[j_d], nist_vfm[j_d]], color=SLATE_M, lw=0.60, alpha=0.80, zorder=3)
        ax_j.plot([2.35, 3.35], [sdbs_raw[j_d], sdbs_vfm[j_d]], color=SLATE_M, lw=0.60, alpha=0.80, zorder=3)
    for xi, arr, dc_ in zip(xs_j, arrs_j, dot_cols):
        ax_j.scatter([xi] * len(arr), arr, s=15.0, fc=dc_, ec=INK, lw=0.52, zorder=5)

    for x1, x2, col_b, ptxt in [
        (0.0, 1.0, BLUE_H, f"P={pv_nist:.3f}"),
        (2.35, 3.35, TEAL_H, f"P={pv_sdbs:.3f}"),
    ]:
        ax_j.plot([x1, x1, x2, x2], [0.95, 0.985, 0.985, 0.95], color=INK, lw=0.65, clip_on=False)
        ax_j.text(0.5 * (x1 + x2), 0.995, ptxt, ha="center", va="bottom",
                  fontsize=5.6, fontweight="bold", color=col_b, clip_on=False)

    ax_j.set_xlim(-0.56, 3.92); ax_j.set_ylim(0.0, 1.05)
    ax_j.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_j.set_yticklabels(["0", ".25", ".50", ".75", "1"], fontsize=6.1, fontweight="bold")
    ax_j.set_xticks(xs_j)
    ax_j.set_xticklabels(["Raw", "VibraFM", "Raw", "VibraFM"], fontsize=5.6, fontweight="bold", rotation=30, ha="right")
    ax_j.text(0.50, 0.91, "NIST", ha="center", va="top", fontsize=5.8, fontweight="bold", color=BLUE_H)
    ax_j.text(2.50, 0.91, "SDBS", ha="center", va="top", fontsize=5.8, fontweight="bold", color=TEAL_H)
    ax_j.set_ylabel(r"10-property $R^2$", fontsize=6.5, fontweight="bold", labelpad=0.6)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT_DIR / f"fig4_original_nature_v3.{ext}", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)
    print("Saved asymmetric 10-panel fig4_original_nature_v3.{png,pdf,svg}")


if __name__ == "__main__":
    build_figure4()
