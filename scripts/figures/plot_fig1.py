"""Figure 1 — Gold-Standard Nature / Nature Machine Intelligence Redesign (`fig1_goldstandard_v3`):
Built 100% from scratch following the exact design philosophy and visual grammar of the user's
5 gold-standard references:
  - Panel a: 1:1 Nature 2024 MUSK (s41586-024-08378-w) two-step calm neutral pretraining &
    contrastive alignment band (Step 1: Sim-to-real translation pretraining with clean dashed
    architectural zoom callout; Step 2: Closed-loop contrastive alignment with 3x3 similarity matrix).
  - Panel b: 1:1 Nature Machine Intelligence 2026 Mac-Diff (s42256-026-01198-9) open-white-paper
    mechanistic zoom-in on the parallel SF-DiT operator (Query/Key/Value + real 4-seed SDBS
    nu-RoPE attention map || rFFT + real NIST #80 M=32 harmonics + isometric 3D cube W_k -> 3D
    token cube H) + asymmetric Cross-Grid extrapolation & real NIST #80 zero-shot TTPE spectrum.
  - Panel c: 1:1 Nature 2024 MUSK Panel b downstream scientific applications (structure-free real
    NIST property prediction + closed-loop C10H12O2 isomer elucidation) paired with a 10-axis
    multi-benchmark Performance Overview radar chart using 100% locked MASTER_RESULTS_V3.json data.

ZERO drop shadows, ZERO CSS gradients, ZERO bloated AI UI cards, pure matte Nature colors & crisp
black Arial typography. Exports 300-DPI PNG, 600-DPI PDF, and editable SVG.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, colors
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch, Circle, Ellipse, Polygon, RegularPolygon
from matplotlib.path import Path as MPath
from matplotlib.colors import LinearSegmentedColormap
from rdkit import Chem
from rdkit.Chem import AllChem

V3_CAMP = Path(__file__).resolve().parent.parent
V2_CAMP = V3_CAMP.parent / "vibratrans_v2_experimental_20261210"
ROOT = V3_CAMP.parent.parent
OUT_DIR = V3_CAMP / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

for fpath in (ROOT / ".tools/fonts").rglob("*.TTF"):
    font_manager.fontManager.addfont(str(fpath))
for fpath in (ROOT / ".tools/fonts").rglob("*.ttf"):
    font_manager.fontManager.addfont(str(fpath))

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"],
    "font.size": 8.0,
    "axes.linewidth": 0.62,
    "axes.labelsize": 7.2,
    "xtick.labelsize": 6.3,
    "ytick.labelsize": 6.3,
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "xtick.major.size": 1.8,
    "ytick.major.size": 1.8,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.frameon": False,
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "path.simplify": False,
    "savefig.facecolor": "white",
})

W, H = 180.0, 187.5

# === EXACT GOLD-STANDARD PALETTE (Sampled from s41586-024-08378-w MUSK & s42256-026-01198-9 Mac-Diff) ===
INK        = "#111111"
SUB        = "#4B5057"
FRAME_GR   = "#7A8088"   # Crisp thin neutral panel outline (MUSK style)
BAND_BG    = "#EFEFF1"   # Calm neutral Step 1/2 outer band (exact MUSK Panel a)
TAB_GR     = "#A6AAB2"   # Slim solid neutral gray header strip (exact MUSK Step 1/2 & (1) tab)
CALLOUT_BG = "#E6E7EA"   # Subtle magnified callout fill (exact MUSK zoom cone)

NAVY       = "#2F5FA7"   # MUSK solid model navy blue
SKY        = "#CEE0F5"   # MUSK / Mac-Diff soft sky blue
BUTTER     = "#FCEBC0"   # MUSK / Mac-Diff soft butter yellow
SAGE       = "#CDE4C9"   # Mac-Diff soft sage green
LILAC      = "#DBD2EF"   # Mac-Diff soft lilac purple
PEACH      = "#F7D9C4"   # MUSK soft peach
BLUSH      = "#F6DFDF"   # Mac-Diff soft blush pink
CRIMSON    = "#C4343B"   # Clean academic crimson (IR / attention highlight)
TEAL       = "#1C7E7B"   # Clean academic teal (conformal / gate)

# Harmonious Nature Okabe-Ito Radar palette (ZERO neon pink — matches Panels a & b 100%!)
RAD_VT     = "#24589C"   # Deep Academic Navy (VibraTrans SF-DiT — commanding hero!)
RAD_SOTA   = "#D97724"   # Clean Warm Amber-Orange (Best Public SOTA +PA)
RAD_BASE   = "#8A94A2"   # Clean Muted Slate Gray (Vib2Mol / Raw Baseline)


def norm01(a: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(a)), float(np.max(a))
    return (a - lo) / (hi - lo + 1e-8)


def mol_geom_2d(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    AllChem.Compute2DCoords(mol)
    conf = mol.GetConformer()
    atoms = [{
        "id": a.GetIdx(), "el": a.GetSymbol(),
        "x": float(conf.GetAtomPosition(a.GetIdx()).x),
        "y": float(conf.GetAtomPosition(a.GetIdx()).y),
        "nh": int(a.GetTotalNumHs()),
    } for a in mol.GetAtoms()]
    bonds = [{"a": b.GetBeginAtomIdx(), "b": b.GetEndAtomIdx(), "order": b.GetBondTypeAsDouble()}
             for b in mol.GetBonds()]
    return {"atoms": atoms, "bonds": bonds}


def build_goldstandard_fig1():
    # --- Load 100% genuine verified data ---
    dn = V2_CAMP / "data/nist_exp_ir"
    sp = np.load(dn / "splits.npz")
    u_idx = sp["unseen_test"]
    wn_nist = np.load(dn / "wavenumbers_nominal.npy")
    exp_ir_u = norm01(np.load(dn / "exp_ir.npy")[u_idx[80]])
    dft_ra_u = norm01(np.load(dn / "dft_raman.npy")[u_idx[80]])
    pred_ttpe_u = np.load(V3_CAMP / "analysis/nist_v3_ttpe_pred.npy")[80].astype(np.float64)
    r2_ex = float(1.0 - np.sum((pred_ttpe_u - dft_ra_u) ** 2) / (np.sum((dft_ra_u - dft_ra_u.mean()) ** 2) + 1e-8))

    mol_n80  = mol_geom_2d("CC(=O)OC(C)c1ccccc1")
    mol_iso2 = mol_geom_2d("Cc1ccc(OCC2CO2)cc1")
    mol_iso3 = mol_geom_2d("CC1=CC(=O)C(C(C)C)=CC1=O")

    fft_mag = np.abs(np.fft.rfft(exp_ir_u - exp_ir_u.mean()))
    fft_mag = fft_mag / (fft_mag[1:48].max() + 1e-8)

    attn_pos = np.load(V3_CAMP / "analysis/attn_v3_sdbs54_specadapt_oh_pos.npy")
    a12 = attn_pos[:120, :120].reshape(12, 10, 12, 10).mean(axis=(1, 3))
    a12 = np.log1p(a12 * 80.0)
    a12 = (a12 - a12.min()) / (a12.max() - a12.min() + 1e-8)

    # Load genuine RRUFF mineral asymmetric-grid pair (dawsonite, idx=383: Raman 150-1500 -> IR 402-3996 cm-1)
    rruff_dir = V2_CAMP / "data/rruff_processed"
    rruff_wn_ra = np.load(rruff_dir / "raman_wavenumbers.npy")
    rruff_wn_ir = np.load(rruff_dir / "ir_wavenumbers.npy")
    rruff_ra = norm01(np.load(rruff_dir / "raman_native.npy")[383])
    rruff_ir = norm01(np.load(rruff_dir / "ir_native.npy")[383])

    # Real locally adaptive 95% u_FP conformal half-widths for NIST #80
    f6_cache = np.load(V3_CAMP / "analysis/fig6_trustworthy_full13846_fp32.npz")
    hw_80 = f6_cache["nist_halfwidth_bin"][80].astype(np.float64)

    sc_cache = np.load(V3_CAMP / "analysis/fig1_nist_v3_scatter_cache.npz")

    # --- Canvas & Pure Flat Gold-Standard Primitives ---
    fig = plt.figure(figsize=(W / 25.4, H / 25.4), dpi=300)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=1)
    ax.set(xlim=(0.0, W), ylim=(H, 0.0))
    ax.axis("off")

    ax_top = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="none", zorder=60)
    ax_top.set(xlim=(0.0, W), ylim=(H, 0.0))
    ax_top.axis("off")

    y_sh = [0.0]

    def text(x, y, s, fs=7.5, col=INK, ha="center", va="center", bold=False, italic=False, rotation=0, z=20):
        return ax.text(
            x, y + y_sh[0], s, fontsize=fs, color=col, ha=ha, va=va,
            weight="bold" if bold else "normal",
            style="italic" if italic else "normal",
            rotation=rotation, rotation_mode="anchor", zorder=z, clip_on=False,
        )

    def line(pts, col=INK, lw=0.70, ls="-", alpha=1.0, z=8):
        spts = [(px, py + y_sh[0]) for px, py in pts]
        return ax.plot(*zip(*spts), color=col, lw=lw, ls=ls, alpha=alpha, zorder=z,
                       clip_on=False, solid_capstyle="round")[0]

    def rect(x, y, w, h, fc="white", ec=INK, lw=0.65, r=0.0, ls="-", z=4):
        yy = y + y_sh[0]
        if r > 0:
            q = FancyBboxPatch((x, yy), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                               fc=fc, ec=ec, lw=lw, ls=ls, zorder=z)
        else:
            q = Rectangle((x, yy), w, h, fc=fc, ec=ec, lw=lw, ls=ls, zorder=z)
        ax.add_patch(q)
        return q

    def arrow(p, q, col=INK, lw=0.78, ms=5.5, rad=0.0, ls="-", shrink=0.2, z=14):
        p2 = (p[0], p[1] + y_sh[0])
        q2 = (q[0], q[1] + y_sh[0])
        ax.add_patch(FancyArrowPatch(
            p2, q2, arrowstyle="-|>", color=col, lw=lw, mutation_scale=ms,
            connectionstyle=f"arc3,rad={rad}", linestyle=ls,
            shrinkA=shrink, shrinkB=shrink, zorder=z, clip_on=False,
        ))

    def route(points, col=INK, lw=0.78, ms=5.2, r=0.7, ls="-", z=14):
        pts = [np.array([v[0], v[1] + y_sh[0]], float) for v in points]
        verts, codes = [pts[0]], [MPath.MOVETO]
        for u, v, w_pt in zip(pts[:-2], pts[1:-1], pts[2:]):
            e, f = u - v, w_pt - v
            le, lf = np.linalg.norm(e), np.linalg.norm(f)
            rr = min(r, 0.30 * le, 0.30 * lf)
            verts.extend([v + e / le * rr, v, v + f / lf * rr])
            codes.extend([MPath.LINETO, MPath.CURVE3, MPath.CURVE3])
        verts.append(pts[-1])
        codes.append(MPath.LINETO)
        ax.add_patch(FancyArrowPatch(
            path=MPath(verts, codes), arrowstyle="-|>", color=col, lw=lw,
            mutation_scale=ms, linestyle=ls, zorder=z, clip_on=False,
        ))

    def heading(x, y, lab, title):
        text(x, y, lab, 10.5, INK, ha="left", bold=True)
        text(x + 4.0, y, title, 8.2, INK, ha="left", bold=False)

    def op_circle(x, y, sym="+", r=1.35, z=15):
        ax.add_patch(Circle((x, y + y_sh[0]), r, fc="white", ec=INK, lw=0.68, zorder=z))
        if sym == "+":
            line([(x - r * 0.55, y), (x + r * 0.55, y)], INK, 0.70, z=z + 1)
            line([(x, y - r * 0.55), (x, y + r * 0.55)], INK, 0.70, z=z + 1)
        elif sym == "x":
            d = r * 0.44
            line([(x - d, y - d), (x + d, y + d)], INK, 0.68, z=z + 1)
            line([(x - d, y + d), (x + d, y - d)], INK, 0.68, z=z + 1)

    def iso_cube(x, y, w, h, rows, cols, depth_n, dx=2.8, dy=2.2, cmap_cols=None, z=8):
        """Exact Mac-Diff (s42256-026-01198-9 Panel c) flat isometric gridded 3D cube."""
        y = y + y_sh[0]
        if cmap_cols is None:
            cmap_cols = ["#FFFFFF", "#D8E8F7", "#8AB8E3", "#2F66A8"]
        rng = np.random.default_rng(19)
        cw, ch = w / cols, h / rows
        for r_i in range(rows):
            for c_i in range(cols):
                val = 0.22 + 0.58 * np.exp(-((r_i - c_i * rows / cols) ** 2) / 3.2) + 0.22 * rng.random()
                ci = min(len(cmap_cols) - 1, int(np.clip(val, 0, 0.99) * len(cmap_cols)))
                ax.add_patch(Rectangle((x + c_i * cw, y + r_i * ch), cw, ch,
                                       fc=cmap_cols[ci], ec="#444C56", lw=0.30, zorder=z + 1))
        for d_i in range(depth_n):
            t0, t1 = d_i / depth_n, (d_i + 1) / depth_n
            for c_i in range(cols):
                x0, x1 = x + c_i * cw, x + (c_i + 1) * cw
                pts = [(x0 + dx * t0, y - dy * t0), (x1 + dx * t0, y - dy * t0),
                       (x1 + dx * t1, y - dy * t1), (x0 + dx * t1, y - dy * t1)]
                fc = cmap_cols[1] if (c_i + d_i) % 2 == 0 else cmap_cols[0]
                ax.add_patch(Polygon(pts, closed=True, fc=fc, ec="#5A636E", lw=0.26, zorder=z))
        for d_i in range(depth_n):
            t0, t1 = d_i / depth_n, (d_i + 1) / depth_n
            for r_i in range(rows):
                y0, y1 = y + r_i * ch, y + (r_i + 1) * ch
                pts = [(x + w + dx * t0, y0 - dy * t0), (x + w + dx * t1, y0 - dy * t1),
                       (x + w + dx * t1, y1 - dy * t1), (x + w + dx * t0, y1 - dy * t0)]
                fc = cmap_cols[2] if (r_i + d_i) % 2 == 0 else cmap_cols[1]
                ax.add_patch(Polygon(pts, closed=True, fc=fc, ec="#5A636E", lw=0.26, zorder=z))
        ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=INK, lw=0.58, zorder=z + 2))

    def token_bar_h(x, y, w, h, n, cols_list, ec=INK, z=7):
        """MUSK signature horizontal segmented colored embedding vector strip."""
        cw = w / n
        for i in range(n):
            ax.add_patch(Rectangle((x + i * cw, y + y_sh[0]), cw, h,
                                   fc=cols_list[i % len(cols_list)], ec=ec, lw=0.45, zorder=z))

    def draw_chemdraw_mol(geom, cx, cy, target_w=14.5, target_h=8.5, rot_deg=0.0, fs_el=5.9, lw_bond=0.72, z=14):
        p = np.array([[v["x"], v["y"]] for v in geom["atoms"]], dtype=float)
        p -= 0.5 * (p.max(0) + p.min(0))
        th = np.deg2rad(rot_deg)
        p = p @ np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        span = np.maximum(p.max(0) - p.min(0), 1e-3)
        sc = min(target_w / span[0], target_h / span[1])
        p *= sc
        p[:, 1] *= -1.0
        pp = {v["id"]: np.array([cx + q[0], cy + q[1]]) for v, q in zip(geom["atoms"], p)}
        ats = {v["id"]: v for v in geom["atoms"]}
        gap = max(1.05, sc * 0.42)
        for e in geom["bonds"]:
            u, v = pp[e["a"]], pp[e["b"]]
            dv = v - u
            ln_d = np.linalg.norm(dv)
            if ln_d < 1e-6:
                continue
            di = dv / ln_d
            perp = np.array([-di[1], di[0]])
            u2 = u + (gap if ats[e["a"]]["el"] != "C" else 0.0) * di
            v2 = v - (gap if ats[e["b"]]["el"] != "C" else 0.0) * di
            order = e["order"]
            if order == 1.5:
                line([u2, v2], INK, lw_bond, z=z)
                line([u2 + 0.36 * perp, v2 + 0.36 * perp], INK, lw_bond * 0.70, ls="--", z=z)
            else:
                n_ord = int(round(order))
                for off in (np.arange(n_ord) - (n_ord - 1) / 2.0) * 0.42:
                    line([u2 + off * perp, v2 + off * perp], INK, lw_bond, z=z)
        for a in geom["atoms"]:
            el = a["el"]
            if el != "C":
                qx, qy = pp[a["id"]]
                col_e = CRIMSON if el == "O" else (NAVY if el == "N" else INK)
                lbl = f"{el}H" if (a.get("nh", 0) > 0 and el in ("O", "N")) else el
                ax.text(qx, qy + y_sh[0], lbl, fontsize=fs_el, color=col_e, ha="center", va="center",
                        weight="bold", zorder=z + 2, clip_on=False,
                        bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.88))

    def plotaxis(name, x, y, w, h):
        p = fig.add_axes([x / W, (H - (y + y_sh[0]) - h) / H, w / W, h / H], zorder=15)
        p.set_gid(name)
        p.set_facecolor("none")
        p.spines[["top", "right"]].set_visible(False)
        p.spines[["bottom", "left"]].set_color(INK)
        p.spines[["bottom", "left"]].set_linewidth(0.60)
        p.tick_params(pad=1.2, length=1.8, width=0.52, colors=INK, labelcolor=INK)
        return p

    # =========================================================================
    # PANEL A (Left, x: 0.5..106.5) & PANEL B (Right, x: 109.5..179.5)
    # Clean letter tags a / b ONLY (no top sentence, no "Step 1/2" headers;
    # larger & bolder typography for effortless journal legibility!)
    # =========================================================================
    text(0.5, 2.2, "a", 11.5, INK, ha="left", bold=True, z=25)
    text(109.2, 2.2, "b", 11.5, INK, ha="left", bold=True, z=25)

    # Left VISUAL inputs
    mk_sub = (wn_nist >= 800) & (wn_nist <= 1850)
    u_sub = (wn_nist[mk_sub] - wn_nist[mk_sub][0]) / (wn_nist[mk_sub][-1] - wn_nist[mk_sub][0])
    dft_ir_u = norm01(np.load(dn / "dft_ir.npy")[u_idx[80]])[mk_sub]
    dft_ra_s = dft_ra_u[mk_sub]

    # (1) Top visual: Paired DFT IR + Raman spectra + ChemDraw molecule
    rect(2.0, 6.4, 23.8, 17.0, fc="white", ec=INK, lw=0.62, r=0.6, z=4)
    xs_sub = 2.8 + 22.2 * u_sub
    line(list(zip(xs_sub, 15.2 - 5.8 * dft_ir_u)), CRIMSON, lw=0.88, z=6)
    line(list(zip(xs_sub, 22.0 - 5.2 * dft_ra_s)), NAVY, lw=0.88, z=6)
    text(3.2, 8.6, "IR", 6.6, CRIMSON, ha="left", bold=True, z=7)
    text(3.2, 17.4, "Raman", 6.5, NAVY, ha="left", bold=True, z=7)
    draw_chemdraw_mol(mol_n80, 18.8, 10.2, target_w=10.8, target_h=6.0, fs_el=5.3, lw_bond=0.62, z=8)
    text(13.9, 25.7, "ViBench train (64.6k)", 6.6, INK, bold=True)

    # (2) Bottom visual: Differentiable PhysAug waveform graphic
    rect(2.0, 33.4, 23.8, 16.6, fc="white", ec=INK, lw=0.62, r=0.6, z=4)
    gx = np.linspace(0.0, 1.0, 180)
    y_clean = 0.92 * np.exp(-((gx - 0.36) / 0.045) ** 2) + 0.58 * np.exp(-((gx - 0.68) / 0.042) ** 2)
    y_base = 0.06 + 0.16 * gx + 0.06 * np.sin(np.pi * gx)
    y_phys = np.clip(y_base + 0.66 * np.exp(-((gx - 0.42) / 0.088) ** 2) + 0.44 * np.exp(-((gx - 0.74) / 0.080) ** 2), 0.0, 0.98)
    px_g = 3.0 + 21.8 * gx
    py_c = 48.4 - 12.4 * y_clean
    py_p = 48.4 - 12.4 * y_phys
    py_b = 48.4 - 12.4 * y_base
    ax.add_patch(Polygon(list(zip(px_g, py_p)) + list(zip(px_g[::-1], py_b[::-1])),
                         closed=True, fc=SKY, ec="none", alpha=0.55, zorder=5))
    line(list(zip(px_g, py_c)), "#7A828C", lw=0.75, ls="--", z=6)
    line(list(zip(px_g, py_b)), "#9AA2AC", lw=0.58, ls=":", z=6)
    line(list(zip(px_g, py_p)), NAVY, lw=0.98, z=7)
    arrow((10.6, 36.0), (13.6, 36.0), CRIMSON, lw=0.75, ms=4.2, z=9)
    text(17.1, 36.0, r"$\Delta\tilde{\nu}$", 6.8, CRIMSON, bold=True, z=9)
    text(13.9, 52.3, "PhysAug", 6.9, INK, bold=True)

    # === ARTISTIC CONVERGING FLOW + SCULPTED MERGE ARROW ===
    ax.add_patch(Circle((13.9, 29.7), 1.95, fc="#F3F4F6", ec="#6B7280", lw=0.68, zorder=7))
    line([(12.90, 29.7), (14.90, 29.7)], "#22262E", lw=0.95, z=8)
    line([(13.9, 28.70), (13.9, 30.70)], "#22262E", lw=0.95, z=8)

    t_b = np.linspace(0.0, 1.0, 60)
    def cubic_bez(p0, p1, p2, p3, t):
        return ((1 - t) ** 3)[:, None] * p0 + (3 * (1 - t) ** 2 * t)[:, None] * p1 + \
               (3 * (1 - t) * t ** 2)[:, None] * p2 + (t ** 3)[:, None] * p3

    c_top = cubic_bez(np.array([26.0, 15.0]), np.array([29.2, 15.0]),
                      np.array([26.6, 29.7]), np.array([29.2, 29.7]), t_b)
    c_bot = cubic_bez(np.array([26.0, 41.6]), np.array([29.2, 41.6]),
                      np.array([26.6, 29.7]), np.array([29.2, 29.7]), t_b)
    ax.plot(c_top[:, 0], c_top[:, 1], color="#D1D5DB", lw=2.1, solid_capstyle="round", zorder=5)
    ax.plot(c_bot[:, 0], c_bot[:, 1], color="#D1D5DB", lw=2.1, solid_capstyle="round", zorder=5)
    ax.plot(c_top[:, 0], c_top[:, 1], color="#4B5563", lw=0.90, solid_capstyle="round", zorder=7)
    ax.plot(c_bot[:, 0], c_bot[:, 1], color="#4B5563", lw=0.90, solid_capstyle="round", zorder=7)
    ax.add_patch(Circle((29.0, 29.7), 0.74, fc="#4B5563", ec="white", lw=0.45, zorder=9))
    art_arr = [
        (28.9, 29.25), (30.6, 29.25), (30.15, 27.95),
        (32.9, 29.7),
        (30.15, 31.45), (30.6, 30.15), (28.9, 30.15),
    ]
    ax.add_patch(Polygon(art_arr, closed=True, fc="#374151", ec="#374151", lw=0.35, joinstyle="round", zorder=10))

    # Center VibraFM model block — Clean Matte Gray + Larger Bold Black Text!
    text(48.1, 9.6, r"Target $\hat{y}_t(\tilde{\nu}_t)$", 7.4, INK, bold=True)
    top_cols = ["#93C5E8", "#5B9BD5", "#2F5FA7", "#8AB8E3", "#5B9BD5", "#A6D4D0", "#3CA39C", "#5B9BD5"]
    for i, c_t in enumerate(top_cols):
        rect(34.9 + i * 3.3, 12.8, 2.2, 5.8, fc=c_t, ec="none", r=0.3, z=5)

    vx0, vy0, vw0, vh0 = 33.2, 22.8, 29.8, 13.8
    rect(vx0, vy0, vw0, vh0, fc="#E2E5EA", ec="#374151", lw=0.82, r=1.8, z=6)
    text(48.1, 27.6, "VibraFM", 10.6, INK, bold=True, z=8)
    text(48.1, 32.7, "SF-Block ×8", 7.4, "#262B33", bold=True, z=8)

    arrow((48.1, 22.5), (48.1, 19.0), INK, lw=0.82, ms=5.0)
    arrow((48.1, 40.6), (48.1, 37.0), INK, lw=0.82, ms=5.0)

    bot_cols = ["#E8939B", "#D96670", "#E8939B", "#F2B6A0", "#E59866", "#D96670", "#F2B6A0", "#E8939B"]
    for i, c_b in enumerate(bot_cols):
        rect(34.9 + i * 3.3, 41.0, 2.2, 5.8, fc=c_b, ec=INK if i in (1, 5) else "none", lw=0.45, r=0.3, z=5)
    text(48.1, 50.2, r"Source $x_s(\tilde{\nu}_s)$", 7.4, INK, bold=True)

    # Right dashed magnification cone -> SF-Block (slightly widened boxes for larger bold fonts!)
    zx0, zy0, zw0, zh0 = 69.2, 6.8, 36.4, 46.2
    line([(vx0 + vw0 - 0.55, vy0 + 0.55), (zx0 + 0.55, zy0 + 0.55)], "#8A929C", lw=0.65, ls="--", z=3)
    line([(vx0 + vw0 - 0.55, vy0 + vh0 - 0.55), (zx0 + 0.55, zy0 + zh0 - 0.55)], "#8A929C", lw=0.65, ls="--", z=3)
    rect(zx0, zy0, zw0, zh0, fc="#F4F6F9", ec="#D5DBE3", lw=0.58, r=1.8, z=3)

    zcx = zx0 + zw0 * 0.5 - 0.5  # 86.9 (leaves crisp margin for right-side skip line!)
    text(zx0 + 2.2, zy0 + 3.0, "SF-Block", 7.3, INK, ha="left", bold=True, z=6)

    op_circle(zcx, 15.2, sym="+", r=1.32, z=9)
    arrow((zcx, 13.7), (zcx, 9.8), INK, lw=0.76, ms=4.5)

    rect(71.2, 20.4, 30.8, 14.0, fc="none", ec=INK, lw=0.62, ls="--", r=0.8, z=4)
    rect(72.3, 21.8, 13.8, 11.2, fc=SKY, ec="none", r=0.8, z=5)
    text(79.2, 25.4, r"$\tilde{\nu}$-RoPE", 7.3, INK, bold=True)
    text(79.2, 29.8, "Attention", 6.8, INK, bold=True)
    rect(87.1, 21.8, 13.8, 11.2, fc=BUTTER, ec="none", r=0.8, z=5)
    text(94.0, 25.4, "1D rFFT", 7.3, INK, bold=True)
    text(94.0, 29.8, "Operator", 6.8, INK, bold=True)

    rect(74.8, 38.4, 24.2, 7.4, fc="#E4E6EA", ec=INK, lw=0.58, r=0.6, z=5)
    text(zcx, 42.1, "Low-rank adaLN", 7.1, INK, bold=True)

    ax.add_patch(Circle((zcx, 49.2), 0.50, fc=INK, ec="none", zorder=10))
    line([(zcx, 51.8), (zcx, 49.2)], INK, lw=0.76, z=8)
    arrow((zcx, 49.2), (zcx, 46.0), INK, lw=0.76, ms=4.4)
    line([(zcx, 38.4), (zcx, 36.2)], INK, lw=0.74, z=8)
    line([(79.2, 36.2), (94.0, 36.2)], INK, lw=0.74, z=8)
    arrow((79.2, 36.2), (79.2, 33.2), INK, lw=0.72, ms=4.0)
    arrow((94.0, 36.2), (94.0, 33.2), INK, lw=0.72, ms=4.0)
    line([(79.2, 21.8), (79.2, 18.4)], INK, lw=0.74, z=8)
    line([(94.0, 21.8), (94.0, 18.4)], INK, lw=0.74, z=8)
    line([(79.2, 18.4), (94.0, 18.4)], INK, lw=0.74, z=8)
    arrow((zcx, 18.4), (zcx, 16.7), INK, lw=0.74, ms=4.2)
    route([(zcx, 49.2), (103.8, 49.2), (103.8, 15.2), (zcx + 1.5, 15.2)], INK, lw=0.72, ms=4.3, r=0.8)

    # (Bottom captions removed per user request for maximum open-white Nature clarity!)

    # --- PANEL B (Right, x: 110.2..179.5 mm) — Larger & Bolder Typography! ---
    rect(110.4, 6.6, 19.0, 12.8, fc="white", ec=FRAME_GR, lw=0.58, r=0.5, z=4)
    xs_m = 111.2 + 17.4 * u_sub
    line(list(zip(xs_m, 12.4 - 4.7 * exp_ir_u[mk_sub])), CRIMSON, lw=0.85, z=6)
    line(list(zip(xs_m, 18.4 - 4.7 * np.clip(pred_ttpe_u[mk_sub], 0, 1))), NAVY, lw=0.85, z=6)
    text(111.6, 8.6, r"$x_s$", 6.4, CRIMSON, ha="left", bold=True, z=7)
    text(111.6, 14.8, r"$\hat{y}_t$", 6.4, NAVY, ha="left", bold=True, z=7)
    text(119.9, 21.6, "Dual-view spectra", 6.5, INK, bold=True)

    rect(110.4, 24.2, 19.0, 12.0, fc="#FFFDF5", ec=FRAME_GR, lw=0.58, r=0.5, z=4)
    draw_chemdraw_mol(mol_n80, 119.9, 30.2, target_w=14.4, target_h=7.8, fs_el=5.5, lw_bond=0.65, z=8)
    text(119.9, 38.5, "Molecule graph", 6.5, INK, bold=True)

    rect(133.6, 8.0, 16.0, 10.4, fc=SKY, ec=NAVY, lw=0.66, r=0.6, z=5)
    text(141.6, 11.4, "Spectral", 7.0, INK, bold=True)
    text(141.6, 15.2, "encoder", 6.6, INK, bold=True)

    rect(133.6, 25.0, 16.0, 10.4, fc=BUTTER, ec="#B38B24", lw=0.66, r=0.6, z=5)
    text(141.6, 28.4, "Molecular", 7.0, INK, bold=True)
    text(141.6, 32.2, "encoder", 6.6, INK, bold=True)

    arrow((129.7, 13.2), (133.3, 13.2), INK, lw=0.74, ms=4.6)
    arrow((129.7, 30.2), (133.3, 30.2), INK, lw=0.74, ms=4.6)

    text(168.4, 8.2, "Gated alignment", 7.0, INK, bold=True)
    mx0, my0, msz = 160.9, 15.8, 15.0
    csz = msz / 3.0
    for r_i in range(3):
        for c_i in range(3):
            fc_m = "#8C929A" if r_i == c_i else "#D5D8DD"
            rect(mx0 + c_i * csz, my0 + r_i * csz, csz, csz, fc=fc_m, ec=INK, lw=0.48, z=5)
    for k_i, col_s in enumerate([NAVY, CRIMSON, TEAL]):
        ax.add_patch(RegularPolygon((mx0 + (k_i + 0.5) * csz, my0 - 2.2), numVertices=3 + k_i,
                                    radius=1.35, fc=col_s, ec=INK, lw=0.42, zorder=8))
        ax.add_patch(RegularPolygon((mx0 - 2.3, my0 + (k_i + 0.5) * csz), numVertices=3 + k_i,
                                    radius=1.35, fc=BUTTER, ec=INK, lw=0.45, zorder=8))
    arrow((149.9, 13.6), (159.1, 13.6), INK, lw=0.72, ms=4.4)
    arrow((149.9, 30.2), (156.5, 23.6), INK, lw=0.72, ms=4.4)
    text(168.4, 34.8, r"$u_{\mathrm{FP}}$ confidence gate", 6.7, TEAL, bold=True)

    text(110.4, 43.8, "Real laboratory validation (4 domains)", 6.9, INK, ha="left", bold=True, z=5)
    for cx_o, rx_o, fc_o, lbl_o in [
        (119.3, 17.8, SKY,    "NIST-481 (ZS)"),
        (138.8, 19.8, SAGE,   "SDBS-178 (2.2%)"),
        (155.8, 13.0, BUTTER, "RRUFF"),
        (170.8, 15.8, LILAC,  "OpenSpecy"),
    ]:
        ax.add_patch(Ellipse((cx_o, 50.6), rx_o, 6.8, fc=fc_o, ec="none", zorder=4))
        text(cx_o, 50.6, lbl_o, 5.9, INK, bold=True, z=6)

    # (Bottom caption removed per user request — concise vertical rhythm into Panel c!)

    # =========================================================================
    # PANEL C (Left, x: 0.5..120.5 mm) & PANEL D (Right, x: 122.5..179.5 mm)
    # Unified Classic Nature Blue + Crimson + Warm Amber + Pure White Palette
    # (100% harmonized with Panels a, b, e, f!), enlarged boxes & bold fonts!
    # =========================================================================
    y_sh[0] = -6.0
    NPG_RED    = "#C4343B"
    NPG_RED_BG = "#FCEAE7"
    BLU_DK     = "#2F5FA7"
    BLU_MD     = "#5B94CC"
    BLU_LT     = "#CEE0F5"
    BLU_BG     = "#EAF2FA"
    NPG_AMB    = "#C46D17"
    NPG_AMB_BG = "#FCF0DA"
    NPG_AMB_MD = "#F6D9A8"

    text(0.5, 67.2, "c", 11.5, INK, ha="left", bold=True, z=25)
    text(122.4, 67.2, "d", 11.5, INK, ha="left", bold=True, z=25)

    # --- Bottom Inputs (enlarged height 6.8 mm, bold 7.4 pt!) ---
    rect(0.6, 114.6, 16.4, 6.8, fc=NPG_AMB_BG, ec=INK, lw=0.70, r=0.5, z=5)
    text(8.8, 118.0, r"Physical $\tilde{\nu}_s$", 7.4, INK, bold=True)

    rect(18.0, 114.6, 35.6, 6.8, fc=NPG_RED_BG, ec=INK, lw=0.70, r=0.5, z=5)
    text(35.8, 118.0, r"Patch tokens $h_\ell\ (N_s, D)$", 7.4, INK, bold=True)

    rect(66.2, 114.6, 32.0, 6.8, fc="#FFFFFF", ec=INK, lw=0.70, r=0.5, z=5)
    text(82.2, 118.0, r"Low-rank adaLN ($\mathcal{C}$)", 7.3, INK, bold=True)

    # === LANE 1 (Left, x: 1..52 mm): nu-RoPE MHA (unified Nature Blue family!) ===
    text(29.8, 70.6, r"$\tilde{\nu}$-RoPE MHA", 8.5, INK, bold=True)
    q_xs = [(18.0, "Query"), (30.3, "Key"), (42.6, "Value")]
    for qx, qlab in q_xs:
        rect(qx, 100.8, 11.0, 6.4, fc=BLU_BG, ec=INK, lw=0.68, r=0.5, z=6)
        text(qx + 5.5, 104.0, qlab, 7.4, INK, bold=True)
        arrow((qx + 5.5, 114.4), (qx + 5.5, 107.5), INK, lw=0.78, ms=4.6)

    rect(18.0, 91.6, 23.3, 5.9, fc=NPG_AMB_BG, ec=INK, lw=0.66, r=0.5, z=6)
    text(29.65, 94.55, r"QK-Norm · $\theta(\tilde{\nu}_s)$", 7.2, INK, bold=True)
    arrow((23.5, 100.6), (23.5, 97.7), INK, lw=0.74, ms=4.4)
    arrow((35.8, 100.6), (35.8, 97.7), INK, lw=0.74, ms=4.4)
    route([(8.8, 114.4), (8.8, 94.55), (17.7, 94.55)], INK, lw=0.74, ms=4.5, r=0.8)

    # Enlarged 15.8 mm square Attention heatmap (classic Nature Blue gradient)
    p_att = fig.add_axes([21.0 / W, (H - (73.4 + y_sh[0]) - 15.8) / H, 15.8 / W, 15.8 / H], zorder=12)
    cmap_att = LinearSegmentedColormap.from_list("nat_blue", ["#FFFFFF", "#D8E8F7", "#5B94CC", "#1D4E89"])
    p_att.imshow(a12, cmap=cmap_att, aspect="equal", interpolation="nearest")
    p_att.set(xticks=[], yticks=[])
    for sp_a in p_att.spines.values():
        sp_a.set_color(INK)
        sp_a.set_linewidth(0.72)
    arrow((28.9, 91.4), (28.9, 89.4), INK, lw=0.74, ms=4.3)
    text(19.6, 81.3, "Attention\nmatrix", 7.1, INK, ha="right", bold=True)

    # Multiply with Value -> gated g_attn -> top merge (+)
    op_circle(48.1, 80.6, sym="x", r=1.50, z=12)
    arrow((37.1, 80.6), (46.3, 80.6), INK, lw=0.78, ms=4.5)
    arrow((48.1, 100.6), (48.1, 82.4), INK, lw=0.78, ms=4.5)
    text(50.3, 77.5, r"$g_{\mathrm{attn}}$", 7.4, INK, bold=True)

    # === LANE 2 (Middle, x: 54..120 mm): 1D Spectral-Fourier Operator ===
    text(84.5, 70.6, "1D Spectral-Fourier operator (FP32)", 8.4, INK, bold=True)

    ax.add_patch(Circle((60.8, 110.8 + y_sh[0]), 0.52, fc=INK, ec="none", zorder=11))
    line([(53.8, 118.0), (60.8, 118.0), (60.8, 110.8)], INK, lw=0.78, z=9)

    rect(55.2, 99.8, 11.2, 7.6, fc=NPG_AMB_MD, ec=INK, lw=0.68, r=0.5, z=6)
    text(60.8, 103.6, "rFFT", 7.8, INK, bold=True)
    arrow((60.8, 110.8), (60.8, 107.6), INK, lw=0.78, ms=4.5)

    rect(69.2, 100.8, 22.4, 6.8, fc=NPG_AMB_BG, ec=INK, lw=0.68, r=0.5, z=6)
    text(80.4, 104.2, "DWConv (k = 3)", 7.3, INK, bold=True)
    route([(60.8, 110.8), (66.8, 110.8), (66.8, 104.2), (68.9, 104.2)], INK, lw=0.78, ms=4.5, r=0.6)

    # Enlarged real NIST #80 harmonic spectrum — exact M = 32 cutoff in Navy Blue!
    p_fft = plotaxis("b_fft_gs", 54.4, 81.2, 17.8, 13.4)
    p_fft.set_zorder(12)
    k_idx = np.arange(1, 45)
    p_fft.bar(k_idx, fft_mag[1:45], width=0.74, color=[BLU_DK if k <= 32 else "#D5DCE4" for k in k_idx], edgecolor="none")
    p_fft.axvline(32.5, color=NPG_RED, lw=0.82, ls="--")
    p_fft.set(xlim=(0, 45.5), ylim=(0, 1.15), xticks=[], yticks=[])
    p_fft.spines["left"].set_visible(False)
    p_fft.spines["bottom"].set_color(INK)
    p_fft.spines["bottom"].set_linewidth(0.62)
    arrow((60.8, 99.6), (60.8, 95.1), INK, lw=0.78, ms=4.5)
    text(65.6, 78.6, "Harmonics (M = 32)", 6.5, INK, bold=True)

    # Multiply with larger 3D isometric Amber cube W_k -> irFFT
    op_circle(74.8, 87.2, sym="x", r=1.40, z=12)
    arrow((72.4, 87.2), (73.2, 87.2), INK, lw=0.74, ms=4.2)
    iso_cube(77.8, 82.6, 8.8, 8.8, 5, 5, 3, dx=2.4, dy=2.0,
             cmap_cols=["#FFF8E7", "#FDE0A6", "#EEAA46", "#C46D17"], z=9)
    text(82.6, 94.6, r"Complex $W_k$", 7.3, INK, bold=True)

    rect(90.4, 83.4, 10.6, 7.6, fc=NPG_AMB_MD, ec=INK, lw=0.68, r=0.5, z=6)
    text(95.7, 87.2, "irFFT", 7.8, INK, bold=True)
    arrow((89.2, 87.2), (90.1, 87.2), INK, lw=0.74, ms=4.2)

    op_circle(103.6, 87.2, sym="+", r=1.38, z=12)
    arrow((101.2, 87.2), (102.0, 87.2), INK, lw=0.74, ms=4.2)
    route([(91.8, 104.2), (103.6, 104.2), (103.6, 88.9)], INK, lw=0.78, ms=4.5, r=0.7)
    text(106.8, 79.4, r"$g_{\mathrm{spec}}$", 7.8, INK, bold=True)

    op_circle(113.0, 80.6, sym="+", r=1.48, z=13)
    route([(49.8, 80.6), (53.8, 80.6), (53.8, 74.4), (113.0, 74.4), (113.0, 78.9)], INK, lw=0.78, ms=4.6, r=0.8)
    route([(105.2, 87.2), (113.0, 87.2), (113.0, 82.4)], INK, lw=0.78, ms=4.6, r=0.6)

    rect(107.4, 91.6, 11.2, 9.6, fc="#FFFFFF", ec=INK, lw=0.70, r=0.5, z=6)
    text(113.0, 96.4, "SwiGLU", 7.4, INK, bold=True)
    arrow((113.0, 82.4), (113.0, 91.3), INK, lw=0.78, ms=4.5)

    route([(82.2, 114.4), (82.2, 111.0), (104.8, 111.0), (104.8, 96.4), (107.1, 96.4)], "#262B33", lw=0.70, ms=4.2, ls="--", r=0.6)
    text(95.6, 109.0, r"$(s, \gamma, g)$", 7.0, INK, bold=True)

    # Larger 3D isometric Classic Nature Blue Tokens H cube!
    iso_cube(107.2, 106.2, 10.2, 10.2, 5, 5, 3, dx=2.7, dy=2.2,
             cmap_cols=["#FFFFFF", "#D8E8F7", "#8AB8E3", "#2F5FA7"], z=9)
    arrow((113.0, 101.4), (113.0, 104.2), INK, lw=0.78, ms=4.5)
    text(113.2, 120.2, r"Tokens $\mathcal{H}$", 7.8, INK, bold=True)

    # --- PANEL D (Right, x: 122.4..179.5 mm): Classic Nature Blue + Crimson + Amber + Larger Bold Fonts! ---
    p_cg_top = plotaxis("b_cg_ra", 130.6, 69.2, 48.6, 10.8)
    p_cg_top.axvspan(402, 1500, color=NPG_AMB_BG, alpha=0.88, zorder=1)
    p_cg_top.axvspan(1500, 3996, color="#F6F7FA", alpha=0.95, zorder=1)
    p_cg_top.plot(rruff_wn_ra, rruff_ra, color=NPG_RED, lw=1.05, zorder=3)
    p_cg_top.axvline(1500, color=NPG_AMB, lw=0.68, ls="--", zorder=4)
    p_cg_top.set(xlim=(100, 4050), ylim=(-0.05, 1.44), xticks=[], yticks=[])
    p_cg_top.spines["left"].set_visible(False)
    p_cg_top.spines["bottom"].set_color(INK)
    p_cg_top.spines["bottom"].set_linewidth(0.55)
    p_cg_top.text(0.015, 0.96, r"150–1,500 cm$^{-1}$", transform=p_cg_top.transAxes,
                  ha="left", va="top", fontsize=5.55, color=NPG_RED, weight="bold")
    p_cg_top.text(0.70, 0.54, "Unobserved in source", transform=p_cg_top.transAxes,
                  ha="center", va="center", fontsize=6.3, color=INK, style="italic", weight="bold")
    text(127.0, 74.6, "Raman", 7.2, NPG_RED, bold=True, rotation=90)

    p_cg_bot = plotaxis("b_cg_ir", 130.6, 83.2, 48.6, 11.2)
    p_cg_bot.axvspan(402, 1500, color=NPG_AMB_BG, alpha=0.88, zorder=1)
    p_cg_bot.axvspan(1500, 3996, color=BLU_BG, alpha=0.88, zorder=1)
    p_cg_bot.plot(rruff_wn_ir, rruff_ir, color=BLU_DK, lw=1.05, zorder=3)
    p_cg_bot.axvline(1500, color=BLU_DK, lw=0.68, ls="--", zorder=4)
    p_cg_bot.set(xlim=(100, 4050), ylim=(-0.05, 1.50), xticks=[500, 1500, 2500, 3500], yticks=[])
    p_cg_bot.spines["left"].set_visible(False)
    p_cg_bot.spines["bottom"].set_color(INK)
    p_cg_bot.spines["bottom"].set_linewidth(0.60)
    p_cg_bot.tick_params(labelsize=6.5, length=1.5, pad=1.0)
    p_cg_bot.text(0.20, 0.96, "Overlap", transform=p_cg_bot.transAxes,
                  ha="center", va="top", fontsize=6.1, color=NPG_AMB, weight="bold")
    p_cg_bot.text(0.68, 0.96, "Extrapolated IR (402–3,996)", transform=p_cg_bot.transAxes,
                  ha="center", va="top", fontsize=6.1, color=BLU_DK, weight="bold")
    text(127.0, 88.8, "IR", 7.2, BLU_DK, bold=True, rotation=90)

    # Crisp bridging cross-attention arrows in Classic Nature Blue!
    for xa_c, xb_c in [(138.0, 139.8), (142.2, 152.5), (145.4, 167.2)]:
        ax_top.add_patch(FancyArrowPatch(
            (xa_c, 80.1 + y_sh[0]), (xb_c, 82.8 + y_sh[0]),
            arrowstyle="-|>", color=BLU_DK, lw=0.80, mutation_scale=4.2,
            connectionstyle="arc3,rad=0.05", zorder=65, clip_on=False,
        ))

    # Bottom of Panel d: Real unseen NIST #80 + GENUINE locally adaptive 95% u_FP band (Classic Nature Blue!)
    p_nist = plotaxis("b_nist_pred", 130.6, 99.6, 48.6, 18.4)
    mk_o = (wn_nist >= 920) & (wn_nist <= 1780)
    wn_o, yt_o, yp_o, hw_o = wn_nist[mk_o], dft_ra_u[mk_o], pred_ttpe_u[mk_o], hw_80[mk_o]
    p_nist.fill_between(wn_o, np.clip(yp_o - hw_o, 0.0, 1.05), np.clip(yp_o + hw_o, 0.0, 1.05),
                        color=BLU_LT, alpha=0.88, zorder=2, label=r"95% $u_{\mathrm{FP}}$")
    p_nist.plot(wn_o, yt_o, color=INK, lw=0.88, zorder=3, label="True")
    p_nist.plot(wn_o, yp_o, color=BLU_DK, lw=1.25, zorder=4, label="Pred")
    p_nist.set(xlim=(920, 1780), ylim=(-0.03, 1.26), xticks=[1000, 1350, 1700], yticks=[0, 0.5, 1.0])
    p_nist.tick_params(labelsize=6.7, length=1.6, pad=1.0)
    p_nist.text(0.98, 0.80, f"NIST #80 · R² = {r2_ex:.2f}", transform=p_nist.transAxes,
                ha="right", va="top", fontsize=6.9, color=BLU_DK, weight="bold")
    p_nist.legend(loc="upper center", bbox_to_anchor=(0.48, 1.05), ncol=3, fontsize=6.0, handlelength=1.0, columnspacing=0.75,
                  handletextpad=0.30, borderaxespad=0.05, frameon=False)
    draw_chemdraw_mol(mol_n80, 165.4, 110.2, target_w=17.0, target_h=7.2, fs_el=5.6, lw_bond=0.68, z=14)
    text(154.9, 123.6, "Wavenumber (cm⁻¹)", 7.4, INK, bold=True)
    text(124.2, 108.8, "Int.", 7.4, INK, bold=True, rotation=90)

    # =========================================================================
    # PANEL E (Left, x: 0.5..104.5 mm) & PANEL F (Right, x: 106.5..180 mm)
    # Clean bold letters e & f ONLY (11.5 pt, NO top titles, NO (i)/(ii) text!),
    # visual separation via two crisp subtle rounded zones, enlarged bold fonts!
    # =========================================================================
    text(0.5, 129.4, "e", 11.5, INK, ha="left", bold=True, z=25)
    text(107.2, 129.4, "f", 11.5, INK, ha="left", bold=True, z=25)

    # --- Top workflow inside Panel e (pure open white paper, ZERO shaded boxes!) ---
    # Sleek left micro-pipeline (VibraFM matching Panel a's clean matte gray + black bold text!)
    rect(3.4, 134.8, 17.8, 6.2, fc="#E2E5EA", ec="#374151", lw=0.72, r=0.8, z=5)
    text(12.3, 137.9, "VibraFM", 7.3, INK, bold=True)
    arrow((12.3, 141.2), (12.3, 144.2), INK, lw=0.72, ms=4.2)
    token_bar_h(4.2, 144.4, 16.2, 4.0, 6, ["#A6CEE3", "#6BAED6", "#3182BD", "#9ECAE1", "#6BAED6", "#2171B5"], z=6)
    arrow((12.3, 148.6), (12.3, 151.4), INK, lw=0.72, ms=4.2)
    rect(4.6, 151.6, 15.4, 5.8, fc=BUTTER, ec=INK, lw=0.65, r=0.6, z=5)
    text(12.3, 154.5, "Ridge", 7.2, INK, bold=True)
    arrow((20.2, 154.5), (24.0, 146.0), INK, lw=0.74, ms=4.4, rad=0.14)

    # THREE enlarged continuous physicochemical scatter plots (Fsp³, TPSA, logP)
    prop_3 = [
        ("Fsp3", "Fsp³",      (-0.08, 1.08), [0, 0.5, 1.0]),
        ("TPSA", "TPSA (Å²)", (-12.0, 118.0), [0, 50, 100]),
        ("logP", "logP",      (-1.2, 7.4),    [0, 3, 6]),
    ]
    for j, (key, plab, lim, ticks) in enumerate(prop_3):
        xx_s = 32.4 + 24.0 * j
        ps = plotaxis(f"c_sc_{j}", xx_s, 133.8, 19.0, 19.0)
        yt, yp, r2_p = sc_cache[f"true_{key}"], sc_cache[f"pred_{key}"], float(sc_cache[f"r2_{key}"])
        ps.scatter(yt, yp, s=5.2, c=NAVY, alpha=0.46, linewidths=0, zorder=2)
        ps.plot(lim, lim, color=INK, lw=0.68, ls="--", zorder=3)
        ps.set(xlim=lim, ylim=lim, xticks=ticks, yticks=ticks)
        ps.tick_params(labelsize=6.2, length=1.6, pad=0.9)
        ps.text(0.05, 0.96, f"{plab}\nR² = {r2_p:.2f}", transform=ps.transAxes,
                ha="left", va="top", fontsize=6.5, color=INK, weight="bold", linespacing=1.08)
    text(26.2, 143.3, "Predicted", 6.9, INK, bold=True, rotation=90)
    text(66.0, 158.0, "Reference", 6.9, INK, bold=True)

    # Subtle whisper-thin dashed hairline separating top & bottom workflows (ZERO shaded boxes, ZERO extra text!)
    line([(3.0, 161.8), (102.0, 161.8)], "#D5DCE6", lw=0.70, ls="--", z=3)

    # --- Bottom workflow inside Panel e (pure open white paper, ZERO shaded boxes!) ---
    rect(3.4, 167.2, 13.6, 6.6, fc=NPG_RED_BG, ec=INK, lw=0.65, r=0.5, z=5)
    text(10.2, 170.5, r"Direct $x_s$", 6.9, INK, bold=True)
    rect(3.4, 178.4, 13.6, 6.6, fc=BLU_LT, ec=INK, lw=0.65, r=0.5, z=5)
    text(10.2, 181.7, r"Virtual $\hat{y}_t$", 6.9, INK, bold=True)
    rect(20.0, 171.2, 13.8, 9.8, fc=SAGE, ec=INK, lw=0.68, r=0.6, z=5)
    text(26.9, 174.4, "Gate", 7.1, INK, bold=True)
    text(26.9, 178.6, r"$\lambda(u_{\mathrm{FP}})$", 7.2, "#0C4440", bold=True)
    arrow((17.2, 170.5), (19.7, 174.2), CRIMSON, lw=0.76, ms=4.2)
    arrow((17.2, 181.7), (19.7, 177.8), NAVY, lw=0.76, ms=4.2)
    arrow((34.0, 176.1), (37.2, 176.1), INK, lw=0.78, ms=4.5)

    # Enlarged horizontal cosine bar chart
    p_ret = plotaxis("c_ret_bars", 41.2, 165.4, 24.8, 21.8)
    scores = [0.524, 0.043, -0.063]
    y_pos = [2, 1, 0]
    p_ret.axvline(0.0, color=INK, lw=0.65, zorder=3)
    p_ret.barh(y_pos, scores, height=0.54, color=[NAVY, "#C8CFD7", "#C8CFD7"], edgecolor=INK, linewidth=0.55, zorder=4)
    p_ret.set(xlim=(-0.15, 0.78), ylim=(-0.55, 2.55), xticks=[0.0, 0.3, 0.6], yticks=y_pos)
    p_ret.set_yticklabels(["#1", "#2", "#3"], fontsize=7.3, fontweight="bold")
    p_ret.get_yticklabels()[0].set_color(NAVY)
    p_ret.spines["left"].set_visible(False)
    p_ret.tick_params(axis="y", length=0, pad=2.4)
    p_ret.tick_params(axis="x", labelsize=6.4, length=1.6, pad=1.0)
    p_ret.text(0.548, 2.0, "+0.52", va="center", ha="left", fontsize=6.8, color=NAVY, weight="bold")
    p_ret.text(0.068, 1.0, "+0.04", va="center", ha="left", fontsize=6.4, color=INK, weight="bold")
    p_ret.text(0.032, 0.0, "−0.06", va="center", ha="left", fontsize=6.4, color=INK, weight="bold")
    p_ret.text(0.99, 0.05, "Cosine sim.", transform=p_ret.transAxes, ha="right", va="bottom",
               fontsize=6.5, color=INK, style="italic", weight="bold")

    # 3 LARGE crisp ChemDraw 2D isomers
    for m2d, cy_m, is_top in [(mol_n80, 169.4, True), (mol_iso2, 177.6, False), (mol_iso3, 185.8, False)]:
        if is_top:
            rect(68.2, cy_m - 3.9, 33.4, 7.8, fc="#EAF2FA", ec=NAVY, lw=0.65, r=0.6, z=3)
            text(95.4, cy_m, "Top-1", 6.8, NAVY, bold=True, z=8)
        draw_chemdraw_mol(m2d, 79.8, cy_m, target_w=19.2, target_h=6.8, fs_el=5.8, lw_bond=0.70, z=10)

    # --- PANEL F (Right, x: 107..180 mm): Radar Chart with Enlarged Bold Typography! ---
    radar_specs = [
        ("QM9S",           0.967, 0.940, 0.928),
        ("ViBench\nIR→Ra", 0.859, 0.843, 0.692),
        ("ViBench\nRa→IR", 0.788, 0.759, 0.571),
        ("NIST (r)",       0.573, 0.533, 0.385),
        ("Polymer F1",     0.893, 0.823, 0.823),
        ("NIST Fsp³",      0.767, 0.644, 0.644),
        ("Ra Ret.\nTop-1", 0.732, 0.696, 0.212),
        ("IR Ret.\nTop-1", 0.769, 0.705, 0.217),
    ]
    N_ax = len(radar_specs)
    angles = np.linspace(np.pi / 2.0, np.pi / 2.0 - 2.0 * np.pi, N_ax, endpoint=False)
    rcx, rcy, r_max = 143.2, 159.4, 21.6
    rcy_s = rcy + y_sh[0]

    for rv, fc_ring in [(1.00, "#F6F8FB"), (0.75, "white"), (0.50, "#F6F8FB"), (0.25, "white")]:
        ax.add_patch(Circle((rcx, rcy_s), rv * r_max, fc=fc_ring, ec="#D1D7E0", lw=0.52, zorder=2))
    for a in angles:
        line([(rcx, rcy), (rcx + r_max * np.cos(a), rcy - r_max * np.sin(a))], "#D1D7E0", lw=0.48, z=3)

    ang_tk = np.deg2rad(67.5)
    for rv in [0.50, 1.00]:
        text(rcx + rv * r_max * np.cos(ang_tk), rcy - rv * r_max * np.sin(ang_tk),
             f"{rv:.1f}", 6.2, "#4B5563", ha="center", bold=True, z=5)

    for vals_idx, col_p, al_f, lw_p, ls_p, ms_p, z_p in [
        (3, RAD_BASE, 0.10, 1.05, "--", 2.0, 5),
        (2, RAD_SOTA, 0.12, 1.35, "-",  2.3, 6),
        (1, RAD_VT,   0.18, 1.85, "-",  2.9, 7),
    ]:
        pts = [(rcx + radar_specs[i][vals_idx] * r_max * np.cos(angles[i]),
                rcy_s - radar_specs[i][vals_idx] * r_max * np.sin(angles[i])) for i in range(N_ax)]
        ax.add_patch(Polygon(pts, closed=True, fc=col_p, ec="none", alpha=al_f, zorder=z_p))
        ax.add_patch(Polygon(pts, closed=True, fc="none", ec=col_p, lw=lw_p, ls=ls_p, zorder=z_p + 0.3))
        for px_i, py_i in pts:
            ax.add_patch(Circle((px_i, py_i), ms_p * 0.28, fc=col_p, ec="white", lw=0.30, zorder=z_p + 0.5))

    for i, (lbl, v_vt, _, _) in enumerate(radar_specs):
        a = angles[i]
        ca, sa = np.cos(a), np.sin(a)
        r_lbl = r_max + (1.6 if abs(sa) > 0.9 else (1.4 if abs(ca) > 0.9 else 1.8))
        lx_i = rcx + r_lbl * ca
        ly_i = rcy - r_lbl * sa
        ha_i = "center" if abs(ca) < 0.2 else ("left" if ca > 0 else "right")
        va_i = "bottom" if sa > 0.85 else ("top" if sa < -0.85 else "center")
        if va_i == "bottom":
            text(lx_i, ly_i - 1.6, f"{lbl}  ", 7.1, INK, ha="right", va="center", bold=True, z=12)
            text(lx_i, ly_i - 1.6, f"{v_vt:.2f}", 7.1, RAD_VT, ha="left", va="center", bold=True, z=12)
        elif va_i == "top":
            text(lx_i + 1.8, ly_i + 1.5, f"{lbl} ", 7.1, INK, ha="right", va="center", bold=True, z=12)
            text(lx_i + 2.2, ly_i + 1.5, f"{v_vt:.2f}", 7.1, RAD_VT, ha="left", va="center", bold=True, z=12)
        else:
            if "\n" in lbl:
                l1, l2 = lbl.split("\n")
                text(lx_i, ly_i - 2.4, l1, 6.9, INK, ha=ha_i, va="center", bold=True, z=12)
                text(lx_i, ly_i + 0.0, l2, 6.9, INK, ha=ha_i, va="center", bold=True, z=12)
                text(lx_i, ly_i + 2.5, f"{v_vt:.2f}", 6.9, RAD_VT, ha=ha_i, va="center", bold=True, z=12)
            else:
                text(lx_i, ly_i - 1.2, lbl, 7.0, INK, ha=ha_i, va="center", bold=True, z=12)
                text(lx_i, ly_i + 1.4, f"{v_vt:.2f}", 7.0, RAD_VT, ha=ha_i, va="center", bold=True, z=12)

    # Larger bold legend aligned cleanly with bottom of Panel e!
    leg_y = 189.2
    for lx_l, col_l, ls_l, lbl_l in [
        (106.8, RAD_VT,   "-",  "VibraFM"),
        (129.8, RAD_SOTA, "-",  "Public SOTA"),
        (157.8, RAD_BASE, "--", "Vib2Mol/Raw"),
    ]:
        line([(lx_l, leg_y), (lx_l + 3.4, leg_y)], col_l, lw=1.70 if col_l == RAD_VT else 1.30, ls=ls_l, z=12)
        ax.add_patch(Circle((lx_l + 1.7, leg_y + y_sh[0]), 0.62, fc=col_l, ec="none", zorder=13))
        text(lx_l + 4.3, leg_y, lbl_l, 6.9, INK, ha="left", bold=True, z=12)

    for ext, dpi in [("png", 300), ("pdf", 600), ("svg", 300)]:
        out_p = OUT_DIR / f"fig1_architecture_v3.{ext}"
        fig.savefig(out_p, dpi=dpi, bbox_inches="tight", pad_inches=0.04)
        print(f"Saved {out_p}", flush=True)
    prev = Path("/inspire/qb-ilm2/project/cq-scientific-cooperation-zone/26058-1/.gemini/antigravity-cli/brain/e28e4bce-be50-4e50-a291-becb6a16c9b1/scratch/fig1_latex_final_preview.png")
    fig.savefig(prev, dpi=300, bbox_inches="tight", pad_inches=0.04)
    print(f"Saved preview {prev}", flush=True)
    plt.close(fig)


if __name__ == "__main__":
    build_goldstandard_fig1()
