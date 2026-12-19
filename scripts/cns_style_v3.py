"""Unified Science / Nature Machine Intelligence (CNS) Publication Figure Style System.

Matches the flagship aesthetic of cns-paper-figure-gallery/?q=science:
  - Pure white canvas, dark charcoal ink (#1E293B), hairline left/bottom spines (top/right removed)
  - Perceptually uniform, colorblind-safe desaturated Science/Nature palette
  - Crisp sans-serif hierarchy, bold lowercase panel letters (a, b, c, d), direct annotations
  - Vector PDF (TrueType fonttype 42) + 300 DPI PNG export helper
"""
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

V3_CAMP = Path(__file__).resolve().parent.parent
V2_CAMP = V3_CAMP.parent / "vibratrans_v2_experimental_20261210"
ROOT = V3_CAMP.parent.parent
FIG_DIR = V3_CAMP / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Refined Science / Nature desaturated palette (colorblind-safe)
C = {
    # Primary heroes (VibraTrans-v3 SF-DiT family)
    "vt3":       "#1B4F72",  # Deep Science Navy (4-seed single)
    "vt3_light": "#4A90C2",  # Soft Cobalt fill / secondary
    "vt3_ens":   "#0D7377",  # Rich NMI Teal (Ensemble / Dual-View)
    "vt3_ttpe":  "#C0392B",  # Science Crimson/Terracotta (TTPE / Causal Peak)
    "bidir":     "#5B4B8A",  # Muted Royal Indigo (Unified Bidir-SF-DiT)

    # Strong public baselines (desaturated, colorblind-safe, clearly subordinate to hero)
    "vt2":       "#D9822B",  # Warm Ochre/Amber (RoPE-DiT / PatchTST)
    "patchtst":  "#D9822B",  # Warm Ochre (PatchTST-1D)
    "fno":       "#4E8C6F",  # Muted Sage Green (Spectral FNO-1D)
    "unet":      "#8E6C88",  # Muted Mauve/Plum (1D U-Net)
    "convnext":  "#6B8CAE",  # Steel Blue-Gray (ConvNeXt-1D)
    "pix2pix":   "#B56576",  # Dusty Rose (Pix2Pix-1D cGAN)
    "cvae":      "#A67C52",  # Warm Taupe (SpectroGen-CVAE)
    "matched":   "#A67C52",  # Warm Taupe (Matched PE-Transformer)
    "vibraclip": "#D9822B",  # Warm Ochre (VibraCLIP ResNet1D-CLIP + PhysAug)
    "v1":        "#7F8C8D",  # Slate Gray (Vib2Mol / Unadapted baseline)
    "raw":       "#B0BEC5",  # Light Cool Gray (Raw spectrum / Null control)

    # Semantics
    "dft":       "#2B6CB0",  # Clean DFT (dom=0)
    "exp":       "#C8553D",  # Real Experimental Lab (dom=1)
    "attn":      "#3B5BDB",  # Attention branch
    "spec":      "#0D9488",  # 1D rFFT Spectral branch

    # Structural ink
    "ink":       "#1E293B",
    "subink":    "#475569",
    "grid":      "#E2E8F0",
    "zero":      "#64748B",
}


def apply_cns_style():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "mathtext.fontset": "dejavusans",
        "font.size": 8.0,
        "axes.titlesize": 8.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.2,
        "axes.labelweight": "normal",
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 7.1,
        "legend.frameon": False,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.78,
        "axes.labelcolor": C["ink"],
        "text.color": C["ink"],
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": C["grid"],
        "grid.linewidth": 0.6,
        "grid.linestyle": "--",
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })


def style_ax(ax, grid_axis="y", zero_line=False):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.78)
    ax.spines["bottom"].set_linewidth(0.78)
    if grid_axis:
        ax.grid(axis=grid_axis, color=C["grid"], linestyle="--", linewidth=0.55, alpha=0.9, zorder=0)
        ax.set_axisbelow(True)
    if zero_line:
        ax.axhline(0.0, color=C["zero"], linewidth=0.8, linestyle="-", zorder=1)


def panel_label(ax, letter: str, dx=-0.11, dy=1.07, fontsize=11.5):
    ax.text(
        dx, dy, letter, transform=ax.transAxes,
        fontsize=fontsize, fontweight="bold", color=C["ink"],
        va="bottom", ha="left", clip_on=False,
    )


def add_sig_bracket(ax, x1, x2, y, h, text, color="#1E293B", fs=6.8, lw=0.85):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color=color, lw=lw, clip_on=False)
    ax.text((x1 + x2) / 2.0, y + h, text, ha="center", va="bottom", fontsize=fs, fontweight="bold", color=color, clip_on=False)


def save_pub_fig(fig, stem: str):
    for ext in ("pdf", "png"):
        p = FIG_DIR / f"{stem}.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.06)
        print(f"Saved {p}", flush=True)
    plt.close(fig)
