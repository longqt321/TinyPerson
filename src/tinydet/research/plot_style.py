"""Unified publication-grade Matplotlib/Seaborn theme, palette, and sizing for TinyDet.

Every figure-generation script imports colors, widths, and `apply_publication_theme()` from
here so typography, linewidths, and Okabe-Ito colorblind-safe semantics match across the
entire report and paper.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns

# True-scale 1:1 widths (inches) matched to 16.0 cm (~6.30 in) DUT body / 6.85 in WACV 2-col
FIG_W_FULL = 6.85
FIG_W_HALF = 3.30
FIG_DPI = 300

# Unified Okabe-Ito colorblind-safe palette
C_GT = "#009E73"
C_IGN = "#E69F00"
C_BASE = "#0072B2"
C_NWD = "#7C3AED"
C_OURS = "#D55E00"
C_NMS = "#475569"
C_ERR = "#DC2626"


def apply_publication_theme(*, style: str = "ticks") -> None:
    """Apply uniform Seaborn + Matplotlib settings across all figure scripts."""
    sns.set_theme(context="paper", style=style)
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman"],
        "mathtext.fontset": "stix",
        "font.size": 8.2,
        "axes.titlesize": 8.6,
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 7.2,
        "axes.linewidth": 0.8,
        "axes.edgecolor": "#334155",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": FIG_DPI,
    })


def resolve_lang_targets(lang: str) -> list[tuple[str, list[Path]]]:
    """Map --lang ('en', 'vi', or 'both') to (lang_code, output_dirs) pairs."""
    if lang == "en":
        return [("en", [Path("paper/figures")])]
    if lang == "vi":
        return [("vi", [Path("docs/report/figures")])]
    return [("en", [Path("paper/figures")]), ("vi", [Path("docs/report/figures")])]


def save_dual(fig: plt.Figure, out_dirs: list[Path], stem: str) -> None:
    """Save both vector PDF and 300-DPI PNG identically across target directories."""
    for out_dir in out_dirs:
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
        fig.savefig(out_dir / f"{stem}.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
