"""Figure style for the write-up.

Modelled on the Hazy Research blog (hazyresearch.stanford.edu/blog/2026-11-25-platos-key),
whose figures are inline SVG rather than raster. Measured from that page:

  measure        680 px      body 14 px DM Sans, line-height 1.65, ink #888
  display face   DM Serif Display 36/700 ; section heads DM Sans 30/700
  panels         flex row, 18 px gap -> two panels of ~331 x 280
  palette        #212121 ink, #444/#666/#888 greys, #ececec rules, #b63629 accent
  captions       14 px, #666, "Figure N. <sentence>."

Three conventions in that house style are doing most of the work, and this module exists
to make them the default here:

  1. The panel title states the finding ("Rotated keys achieve 40.3% transfer accuracy"),
     with a smaller subtitle for the encoding ("one dot per model pair").
  2. Values are labelled directly on the data. There are no legends.
  3. Greyscale carries the structure; the accent marks the one thing to look at.

`svg.fonttype = "none"` makes matplotlib emit real <text> nodes referencing the font by
name, so a figure dropped into the page picks up the page's webfont and stays selectable
and searchable, the way hand-authored SVG would.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
FIGDIR = ROOT / "artifacts" / "figures"

# --- palette ---------------------------------------------------------------
INK = "#212121"      # primary marks and titles
MUTED = "#444444"    # secondary text
SUBTLE = "#666666"   # captions, axis labels
FAINT = "#888888"    # body text, de-emphasised series
RULE = "#ececec"     # grid lines
ACCENT = "#b63629"   # the one thing worth looking at
ACCENT_SOFT = "#e8c9c5"
PAPER = "#ffffff"

# Ordered series colours: structure in grey, emphasis in accent.
SERIES = [INK, FAINT, ACCENT, MUTED, SUBTLE]

# --- geometry, in inches at 100 dpi so 1 unit == 1 css pixel ---------------
MEASURE = 6.80        # 680 px, the text column
PANEL_GAP = 0.18
PANEL_H = 2.80

FONT_STACK = ["DM Sans", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]


def use_style() -> None:
    """Apply the house style globally. Call once before building figures."""
    matplotlib.rcParams.update(
        {
            "svg.fonttype": "none",      # keep text as text for the web
            "figure.dpi": 100,
            "savefig.dpi": 200,
            "figure.facecolor": PAPER,
            "axes.facecolor": PAPER,
            "savefig.facecolor": PAPER,
            "font.family": "sans-serif",
            "font.sans-serif": FONT_STACK,
            "font.size": 9,
            "text.color": MUTED,
            "axes.labelcolor": SUBTLE,
            "axes.labelsize": 9,
            "axes.edgecolor": SUBTLE,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": RULE,
            "grid.linewidth": 0.8,
            "xtick.color": SUBTLE,
            "ytick.color": SUBTLE,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "legend.frameon": False,
            "lines.solid_capstyle": "round",
        }
    )


def panels(n: int = 2, *, height: float = PANEL_H, width: float = MEASURE, **kw):
    """A row of `n` panels sized to the text column, matching the blog's `.panels` flex row."""
    fig, axes = plt.subplots(1, n, figsize=(width, height), **kw)
    fig.subplots_adjust(wspace=PANEL_GAP * n)
    return fig, ([axes] if n == 1 else list(axes))


def panel_title(ax, letter: str | None, finding: str, encoding: str | None = None) -> None:
    """Title that states the finding, with an optional line explaining the encoding.

    The blog prefixes each panel with a bold letter and makes the title the claim, not a
    neutral description of the axes. Mirrored here so panels read the same way.

    The letter-to-title gap is set in points, not axes fractions, so it does not collapse
    when panels are narrow.
    """
    anchor = (0.0, 1.0)
    title_dy = 20 if encoding else 8   # points above the axes
    letter_dx = 11 if letter else 0

    if letter:
        ax.annotate(
            letter, anchor, xycoords="axes fraction", textcoords="offset points",
            xytext=(0, title_dy), fontsize=10, fontweight="bold", color=INK,
            va="bottom", ha="left",
        )
    ax.annotate(
        finding, anchor, xycoords="axes fraction", textcoords="offset points",
        xytext=(letter_dx, title_dy), fontsize=9.5, fontweight="bold", color=INK,
        va="bottom", ha="left",
    )
    if encoding:
        ax.annotate(
            encoding, anchor, xycoords="axes fraction", textcoords="offset points",
            xytext=(0, 7), fontsize=8.5, color=FAINT, va="bottom", ha="left",
        )


def direct_label(ax, x, y, text, *, color=INK, ha="left", va="center", dx=0.0, dy=0.0,
                 weight="normal", size=8.5):
    """Put the value on the mark instead of in a legend."""
    return ax.annotate(
        text, (x, y), textcoords="offset points", xytext=(dx, dy),
        ha=ha, va=va, color=color, fontsize=size, fontweight=weight,
    )


def note(ax, text: str, *, y: float = -0.28, color=FAINT, size=8.5) -> None:
    """A short line under a panel, for a caveat that belongs with the panel not the caption."""
    ax.text(0.0, y, text, transform=ax.transAxes, fontsize=size, color=color,
            va="top", ha="left")


def save(fig, name: str, *, caption: str | None = None) -> dict[str, Path]:
    """Write SVG (for the blog) and PNG (for the README) and return both paths.

    The SVG is the deliverable; the PNG exists so GitHub renders something.
    """
    FIGDIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for ext in ("svg", "png"):
        p = FIGDIR / f"{name}.{ext}"
        fig.savefig(p, format=ext, bbox_inches="tight", facecolor=PAPER)
        out[ext] = p
    if caption:
        (FIGDIR / f"{name}.caption.txt").write_text(caption.strip() + "\n")
        out["caption"] = FIGDIR / f"{name}.caption.txt"
    plt.close(fig)
    return out
