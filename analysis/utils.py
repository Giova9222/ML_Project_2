"""Shared paths, constants, I/O utilities, and notebook display helpers for the analyses."""
import csv
import os

import matplotlib.pyplot as plt

from common import ROOT

RUN = "bag5_cap5M_w16_seed0_d64_l3"     # reported run (5M window cap, matching CASCADE)
FOLDS = [0, 1, 2, 3]
SUMMARY = "results/summary"
FIGURES = "report/figures"
PREDICTIONS = "results/predictions"
COLORS = {"cascade": "#257de0", "transformer": "#00b894"}
GRAY = "#d0d0d0"
STYLE = {"font.size": 7, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False}


def path(*parts):
    """Resolve a path relative to the repository root (absolute paths are returned unchanged)."""
    return os.path.join(ROOT, *parts)


def write_csv(file, header, rows):
    """Write 'header' and 'rows' to a CSV file, creating parent directories if needed."""
    os.makedirs(os.path.dirname(file) or ".", exist_ok=True)
    with open(file, "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([header] + rows)


def save_figure(fig, out, png_dpi=300, dpi=None):
    """Save 'fig' to 'out' (plus a matching PNG if 'out' is a PDF) and close it."""
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    meta = {"CreationDate": None} if out.endswith(".pdf") else {}     # omit PDF timestamp for reproducible output
    if dpi:
        fig.savefig(out, dpi=dpi, metadata=meta)
    else:
        fig.savefig(out, metadata=meta)
    if out.endswith(".pdf"):
        fig.savefig(out[:-4] + ".png", dpi=png_dpi)
    plt.close(fig)


def fmt(x, signed=False):
    """Format a float to 4 decimal places (or return an empty string if None)."""
    if x is None:
        return ""
    if signed:
        return f"{x:+.4f}"
    return f"{x:.4f}"


def read_table(name, index=None):
    """Load a summary CSV table as a string DataFrame, preserving exact number formatting."""
    import pandas as pd
    df = pd.read_csv(path(SUMMARY, name), dtype=str, keep_default_na=False)
    if index:
        df = df.set_index(index)
    return df


def pm(mean, std):
    """Format two string columns as 'mean ± std' (empty when the mean is missing)."""
    return [f"{m} ± {s}" if m else "" for m, s in zip(mean, std)]


def ci(value, low, high):
    """Format three string columns as 'value [low, high]'."""
    return [f"{v} [{lo}, {hi}]" for v, lo, hi in zip(value, low, high)]


def show_figure(name, width=700):
    """Display a saved PNG figure from 'report/figures/' inline in a notebook."""
    from IPython.display import Image, display
    display(Image(path(FIGURES, name + ".png"), width=width))
