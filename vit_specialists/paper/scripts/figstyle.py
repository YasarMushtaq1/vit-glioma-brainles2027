"""Shared figure style and data loading for the paper figures (matplotlib, vector PDF + PNG preview)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]
VIT = PAPER.parent
PM, BL = VIT / "results/proposed_method", VIT / "results/baselines"
FIG = PAPER / "figures"
COLUMN = 4.8  # LNCS text width in inches (122 mm)
COLORS = {"B16": "#4d4d4d", "B9*": "#7f7f7f", "(a)": "#9ecae1", "(b)": "#3182bd", "(c)": "#08519c",
          "nnU-Net": "#d95f02", "SegMamba": "#7570b3", "nnU-Net + ViT": "#fdae6b", "SegMamba + ViT": "#bcbddc"}
TIERS = {"(a)": "(a) ViT base alone", "(b)": "(b) B9* + ViT base", "(c)": "(c) B22"}

plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "lines.linewidth": 0.9,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "savefig.bbox": "tight",
                     "savefig.pad_inches": 0.02})


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def rows(path: Path):
    return list(csv.DictReader(path.open())) if path.exists() else None


def save(fig, name: str):
    FIG.mkdir(parents=True, exist_ok=True)
    # no creation date / software stamp, so regenerating a figure reproduces it byte for byte
    fig.savefig(FIG / f"{name}.pdf", metadata={"CreationDate": None, "Producer": None, "Creator": None})
    fig.savefig(FIG / f"{name}.png", dpi=200, metadata={"Software": None})
    plt.close(fig)
    print(f"wrote figures/{name}.pdf")
