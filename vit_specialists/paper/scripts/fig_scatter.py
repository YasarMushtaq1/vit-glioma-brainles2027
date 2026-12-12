"""Fig. 4: per-scan validation Dice, ViT base (seed 3) vs B9* for ET, TC, WT, and B14 vs B9* (ET) as reference;
identity line and Pearson r in each panel."""
import numpy as np

from figstyle import COLUMN, PM, plt, rows, save

PER = PM / "b21_vit_base_nomae/run_001/fusion_diagnostic/per_case_fusion_dice.csv"


def main():
    data = rows(PER)
    panels = [(f"B9* | {r}", f"ViT base (no MAE) | {r}", f"{r}: ViT vs B9*", "ViT base Dice") for r in ("ET", "TC", "WT")]
    panels.append(("B9* | ET", "B14 (ET) + B9* (TC, WT) | ET", "ET: B14 vs B9* (reference)", "B14 Dice"))
    fig, axes = plt.subplots(1, 4, figsize=(COLUMN, 1.45))
    for ax, (xk, yk, title, ylabel) in zip(axes, panels):
        x = np.array([float(r[xk]) for r in data]); y = np.array([float(r[yk]) for r in data])
        keep = np.isfinite(x) & np.isfinite(y); x, y = x[keep], y[keep]
        r = np.corrcoef(x, y)[0, 1]
        ax.scatter(x, y, s=2, color="#3182bd" if "ViT" in yk else "#7f7f7f", lw=0)
        ax.plot([0, 1], [0, 1], ls=":", color="#999999", lw=0.6)
        ax.set_xlim(0, 1.0); ax.set_ylim(0, 1.0); ax.set_aspect("equal")
        ax.set_title(title, fontsize=6.3); ax.text(0.04, 0.9, f"r = {r:.2f}", fontsize=6)
        ax.set_xlabel("B9* Dice", fontsize=6); ax.set_ylabel(ylabel, fontsize=6)
        ax.tick_params(labelsize=5.5)
    fig.tight_layout(w_pad=0.4)
    save(fig, "fig4_scatter")


if __name__ == "__main__":
    main()
