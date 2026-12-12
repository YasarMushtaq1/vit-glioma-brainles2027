"""Fig. 7: qualitative validation examples from paper/figures/fig7_data.npz (written by fig7_infer.py on the HPC; scans and
slices chosen there by a fixed rule). Rows: the scans at the 10th, 50th and 90th percentile of B22 ET Dice. Columns:
FLAIR with the ground-truth TC contour; T1c with TC contours of ground truth, B9*, ViT, tier (b) and nnU-Net."""
import numpy as np

from figstyle import COLUMN, FIG, plt, save

STYLE = {"truth": ("#2ca02c", "-"), "B9*": ("#7f7f7f", "--"), "ViT": ("#9ecae1", "-"), "tier (b)": ("#3182bd", "-"),
         "nnU-Net": ("#d95f02", ":")}


def crop_box(masks, pad=12):
    m = np.any(np.stack(masks), axis=0)
    xs, ys = np.where(m)
    if len(xs) == 0:
        return slice(None), slice(None)
    return slice(max(xs.min() - pad, 0), xs.max() + pad), slice(max(ys.min() - pad, 0), ys.max() + pad)


def main():
    d = np.load(FIG / "fig7_data.npz")
    cases, pct = list(d["cases"]), list(d["percentiles"])
    fig, axes = plt.subplots(len(cases), 2, figsize=(COLUMN * 0.62, COLUMN * 0.95))
    for row, (case, p) in enumerate(zip(cases, pct)):
        z, dice = d[f"{case}__meta"]
        masks = {k: d[f"{case}__{k}"] for k in STYLE}
        bx, by = crop_box(list(masks.values()))
        for col, (key, title) in enumerate((("flair", "FLAIR"), ("t1c", "T1c, TC contours"))):
            ax = axes[row, col]
            ax.imshow(d[f"{case}__{key}"][bx, by].T, cmap="gray", origin="lower")
            names = ["truth"] if col == 0 else list(STYLE)
            for name in names:
                m = masks[name][bx, by]
                if m.any():
                    color, ls = STYLE[name]
                    ax.contour(m.T.astype(float), levels=[0.5], colors=color, linestyles=ls, linewidths=0.8, origin="lower")
            ax.set_xticks([]); ax.set_yticks([])
            for side in ax.spines.values():
                side.set_visible(False)
            if row == 0:
                ax.set_title(title, fontsize=6.5)
        axes[row, 0].set_ylabel(f"{int(p)}th pct.\nB22 ET Dice {dice:.2f}", fontsize=6)
    handles = [plt.Line2D([], [], color=c, ls=ls, lw=1) for c, ls in STYLE.values()]
    fig.legend(handles, list(STYLE), loc="lower center", ncol=5, fontsize=5.5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, "fig7_qualitative")


if __name__ == "__main__":
    main()
