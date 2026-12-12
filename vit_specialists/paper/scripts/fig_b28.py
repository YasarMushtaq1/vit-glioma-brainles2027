"""Fig. 7 (B28, pre-declared, validation): risk-coverage curves of nnU-Net (risk = 1 - Dice) when scans are ranked by
D1 (pairwise Dice among the 5 nnU-Net folds), D2 (nnU-Net vs ViT, seeds 3/4/5) and D3 (their average), per region.
Ties are broken as in the pre-declared AURC (each tied scan gets its tie group's mean risk). Dotted: random ranking
(mean risk) and the optimal ranking. Data: results/b28_failure_detection/per_scan.csv. The AURC values are in the
B28 table (from b28_results.json), not in the figure."""
import numpy as np

from figstyle import COLUMN, VIT, plt, rows, save

R28 = VIT / "results/b28_failure_detection"
STYLE = {"D1": ("D1: 5 nnU-Net folds", "#d95f02", "-"), "D2": ("D2: nnU-Net vs ViT", "#3182bd", "-"),
         "D3": ("D3: average", "#4d4d4d", "--")}


def curve(conf: np.ndarray, risk: np.ndarray) -> np.ndarray:
    order = np.argsort(-conf, kind="stable"); c, r = conf[order], risk[order]
    _, start, counts = np.unique(-c, return_index=True, return_counts=True)
    group = np.repeat(np.arange(len(start)), counts)
    r = (np.bincount(group, weights=r) / counts)[group]
    return np.cumsum(r) / np.arange(1, len(r) + 1)


def main():
    data = rows(R28 / "per_scan.csv")
    fig, axes = plt.subplots(1, 3, figsize=(COLUMN, 1.7), sharey=False)
    for ax, region in zip(axes, ("ET", "TC", "WT")):
        keep = [d for d in data if d[f"{region}_dice"] not in ("", "nan")]
        risk = 1.0 - np.array([float(d[f"{region}_dice"]) for d in keep])
        x = np.arange(1, len(risk) + 1) / len(risk)
        for k, (label, color, ls) in STYLE.items():
            conf = np.array([float(d[f"{region}_{k}"]) for d in keep])
            ax.plot(x, curve(conf, risk), color=color, ls=ls, lw=0.9, label=label)
        ax.plot(x, np.cumsum(np.sort(risk)) / np.arange(1, len(risk) + 1), color="#999999", ls=":", lw=0.7,
                label="optimal ranking")
        ax.axhline(risk.mean(), color="#bbbbbb", ls="-.", lw=0.7, label="random ranking")
        ax.set_title(region); ax.set_xlabel("coverage"); ax.set_xlim(0, 1); ax.set_ylim(0, None)
    axes[0].set_ylabel("selective risk (1 $-$ Dice)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.13), handlelength=1.8)
    fig.subplots_adjust(wspace=0.38)
    save(fig, "fig_b28_risk_coverage")


if __name__ == "__main__":
    main()
