"""Fig. 6 (B1, pre-declared): mean lesion-wise Dice of rows R0-R9 on validation (out-of-fold, patient-grouped CV) and,
when the pre-declared B1 test run exists, on test. Highlighted: R1 (published size thresholds), R4 (cross-architecture
verifier, the B1 primary row) and R5 (the same verifier without the ViT features). Data: results/b25_b1/val/b1_val_table.json
and results/b25_b1/test/b1_test_table.json."""
import numpy as np

from figstyle import COLUMN, VIT, load, plt, save

LABELS = {"R0_nnunet_primary": "R0 nnU-Net", "R1_size_thresholds": "R1 size thresholds", "R2_fold_uncertainty": "R2 fold filter",
          "R3_fold_ensemble": "R3 5-fold ens.", "R4_cross_arch": "R4 verifier (B1)", "R5_within_arch": "R5 no ViT",
          "R6_vit_only": "R6 ViT only", "R7_fixed_threshold": "R7 q > 0.5", "R8_resencl": "R8 ResEnc L",
          "R9_resencl_b1": "R9 ResEnc L + B1"}
HIGHLIGHT = {"R1_size_thresholds": "#4d4d4d", "R4_cross_arch": "#3182bd", "R5_within_arch": "#d95f02"}


def main():
    splits = [("Validation (out-of-fold)", load(VIT / "results/b25_b1/val/b1_val_table.json")),
              ("Test", load(VIT / "results/b25_b1/test/b1_test_table.json"))]
    splits = [(t, d) for t, d in splits if d]
    fig, axes = plt.subplots(1, len(splits), figsize=(COLUMN, 2.0), sharey=True, squeeze=False)
    for ax, (title, data) in zip(axes[0], splits):
        names = [n for n in LABELS if n in data["rows"]]
        values = [data["rows"][n]["Mean_LW_Dice"] for n in names]
        colors = [HIGHLIGHT.get(n, "#9ecae1") for n in names]
        y = np.arange(len(names))[::-1]
        r0 = data["rows"]["R0_nnunet_primary"]["Mean_LW_Dice"]
        ax.axvline(r0, color="#999999", lw=0.6, ls=":")
        ax.hlines(y, r0, values, colors=colors, lw=0.8)
        ax.scatter(values, y, c=colors, s=14, zorder=3)
        ax.set_yticks(y); ax.set_yticklabels([LABELS[n] for n in names])
        lo = min(values) - 0.02; ax.set_xlim(lo, max(values) + 0.01)
        ax.set_title(title); ax.set_xlabel("mean lesion-wise Dice\n(dotted: R0, nnU-Net alone)")
    save(fig, "fig_b1_rows")


if __name__ == "__main__":
    main()
