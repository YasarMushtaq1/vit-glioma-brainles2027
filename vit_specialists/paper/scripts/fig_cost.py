"""Fig. 6: accuracy vs inference cost. Mean Dice vs s/scan (1 x H100), marker area ~ parameters. Validation and test
panels; rows without a result yet are listed as pending. B16 cost = B9* + B14 member times as recorded in B23."""
import numpy as np

from figstyle import BL, COLORS, COLUMN, PM, TIERS, load, plt, save


def points():
    v23, t23 = load(PM / "b23_seed_replicates/validation/summary.json"), load(PM / "b23_seed_replicates/test/summary.json")
    v22 = load(PM / "b22_vit_cnn_fusion/run_001_nomae/summary.json")
    sec, par = v23["member_seconds_per_scan"], v23["params"]
    cost = {"B16": (sec["B9*"] + sec["B14"], par["B9*"] + par["B14"])}
    for key, tier in TIERS.items():
        cost[key] = (v23["cost"][tier]["s_per_scan"], v23["cost"][tier]["params"])
    acc = {"Validation": {"B16": v22["table"]["B16 (champion)"]["Mean"]}, "Test": {"B16": t23["B16_reference"]["Mean"]}}
    for key, tier in TIERS.items():
        acc["Validation"][key] = v23["mean_std"][tier]["Mean"]["mean"]; acc["Test"][key] = t23["mean_std"][tier]["Mean"]["mean"]
    for name, b in (("nnU-Net", "nnunet"), ("SegMamba", "segmamba")):
        t = load(BL / "b24_val" / f"{b}_primary/timing.json")
        if t:
            cost[name] = (t["s_per_scan_excl_first2"], t["params"])
        f = load(BL / "b24_val" / f"fusion_{b}_vit.json")
        if f:
            cost[f"{name} + ViT"] = (f["cost"]["s_per_scan"], f["cost"]["params"])
        s = load(BL / "b24_val" / f"{b}_primary/summary.json")
        if s:
            acc["Validation"][name] = s["Mean_Dice"]
        s = load(BL / "b24_val" / f"fusion_{b}_vit.json")
        if s:
            acc["Validation"][f"{name} + ViT"] = s["mean_std"]["Mean_Dice"]["mean"]
    test = load(BL / "b24_test/summary.json")  # the B24 one-shot test writes one table for every test row
    test = test["table"] if test and test.get("status") == "completed" else {}
    for name, key in (("nnU-Net", "nnU-Net primary"), ("SegMamba", "SegMamba primary"), ("nnU-Net + ViT", "nnU-Net + ViT"),
                      ("SegMamba + ViT", "SegMamba + ViT")):
        if key in test:
            acc["Test"][name] = test[key]["Mean_Dice"]["mean"]
    return cost, acc


def main():
    cost, acc = points()
    names = ["B16", "(a)", "(b)", "(c)", "nnU-Net", "SegMamba", "nnU-Net + ViT", "SegMamba + ViT"]
    # label offsets (points) chosen so that no label overlaps a marker or another label
    offset = {"B16": (4, -5), "(a)": (-12, 2), "(b)": (5, -2), "(c)": (6, -2), "nnU-Net": (-31, -2), "SegMamba": (-20, -11),
              "nnU-Net + ViT": (6, -2), "SegMamba + ViT": (-40, 6)}
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN, 2.0), sharey=True)
    xs = [cost[n][0] for n in names if n in cost]
    for ax, split in zip(axes, ("Validation", "Test")):
        pending = []
        for n in names:
            if n not in cost or n not in acc[split]:
                pending.append(n); continue
            s, p = cost[n]
            ax.scatter(s, acc[split][n], s=p / 1e6 * 1.2, color=COLORS[n], alpha=0.85, lw=0.3, edgecolor="k", zorder=2)
            ax.annotate(n, (s, acc[split][n]), xytext=(-14, 5) if (split, n) == ("Test", "nnU-Net") else offset[n], textcoords="offset points", fontsize=5.8, zorder=3)
        ax.set_xscale("log"); ax.set_xlim(min(xs) / 1.6, max(xs) * 1.6); ax.set_title(split)
        ax.set_xticks([0.3, 1, 3], ["0.3", "1", "3"]); ax.minorticks_off()
        if pending:
            ax.text(0.02, 0.04, "pending: " + ", ".join(pending), transform=ax.transAxes, fontsize=5.2, color="#999999")
    axes[0].set_ylabel("mean Dice (axis zoomed)")
    fig.supxlabel("inference s/scan on one H100 (log axis); marker area $\\propto$ parameters", fontsize=7, y=-0.06)
    save(fig, "fig6_cost")


if __name__ == "__main__":
    main()
