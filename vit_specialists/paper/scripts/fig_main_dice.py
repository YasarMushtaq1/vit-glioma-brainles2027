"""Fig. 3: mean Dice per model with seed error bars (validation and test). Dot plot on a zoomed axis (stated in the axis
label). Rows whose result does not exist yet are drawn as an open marker at the left edge with 'pending'."""
import numpy as np

from figstyle import BL, COLORS, COLUMN, PM, TIERS, load, plt, save


def values():
    v23, t23 = load(PM / "b23_seed_replicates/validation/summary.json"), load(PM / "b23_seed_replicates/test/summary.json")
    v22 = load(PM / "b22_vit_cnn_fusion/run_001_nomae/summary.json")
    out = {"Validation": {}, "Test": {}}
    out["Validation"]["B16"] = (v22["table"]["B16 (champion)"]["Mean"], None)
    out["Test"]["B16"] = (t23["B16_reference"]["Mean"], None)
    for key, tier in TIERS.items():
        out["Validation"][key] = (v23["mean_std"][tier]["Mean"]["mean"], v23["mean_std"][tier]["Mean"]["std"])
        out["Test"][key] = (t23["mean_std"][tier]["Mean"]["mean"], t23["mean_std"][tier]["Mean"]["std"])
    test = load(BL / "b24_test/summary.json")  # the B24 one-shot test writes one table for every test row
    test = test["table"] if test and test.get("status") == "completed" else {}
    for name, row in (("nnU-Net", "nnunet_primary"), ("SegMamba", "segmamba_primary")):
        s = load(BL / "b24_val" / row / "summary.json")
        out["Validation"][name] = (s["Mean_Dice"], None) if s else None
    for name, base in (("nnU-Net + ViT", "nnunet"), ("SegMamba + ViT", "segmamba")):
        s = load(BL / "b24_val" / f"fusion_{base}_vit.json")
        out["Validation"][name] = (s["mean_std"]["Mean_Dice"]["mean"], s["mean_std"]["Mean_Dice"]["std"]) if s else None
    for name, key in (("nnU-Net", "nnU-Net primary"), ("SegMamba", "SegMamba primary"), ("nnU-Net + ViT", "nnU-Net + ViT"),
                      ("SegMamba + ViT", "SegMamba + ViT")):
        e = test.get(key)
        out["Test"][name] = (e["Mean_Dice"]["mean"], e["Mean_Dice"]["std"]) if e else None
    return out


def main():
    data = values()
    order = ["B16", "(a)", "(b)", "(c)", "nnU-Net", "SegMamba", "nnU-Net + ViT", "SegMamba + ViT"]
    labels = {"B16": "B16 (CNN champion)", "(a)": "(a) ViT base", "(b)": "(b) B9* + ViT base", "(c)": "(c) B22",
              "nnU-Net": "nnU-Net", "SegMamba": "SegMamba", "nnU-Net + ViT": "nnU-Net + ViT", "SegMamba + ViT": "SegMamba + ViT"}
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN, 2.0), sharey=True)
    for ax, split in zip(axes, ("Validation", "Test")):
        present = [v[0] for v in data[split].values() if v]
        lo, hi = min(present) - 0.006, max(present) + 0.006
        for y, name in enumerate(order[::-1]):
            v = data[split].get(name)
            if v is None:
                ax.plot(lo + 0.0005, y, marker="o", mfc="white", mec="#999999", ms=3)
                ax.text(lo + 0.0015, y, "pending", va="center", fontsize=5.5, color="#999999")
                continue
            ax.errorbar(v[0], y, xerr=v[1] if v[1] else None, fmt="o", ms=3.2, color=COLORS[name], capsize=1.5, lw=0.8)
        ax.set_xlim(lo, hi); ax.set_title(f"{split} ({'204' if split == 'Validation' else '255'} scans)")
        ax.set_xlabel("mean Dice (zoomed axis)")
        ax.grid(axis="x", lw=0.3, color="#dddddd")
    axes[0].set_yticks(range(len(order)), [labels[n] for n in order[::-1]])
    save(fig, "fig3_main_dice")


if __name__ == "__main__":
    main()
