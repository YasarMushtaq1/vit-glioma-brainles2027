"""Fig. 5 (key figure): gain in mean Dice from adding the ViT base (1/2 base + 1/2 ViT) vs the strength of the base model.
Points = mean over ViT seeds 3/4/5, error bars = sample std of the per-seed gains. Validation: base = B9*, SegMamba,
nnU-Net. Test (B24 one-shot test, b24_test/summary.json): base = B16 (B9* alone was not scored on test; B16 shares B9*'s TC/WT), SegMamba, nnU-Net.
Validation also shows, as an open marker, the SegMamba gain measured against SegMamba alone under the fusion's region rule
(B24 post-hoc diagnostic 01, not pre-declared): the scored SegMamba row uses the argmax label map, the fusion thresholds
region probabilities, so the filled SegMamba point mixes the rule change with the ViT's contribution."""
import numpy as np

from figstyle import BL, COLORS, COLUMN, PM, load, plt, save


def gains():
    v23, t23 = load(PM / "b23_seed_replicates/validation/summary.json"), load(PM / "b23_seed_replicates/test/summary.json")
    v22 = load(PM / "b22_vit_cnn_fusion/run_001_nomae/summary.json")
    tier_b = "(b) B9* + ViT base"
    out = {"Validation": [], "Test": []}
    base = v22["table"]["B9*"]["Mean"]
    out["Validation"].append(("B9*", base, [s - base for s in v23["mean_std"][tier_b]["Mean"]["per_seed"]]))
    base = t23["B16_reference"]["Mean"]
    out["Test"].append(("B16 (CNN base on test)", base, [s - base for s in t23["mean_std"][tier_b]["Mean"]["per_seed"]]))
    test = load(BL / "b24_test/summary.json")
    test = test if test and test.get("status") == "completed" else None
    for name, b in (("SegMamba", "segmamba"), ("nnU-Net", "nnunet")):
        prim, fus = load(BL / "b24_val" / f"{b}_primary/summary.json"), load(BL / "b24_val" / f"fusion_{b}_vit.json")
        out["Validation"].append((name, prim["Mean_Dice"], [s - prim["Mean_Dice"] for s in fus["mean_std"]["Mean_Dice"]["per_seed"]])
                                 if prim and fus else (name, None, None))
        if test:  # B24 one-shot test: base primary row and the fusion's per-seed mean Dice
            base = test["table"][f"{name} primary"]["Mean_Dice"]["mean"]
            out["Test"].append((name, base, [s - base for s in test["table"][f"{name} + ViT"]["Mean_Dice"]["per_seed"]]))
        else:
            out["Test"].append((name, None, None))
    return out


def segmamba_rule_reference():
    """Post-hoc diagnostic 01 (validation, not pre-declared): SegMamba alone under the fusion's region rule (>= 0.5).
    Returns (rule-row mean Dice, per-seed gains of the fusion over that row) or None."""
    compare = load(BL / "b24_val/posthoc_segmamba_compare.json")
    if not compare:
        return None
    base = compare["rows"]["SegMamba region rule >= 0.5, no ViT (POST-HOC DIAGNOSTIC)"]["Mean_Dice"]
    per_seed = [compare["rows"][f"SegMamba + ViT fusion, seed {s} (pre-declared)"]["Mean_Dice"] - base for s in (3, 4, 5)]
    return base, per_seed


def main():
    data = gains()
    rule = segmamba_rule_reference()
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN, 1.9), sharey=True)
    for ax, split in zip(axes, ("Validation", "Test")):
        ax.axhline(0, color="#999999", lw=0.6)
        pending = []
        for name, base, g in data[split]:
            if base is None:
                pending.append(name); continue
            ax.errorbar(base, np.mean(g), yerr=np.std(g, ddof=1), fmt="o", ms=3.5, color=COLORS[name.split(" (")[0]], capsize=1.5)
            ax.annotate(name, (base, np.mean(g)), xytext=(4, 3), textcoords="offset points", fontsize=6)
        if split == "Validation" and rule:
            base, g = rule
            ax.errorbar(base, np.mean(g), yerr=np.std(g, ddof=1), fmt="o", ms=3.5, mfc="white", color=COLORS["SegMamba"],
                        capsize=1.5)
            ax.text(0.02, 0.96, "open: SegMamba vs its region-rule\nrow (post-hoc diagnostic)", transform=ax.transAxes,
                    fontsize=5.5, va="top", color="#555555")
        if pending:
            ax.text(0.02, 0.04, "pending: " + ", ".join(pending), transform=ax.transAxes, fontsize=5.5, color="#999999")
        ax.set_xlim(0.895, 0.935); ax.set_title(split)
        ax.set_xlabel("base model mean Dice (zoomed)")
    axes[0].set_ylabel("gain from adding the ViT\n(mean Dice, base + ViT $-$ base)")
    save(fig, "fig5_gain_vs_base")


if __name__ == "__main__":
    main()
