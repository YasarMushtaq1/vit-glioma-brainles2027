"""B25 Part A, step 3 (b16 env, CPU): numbers and figures for the nnU-Net error diagnosis. Validation only.

  source ~/vit_specialists/env.sh && python b25/b25_report.py

Reads results/b25_diagnosis/tables/* (b25_analyze.py) and the cached images; writes results/b25_diagnosis/findings.json
and results/b25_diagnosis/figures/*.png|pdf. Every number quoted in report.md comes from findings.json.

Pre-written rules (fixed before any table was looked at):
  * Dice means are over scans with a non-empty reference (as B24); lesion-wise means over all 204 scans (official).
  * "worst 25%": the ceil(n/4) scans with the lowest Dice in that region.
  * ET size strata: B16's groups (b16_champion/results/proposed_method/b9_regional_et/run_001/validation_per_case.csv).
  * multi-lesion scan: more than one official WT lesion of > 50 voxels; follow-up scan: timepoint suffix != 000.
  * complementarity: ViT "better"/"worse" on a scan = at least 2 of 3 seeds differ from nnU-Net by > 0.01 Dice in that
    direction; a lesion is "found by the ViT" when at least 2 of 3 seeds detect it.
  * examples: for each error type, the region where that type has the largest mean Dice loss, and the 3 scans with the
    largest loss of that type in that region; shown on the axial slice with most voxels of that type (ET<->NCR swaps: the
    3 scans with the most swapped voxels relative to the TC volume). FLAIR for WT, T1c for ET/TC.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src  # noqa: E402

BASE = ROOT / "results/b25_diagnosis"
TABLES, FIGS, CACHE = BASE / "tables", BASE / "figures", BASE / "cache"
IMAGES = ROOT / "data/cache/gli_val"
REGIONS = ("ET", "TC", "WT")
PARTS = ("fp_fragment", "fn_missed", "boundary", "interior")
PART_NAMES = {"fp_fragment": "FP fragment", "fn_missed": "missed lesion", "boundary": "boundary (<= 2 mm)", "interior": "interior / shape"}
SEEDS = (3, 4, 5)
SIZE_ORDER = ["<50", "50-200", "200-1000", ">1000"]
COLORS = {"fp_fragment": "#d62728", "fn_missed": "#1f77b4", "boundary": "#7f7f7f", "interior": "#ff7f0e"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "figure.dpi": 150, "savefig.bbox": "tight"})


def save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"{name}.{ext}")
    plt.close(fig)


def unpack(entry, key):
    shape = tuple(int(s) for s in entry[f"{key}__shape"])
    return np.unpackbits(entry[f"{key}__bits"], count=int(np.prod(shape))).reshape(shape).astype(bool)


def main():
    scans = pd.read_csv(TABLES / "per_scan.csv")
    lesions = pd.read_csv(TABLES / "lesions.csv")
    comps = pd.read_csv(TABLES / "components.csv")
    cal = np.load(TABLES / "calibration.npz")["hist"]
    groups = pd.read_csv(src.B16_ROOT / "results/proposed_method/b9_regional_et/run_001/validation_per_case.csv")
    scans = scans.merge(groups[["case_ID", "ET_volume_group"]].rename(columns={"case_ID": "case"}), on="case", how="left")
    scans["follow_up"] = scans["timepoint"].astype(int) != 0
    scans["multi_lesion"] = scans["WT_n_lesions_gt50"] > 1
    F = {"n_scans": int(len(scans))}

    # 1. where the Dice is lost
    F["loss"] = {}
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.3))
    for ax, region in zip(axes, REGIONS):
        valid = scans[scans[f"{region}_volume"] > 0].sort_values(f"{region}_Dice")
        n = len(valid); loss = (1 - valid[f"{region}_Dice"].to_numpy()) / n
        q = math.ceil(n / 4)
        F["loss"][region] = {"n": n, "mean_dice": float(valid[f"{region}_Dice"].mean()), "total_loss": float(loss.sum()),
                             "share_worst_25pct": float(loss[:q].sum() / loss.sum()), "share_worst_10pct": float(loss[:math.ceil(n / 10)].sum() / loss.sum()),
                             "share_worst_5_scans": float(loss[:5].sum() / loss.sum()),
                             "mean_dice_without_worst_5": float(valid[f"{region}_Dice"].iloc[5:].mean()),
                             "worst_5": [{"case": c, "dice": float(d)} for c, d in zip(valid["case"].iloc[:5], valid[f"{region}_Dice"].iloc[:5])]}
        ax.plot(np.arange(1, n + 1) / n * 100, np.cumsum(loss) / loss.sum() * 100, color="k")
        ax.plot([0, 100], [0, 100], ls=":", color="grey")
        ax.axvline(25, color="#d62728", lw=0.8)
        ax.set_title(f"{region}: worst 25% = {F['loss'][region]['share_worst_25pct'] * 100:.0f}% of loss")
        ax.set_xlabel("scans, worst first (%)"); ax.set_ylim(0, 100); ax.set_xlim(0, 100)
    axes[0].set_ylabel("cumulative share of Dice loss (%)")
    save(fig, "a1_loss_concentration")

    # 2. error types: Dice-loss decomposition (all scans and worst quartile)
    F["error_types"] = {}
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.4), sharey=False, gridspec_kw={"wspace": 0.35})
    for ax, subset in zip(axes, ("all", "worst25")):
        bottoms = np.zeros(3)
        for part in PARTS:
            values = []
            for region in REGIONS:
                valid = scans[scans[f"{region}_volume"] > 0]
                if subset == "worst25":
                    valid = valid.nsmallest(math.ceil(len(valid) / 4), f"{region}_Dice")
                values.append(float(valid[f"{region}_loss_{part}"].mean()))
                F["error_types"].setdefault(subset, {}).setdefault(region, {})[part] = values[-1]
            ax.bar(REGIONS, values, bottom=bottoms, color=COLORS[part], label=PART_NAMES[part]); bottoms += values
        ax.set_title("all scans" if subset == "all" else "worst 25% scans per region")
        ax.set_ylabel("mean Dice loss (1 - Dice)")
    axes[1].legend(fontsize=7, frameon=False)
    save(fig, "a2_error_types")
    # class confusion (voxel counts summed over scans), and ET / TC loss explained by sub-region swaps
    classes = ("BG", "ED", "NCR", "ET")
    conf = np.array([[scans[f"conf_{a}_as_{b}"].sum() for b in classes] for a in classes], dtype=float)
    F["confusion_voxels"] = {a: {b: int(conf[i, j]) for j, b in enumerate(classes)} for i, a in enumerate(classes)}
    et_err = conf[3, :3].sum() + conf[:3, 3].sum()
    tc_err = conf[2:, :2].sum() + conf[:2, 2:].sum()
    wt_err = conf[1:, 0].sum() + conf[0, 1:].sum()
    F["confusion_shares"] = {
        "ET_errors_from_NCR_swap": float((conf[3, 2] + conf[2, 3]) / et_err), "ET_errors_from_ED": float((conf[3, 1] + conf[1, 3]) / et_err),
        "ET_errors_from_BG": float((conf[3, 0] + conf[0, 3]) / et_err),
        "TC_errors_from_ED": float((conf[2:, 1].sum() + conf[1, 2:].sum()) / tc_err), "TC_errors_from_BG": float((conf[2:, 0].sum() + conf[0, 2:].sum()) / tc_err),
        "WT_error_voxels": int(wt_err)}
    fig, ax = plt.subplots(figsize=(2.8, 2.5))
    norm = conf / conf.sum(1, keepdims=True)
    ax.imshow(norm[1:, 1:], cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{norm[i + 1, j + 1]:.3f}", ha="center", va="center", fontsize=7)
    ax.set_xticks(range(3), classes[1:]); ax.set_yticks(range(3), classes[1:]); ax.set_xlabel("nnU-Net"); ax.set_ylabel("truth")
    ax.set_title("row-normalised voxel confusion")
    save(fig, "a2b_confusion")

    # 3. lesion-wise
    F["lesionwise"] = {}
    for region in REGIONS:
        c = comps[comps.region == region]; les = lesions[(lesions.region == region) & lesions.counted]
        F["lesionwise"][region] = {
            "mean_standard_dice": F["loss"][region]["mean_dice"], "mean_LW_dice": float(scans[f"{region}_LW_Dice"].mean()),
            "oracle_LW_dice_noFP<50": float(scans[f"{region}_LW_Dice_noFP<50"].mean()),
            "oracle_LW_dice_noFP<200": float(scans[f"{region}_LW_Dice_noFP<200"].mean()),
            "oracle_LW_dice_noFP<1000": float(scans[f"{region}_LW_Dice_noFP<1000"].mean()),
            "oracle_LW_dice_noFP": float(scans[f"{region}_LW_Dice_noFP"].mean()),
            "scans_with_FP": int((scans[f"{region}_n_FP"] > 0).sum()), "n_FP": int(c.is_fp.sum()),
            "FP_by_size": {b: int(((c.size_bin == b) & c.is_fp).sum()) for b in SIZE_ORDER},
            "FP_voxels_by_size": {b: int(c[(c.size_bin == b) & c.is_fp].volume.sum()) for b in SIZE_ORDER},
            "n_counted_lesions": int(len(les)), "n_FN": int((~les.nnunet_detected).sum()),
            "FN_by_size": {b: int(((les.size_bin == b) & ~les.nnunet_detected).sum()) for b in SIZE_ORDER},
            "lesions_by_size": {b: int((les.size_bin == b).sum()) for b in SIZE_ORDER}}
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.4), gridspec_kw={"wspace": 0.35})
    width = 0.25
    for k, region in enumerate(REGIONS):
        axes[0].bar(np.arange(4) + (k - 1) * width, [F["lesionwise"][region]["FP_by_size"][b] for b in SIZE_ORDER], width, label=region)
        L = F["lesionwise"][region]
        values = [L["mean_LW_dice"], L["oracle_LW_dice_noFP<50"], L["oracle_LW_dice_noFP<200"], L["oracle_LW_dice_noFP"], L["mean_standard_dice"]]
        axes[1].plot(range(5), values, marker="o", label=region)
    axes[0].set_xticks(range(4), SIZE_ORDER); axes[0].set_xlabel("FP component size (voxels)"); axes[0].set_ylabel("FP components (204 scans)")
    axes[0].legend(frameon=False)
    axes[1].set_xticks(range(5), ["LW", "LW, no FP\n<50", "LW, no FP\n<200", "LW, no\nFP", "standard"], fontsize=7)
    axes[1].set_ylabel("mean Dice (zoomed axis)"); axes[1].legend(frameon=False)
    axes[1].set_title("oracle removal of nnU-Net FP fragments")
    save(fig, "a3_lesionwise")

    # 4. strata
    def stratum(mask):
        sub = scans[mask]
        out = {"n": int(len(sub))}
        for region in REGIONS:
            valid = sub[sub[f"{region}_volume"] > 0]
            out[f"{region}_Dice"] = float(valid[f"{region}_Dice"].mean()) if len(valid) else float("nan")
            out[f"{region}_LW_Dice"] = float(sub[f"{region}_LW_Dice"].mean())
        return out
    F["strata"] = {f"ET {g}": stratum(scans.ET_volume_group == g) for g in ("small", "medium", "large")}
    F["strata"]["no ET"] = stratum(scans.ET_volume == 0)
    F["strata"]["first scan"] = stratum(~scans.follow_up); F["strata"]["follow-up"] = stratum(scans.follow_up)
    F["strata"]["single lesion"] = stratum(~scans.multi_lesion); F["strata"]["multi-lesion"] = stratum(scans.multi_lesion)
    no_et = scans[scans.ET_volume == 0]
    F["no_ET_scans"] = [{"case": r.case, "ET_pred_volume": int(r.ET_pred_volume), "ET_n_FP": int(r.ET_n_FP), "ET_LW_Dice": float(r.ET_LW_Dice)} for r in no_et.itertuples()]
    fig, ax = plt.subplots(figsize=(7, 2.4))
    names = list(F["strata"]); x = np.arange(len(names))
    for k, region in enumerate(REGIONS):
        ax.bar(x + (k - 1) * 0.27, [F["strata"][s][f"{region}_LW_Dice"] for s in names], 0.27, label=f"{region} lesion-wise")
        ax.scatter(x + (k - 1) * 0.27, [F["strata"][s][f"{region}_Dice"] for s in names], color="k", s=6, zorder=3)
    ax.set_xticks(x, [f"{s}\n(n={F['strata'][s]['n']})" for s in names], fontsize=7)
    ax.set_ylim(0, 1.18); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax.set_ylabel("mean Dice"); ax.legend(frameon=False, ncol=3, fontsize=7, loc="upper center")
    ax.set_title("bars: lesion-wise Dice; dots: standard Dice (no-ET stratum: ET standard Dice undefined)")
    save(fig, "a4_strata")

    # 5. calibration (brain voxels)
    F["calibration"] = {}
    fig, axes = plt.subplots(1, 3, figsize=(8, 2.4), gridspec_kw={"wspace": 0.3})
    for i, (ax, region) in enumerate(zip(axes, REGIONS)):
        n, sp, sy = cal[i, :, 0], cal[i, :, 1], cal[i, :, 2]
        keep = n > 0
        conf_b, acc_b = sp[keep] / n[keep], sy[keep] / n[keep]
        ece = float(np.sum(n[keep] / n.sum() * np.abs(acc_b - conf_b)))
        fg = slice(1, None)  # excluding the p < 0.05 bin (almost all background)
        n2 = n[fg]; k2 = n2 > 0
        ece_fg = float(np.sum(n2[k2] / n2.sum() * np.abs(sy[fg][k2] / n2[k2] - sp[fg][k2] / n2[k2])))
        fp_total, fn_total = float((n[10:] - sy[10:]).sum()), float(sy[:10].sum())
        F["calibration"][region] = {"ECE_brain": ece, "ECE_p>=0.05": ece_fg,
                                    "share_FP_voxels_with_p>=0.9": float((n[18:] - sy[18:]).sum() / fp_total),
                                    "share_FN_voxels_with_p<0.1": float(sy[:2].sum() / fn_total),
                                    "wrong_rate_p>=0.9": float((n[18:] - sy[18:]).sum() / n[18:].sum()),
                                    "wrong_rate_p<0.1": float(sy[:2].sum() / n[:2].sum())}
        ax.plot([0, 1], [0, 1], ls=":", color="grey"); ax.plot(conf_b, acc_b, marker="o", ms=3, color="k")
        ax.set_title(f"{region}: ECE {ece:.4f} (p>=0.05: {ece_fg:.3f})", fontsize=8); ax.set_xlabel("mean predicted probability")
    axes[0].set_ylabel("observed frequency")
    save(fig, "a5_calibration")

    # 6. complementarity
    F["complementarity"] = {}
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.4))
    for ax, region in zip(axes, REGIONS):
        valid = scans[scans[f"{region}_volume"] > 0]
        diffs = np.stack([valid[f"{region}_vit_s{s}_Dice"] - valid[f"{region}_Dice"] for s in SEEDS])
        better, worse = int(((diffs > 0.01).sum(0) >= 2).sum()), int(((diffs < -0.01).sum(0) >= 2).sum())
        vit_mean = np.mean([valid[f"{region}_vit_s{s}_Dice"] for s in SEEDS], axis=0)
        les = lesions[(lesions.region == region) & lesions.counted]
        vit_found = sum(les[f"vit_s{s}_detected"].astype(int) for s in SEEDS) >= 2
        c = comps[comps.region == region]
        F["complementarity"][region] = {
            "scans": int(len(valid)), "vit_better_scans": better, "vit_worse_scans": worse,
            "oracle_best_of_two_mean_dice": float(np.maximum(valid[f"{region}_Dice"], vit_mean).mean()),
            "nnunet_mean_dice": float(valid[f"{region}_Dice"].mean()), "vit_mean_dice": float(vit_mean.mean()),
            "lesions_missed_by_nnunet_found_by_vit": int((~les.nnunet_detected & vit_found).sum()),
            "lesions_found_by_nnunet_missed_by_vit": int((les.nnunet_detected & ~vit_found).sum()),
            "nnunet_FP_components": int(c.is_fp.sum()),
            "nnunet_FP_components_without_vit_support": int((c.is_fp & (c.vit_majority_overlap == 0)).sum()),
            "nnunet_TP_components": int((~c.is_fp).sum()),
            "nnunet_TP_components_without_vit_support": int((~c.is_fp & (c.vit_majority_overlap == 0)).sum())}
        ax.scatter(valid[f"{region}_Dice"], vit_mean, s=4, color="k")
        ax.plot([0, 1], [0, 1], ls=":", color="grey"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_title(f"{region}: ViT better {better} / worse {worse}", fontsize=8); ax.set_xlabel("nnU-Net Dice")
    axes[0].set_ylabel("ViT base Dice (mean of 3 seeds)")
    save(fig, "a6_complementarity")

    # 7. examples by the pre-written rule
    F["examples"] = {}
    types = {part: max(REGIONS, key=lambda r: F["error_types"]["all"][r][part]) for part in PARTS}
    picks = []
    for part, region in types.items():
        top = scans[scans[f"{region}_volume"] > 0].nlargest(3, f"{region}_loss_{part}")
        F["examples"][f"{part} ({region})"] = [{"case": r.case, "loss": float(getattr(r, f"{region}_loss_{part}")),
                                                "slice": int(getattr(r, f"{region}_slice_{part}"))} for r in top.itertuples()]
        picks += [(f"{PART_NAMES[part]} ({region})", region, r.case, int(getattr(r, f"{region}_slice_{part}"))) for r in top.itertuples()]
    swap = (scans.conf_ET_as_NCR + scans.conf_NCR_as_ET) / scans.TC_volume.clip(lower=1)
    top = scans.assign(swap=swap).nlargest(3, "swap")
    F["examples"]["ET<->NCR swap (ET)"] = [{"case": r.case, "swapped_share_of_TC": float(r.swap), "slice": int(r.slice_ET_NCR_swap)} for r in top.itertuples()]
    picks += [("ET<->NCR swap (ET)", "ET", r.case, int(r.slice_ET_NCR_swap)) for r in top.itertuples()]
    fig, axes = plt.subplots(len(picks) // 3, 3, figsize=(6.6, 2.2 * len(picks) // 3))
    for ax, (title, region, case, z) in zip(axes.ravel(), picks):
        entry = np.load(CACHE / f"{case}.npz"); i = REGIONS.index(region)
        gt, pr = unpack(entry, "truth")[i][:, :, z], unpack(entry, "nnunet")[i][:, :, z]
        image = np.load(IMAGES / f"{case}.npy")[3 if region == "WT" else 1][:, :, z]
        ax.imshow(image.T, cmap="gray", origin="lower")
        overlay = np.zeros((*gt.T.shape, 4)); overlay[(pr & ~gt).T] = (0.84, 0.15, 0.16, 0.7); overlay[(gt & ~pr).T] = (0.12, 0.47, 0.71, 0.7)
        ax.imshow(overlay, origin="lower")
        if gt.any():
            ax.contour(gt.T, levels=[0.5], colors="#2ca02c", linewidths=0.6, origin="lower")
        ax.set_title(f"{title}\n{case.replace('BraTS-GLI-', '')}, z={z}", fontsize=6.5); ax.axis("off")
    fig.suptitle("green: truth contour; red: nnU-Net FP; blue: nnU-Net FN (region in brackets)", fontsize=7, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    save(fig, "a7_examples")

    (BASE / "findings.json").write_text(json.dumps(F, indent=2, default=float) + "\n")
    print(json.dumps(F, indent=1, default=float)[:20000])


if __name__ == "__main__":
    main()
