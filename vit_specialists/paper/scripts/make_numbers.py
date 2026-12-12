"""Write paper/numbers.tex (one LaTeX macro per number) and paper/numbers_provenance.json from the result files.

  python3 paper/scripts/make_numbers.py

Every number in the paper is a macro defined here; nothing is typed by hand. Each macro records its source file(s) and
their SHA-256 in numbers_provenance.json. A number whose source does not exist yet (B24 test, SegMamba, HD95/lesion-wise
rescoring of our models, statistical tests) is a placeholder macro that renders as a bold TBD; rerunning this script after
those runs fills it in. stdlib only.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import statistics
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
VIT = PAPER.parent
B16 = VIT.parent / "b16_champion"
PM = VIT / "results/proposed_method"
BL = VIT / "results/baselines"
REGIONS = ("ET", "TC", "WT")
TIERS = {"a": "(a) ViT base alone", "b": "(b) B9* + ViT base", "c": "(c) B22"}
DIGITS = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"}

MACROS: dict[str, str] = {}
PROV: dict[str, dict] = {}
_HASH: dict[Path, str] = {}


def sha(path: Path) -> str:
    if path not in _HASH:
        _HASH[path] = hashlib.sha256(path.read_bytes()).hexdigest()
    return _HASH[path]


def macro_name(*parts) -> str:
    name = "".join(str(p) for p in parts)
    name = "".join(DIGITS.get(ch, ch) for ch in name)
    name = re.sub(r"[^A-Za-z]", "", name)
    if name in MACROS:
        raise SystemExit(f"duplicate macro {name}")
    return name


def macro_name_existing(parts) -> str:
    """Name of a macro already defined by put() (same spelling rules as macro_name, without the duplicate check)."""
    return re.sub(r"[^A-Za-z]", "", "".join(DIGITS.get(ch, ch) for ch in "".join(str(p) for p in parts)))


def put(name_parts, value, sources, fmt="{:.4f}", note=""):
    name = macro_name(*name_parts)
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        MACROS[name] = r"\textbf{TBD}"
        PROV[name] = {"value": None, "status": "TBD", "sources": [str(s.relative_to(VIT.parent)) for s in sources], "note": note}
        return
    text = fmt.format(value) if not isinstance(value, str) else value
    if not isinstance(value, str):
        text = minus(text)
    MACROS[name] = text
    PROV[name] = {"value": value, "text": text, "note": note,
                  "sources": {str(s.relative_to(VIT.parent)): sha(s) for s in sources}}


def minus(text: str) -> str:
    """A leading '-' typeset in text mode is a hyphen; make it a true minus sign (works in text and math mode)."""
    return r"\ensuremath{-}" + text[1:] if text.startswith("-") else text


def ptex(p: float) -> str:
    """Format string for a p-value: 2 significant digits, LaTeX scientific notation below 0.001."""
    if p >= 1e-3:
        return "{:.2g}"
    mant, exp = f"{p:.0e}".split("e")
    return f"${mant}\\times 10^{{{{{int(exp)}}}}}$"


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def csv_rows(path: Path):
    return list(csv.DictReader(path.open())) if path.exists() else None


def main():
    b22 = PM / "b22_vit_cnn_fusion/run_001_nomae/summary.json"
    b23v = PM / "b23_seed_replicates/validation/summary.json"
    b23t = PM / "b23_seed_replicates/test/summary.json"
    b22t = PM / "b22_test/run_001/summary.json"
    diag = PM / "b21_vit_base_nomae/run_001/fusion_diagnostic/summary.json"
    V22, V23, T23, T22 = load(b22), load(b23v), load(b23t), load(b22t)

    # ---- split
    cfg = PM / "b21_vit_base_nomae/run_001/config.json"; C = load(cfg)
    put(("NTrain",), C["train_scans"], [cfg], "{:d}")
    put(("SplitShaShort",), C["split_sha256"][:12], [cfg], "{}")
    put(("NVal",), V23["validation_scans"], [b23v], "{:d}")
    put(("NTest",), T23["test_scans"], [b23t], "{:d}")

    # ---- main table: standard Dice, validation (V) and test (T)
    for split, S, src in (("Val", V23, b23v), ("Test", T23, b23t)):
        for key, tier in TIERS.items():
            for r in (*REGIONS, "Mean"):
                m = S["mean_std"][tier][r]
                put(("Tier", key.upper(), split, r), m["mean"], [src])
                put(("Tier", key.upper(), split, r, "Std"), m["std"], [src])
                for seed, v in zip((3, 4, 5), m["per_seed"]):
                    put(("Tier", key.upper(), split, r, "Seed", seed), v, [src])
    for r in (*REGIONS, "Mean"):
        put(("BSixteen", "Val", r), V22["table"]["B16 (champion)"][r], [b22])
        put(("BSixteen", "Test", r), T23["B16_reference"][r], [b23t])
        put(("BNineStar", "Val", r), V22["table"]["B9*"][r], [b22])
        put(("BFourteen", "Val", r), V22["table"]["B14"][r], [b22])
        put(("ViTSpecialists", "Val", r), V22["table"]["ViT specialists (alone)"][r], [b22])
        put(("BTwentyTwo", "Val", r), V22["table"]["B22 (primary)"][r], [b22])
        put(("BTwentyTwo", "Test", r), T22["scores"]["B22"][r], [b22t])

    # ---- B24 baselines and rescored own models: validation (STOP 2 table) and the one-shot test (b24_test/summary.json)
    stop2 = BL / "b24_val/stop2_validation_table.json"; ST = load(stop2)
    b24t = BL / "b24_test/summary.json"; BT = load(b24t)
    BT = BT if BT and BT.get("status") == "completed" else None
    rows = {"NnUNet": "nnunet_primary", "NnUNetNoTTA": "nnunet_notta", "NnUNetFinal": "nnunet_final", "SegMamba": "segmamba_primary"}
    test_name = {"NnUNet": "nnU-Net primary", "SegMamba": "SegMamba primary", "SegMambaSelected": "SegMamba selected (epoch 1000)",
                 "NnUNetViT": "nnU-Net + ViT", "SegMambaViT": "SegMamba + ViT", "BSixteen": "B16", "TierA": "Tier (a)",
                 "TierB": "Tier (b)", "TierC": "Tier (c)"}
    val_name = {"BSixteen": "B16", "TierA": "Tier (a)", "TierB": "Tier (b)", "TierC": "Tier (c)",
                "SegMambaSelected": "SegMamba whole-scan selected (epoch 1000)"}

    def test_entry(macro, key):
        e = BT["table"][test_name[macro]] if BT and macro in test_name else None
        if e is None:
            return None
        if key == "Mean_HD95":
            return {"mean": statistics.fmean(e[f"{r}_HD95"]["mean"] for r in REGIONS), "std": None}
        return e[key]

    def put_test(macro, with_std=False):
        for r in (*REGIONS, "Mean"):
            e = test_entry(macro, f"{r}_Dice"); put((macro, "Test", r), e["mean"] if e else None, [b24t])
            if with_std:
                put((macro, "Test", r, "Std"), e["std"] if e else None, [b24t])
            e = test_entry(macro, f"{r}_HD95"); put((macro, "Test", r, "HDNinetyFive"), e["mean"] if e else None, [b24t], "{:.2f}")
        for r in REGIONS:
            e = test_entry(macro, f"{r}_LW_Dice"); put((macro, "Test", r, "LWDice"), e["mean"] if e else None, [b24t])
            e = test_entry(macro, f"{r}_LW_HD95"); put((macro, "Test", r, "LWHD"), e["mean"] if e else None, [b24t], "{:.1f}")
        e = test_entry(macro, "Mean_LW_Dice"); put((macro, "Test", "Mean", "LWDice"), e["mean"] if e else None, [b24t])

    for macro, row in rows.items():
        path = BL / "b24_val" / row / "summary.json"; S = load(path)
        for r in (*REGIONS, "Mean"):
            put((macro, "Val", r), S[f"{r}_Dice"] if S else None, [path])
            put((macro, "Val", r, "HDNinetyFive"), S[f"{r}_HD95"] if S else None, [path], "{:.2f}")
        lw = BL / "b24_val" / row / "lesionwise.csv"; L = csv_rows(lw)
        for r in REGIONS:
            put((macro, "Val", r, "LWDice"), statistics.fmean(float(x[f"{r}_LW_Dice"]) for x in L) if L else None, [lw])
            put((macro, "Val", r, "LWHD"), statistics.fmean(float(x[f"{r}_LW_HD95"]) for x in L) if L else None, [lw], "{:.1f}")
        if macro in test_name:
            put_test(macro)
        else:  # not a pre-declared test row (validation reference rows only)
            for r in (*REGIONS, "Mean"):
                put((macro, "Test", r), "--", [b24t]); put((macro, "Test", r, "HDNinetyFive"), "--", [b24t])
            for r in REGIONS:
                put((macro, "Test", r, "LWDice"), "--", [b24t]); put((macro, "Test", r, "LWHD"), "--", [b24t])
    put_test("SegMambaSelected")
    for macro, base in (("NnUNetViT", "nnunet"), ("SegMambaViT", "segmamba")):
        path = BL / "b24_val" / f"fusion_{base}_vit.json"; S = load(path)
        for r in (*REGIONS, "Mean"):
            put((macro, "Val", r), S["mean_std"][f"{r}_Dice"]["mean"] if S else None, [path])
            put((macro, "Val", r, "Std"), S["mean_std"][f"{r}_Dice"]["std"] if S else None, [path])
            put((macro, "Val", r, "HDNinetyFive"), S["mean_std"][f"{r}_HD95"]["mean"] if S else None, [path], "{:.2f}")
        for r in REGIONS:
            put((macro, "Val", r, "LWDice"), S["mean_std"][f"{r}_LW_Dice"]["mean"] if S else None, [path])
            put((macro, "Val", r, "LWHD"), S["mean_std"][f"{r}_LW_HD95"]["mean"] if S else None, [path], "{:.1f}")
        put((macro, "Params"), S["cost"]["params"] / 1e6 if S else None, [path], "{:.1f}")
        put((macro, "SecPerScan"), S["cost"]["s_per_scan"] if S else None, [path], "{:.2f}")
        put_test(macro, with_std=True)
    # our models rescored (B24 addendum 09): validation from the STOP 2 table, test from the B24 test
    for key in ("BSixteen", "TierA", "TierB", "TierC"):
        e = ST["rows"][val_name[key]] if ST else None
        for r in REGIONS:
            put((key, "Val", r, "HDNinetyFive"), e[f"{r}_HD95"]["mean"] if e else None, [stop2], "{:.2f}")
            put((key, "Val", r, "LWDice"), e[f"{r}_LW_Dice"]["mean"] if e else None, [stop2])
            put((key, "Val", r, "LWHD"), e[f"{r}_LW_HD95"]["mean"] if e else None, [stop2], "{:.1f}")
        put((key, "Val", "Mean", "HDNinetyFive"), statistics.fmean(e[f"{r}_HD95"]["mean"] for r in REGIONS) if e else None, [stop2], "{:.2f}")
        put((key, "Val", "Mean", "LWDice"), e["Mean_LW_Dice"]["mean"] if e else None, [stop2])
        for r in REGIONS:
            t = test_entry(key, f"{r}_HD95"); put((key, "Test", r, "HDNinetyFive"), t["mean"] if t else None, [b24t], "{:.2f}")
            t = test_entry(key, f"{r}_LW_Dice"); put((key, "Test", r, "LWDice"), t["mean"] if t else None, [b24t])
            t = test_entry(key, f"{r}_LW_HD95"); put((key, "Test", r, "LWHD"), t["mean"] if t else None, [b24t], "{:.1f}")
        t = test_entry(key, "Mean_HD95"); put((key, "Test", "Mean", "HDNinetyFive"), t["mean"] if t else None, [b24t], "{:.2f}")
        t = test_entry(key, "Mean_LW_Dice"); put((key, "Test", "Mean", "LWDice"), t["mean"] if t else None, [b24t])
    # pre-declared Wilcoxon families on test (standard Dice; Holm within family): every median and Holm p as a macro
    fam_key = {"1: ours vs baselines": "One", "2: fusion vs its baseline": "Two", "3: fusion vs ours": "Three"}
    short = {"nnU-Net primary": "NnUNet", "SegMamba primary": "SegMamba", "nnU-Net + ViT": "NnUNetViT", "SegMamba + ViT": "SegMambaViT",
             "Tier (b)": "TierB", "Tier (c)": "TierC"}
    holm_rows = []  # supplement table S1: every pre-declared test (generated rows)
    for fam, tag in fam_key.items():
        tests = BT["tests"][fam] if BT else []
        for t in tests:
            stem = ("Test", short[t["a"]], "vs", short[t["b"]], t["region"])
            put(stem + ("Median",), t["median_difference"], [b24t], "{:+.4f}")
            put(stem + ("PHolm",), t["p_holm"], [b24t], ptex(t["p_holm"]))
            put(stem + ("PRaw",), t["p_raw"], [b24t], ptex(t["p_raw"]))
            put(stem + ("Scans",), t["scans"], [b24t], "{:d}")
            holm_rows.append(f"{fam[0]} & {t['a']} vs.\\ {t['b']} & {t['region']} & \\{macro_name_existing(stem + ('Median',))} & "
                             f"\\{macro_name_existing(stem + ('PRaw',))} & \\{macro_name_existing(stem + ('PHolm',))} \\\\")
        if tests:
            holm_rows.append(r"\midrule")
        sig = sum(t["p_holm"] < 0.05 for t in tests)
        put(("HolmFamily", tag, "Summary"), f"{sig} of {len(tests)} significant after Holm" if tests else None, [b24t])
    if holm_rows and holm_rows[-1] == r"\midrule":
        holm_rows.pop()
    (PAPER / "tables").mkdir(exist_ok=True)
    (PAPER / "tables/holm_table.tex").write_text("% generated by paper/scripts/make_numbers.py -- do not edit\n"
        + ("\n".join(holm_rows) if holm_rows else r"\multicolumn{6}{c}{\textbf{TBD}} \\") + "\n\\bottomrule\n")
    if BT:
        tb = BT["table"]
        for macro, base in (("NnUNet", "nnU-Net primary"), ("SegMamba", "SegMamba primary")):
            fused = tb[f"{base.split(' ')[0]} + ViT"]
            gains = [f - b for f, b in zip(fused["Mean_Dice"]["per_seed"], [tb[base]["Mean_Dice"]["mean"]] * 3)]
            put(("Gain", macro, "Test"), statistics.fmean(gains), [b24t], "{:+.4f}")
            put(("Gain", macro, "Test", "Std"), statistics.stdev(gains), [b24t], "{:.4f}")
            put(("Gain", macro, "Test", "LWDice"), fused["Mean_LW_Dice"]["mean"] - tb[base]["Mean_LW_Dice"]["mean"], [b24t], "{:+.4f}")

    # ---- lesion-wise FP component counts (validation): nnU-Net vs nnU-Net + ViT (mean over seeds)
    lw_nn = BL / "b24_val/nnunet_primary/lesionwise.csv"; L = csv_rows(lw_nn)
    for r in REGIONS:
        put(("NnUNetVal", r, "FPCount"), sum(int(x[f"{r}_LW_FP"]) for x in L) if L else None, [lw_nn], "{:d}")
        paths = [BL / f"b24_val/fusion_nnunet_vit_seed{s}/lesionwise.csv" for s in (3, 4, 5)]
        if all(q.exists() for q in paths):
            counts = [sum(int(x[f"{r}_LW_FP"]) for x in csv_rows(q)) for q in paths]
            put(("NnUNetViTVal", r, "FPCount"), statistics.fmean(counts), paths, "{:.0f}")
            put(("NnUNetViTVal", r, "FPCountRange"), f"{min(counts)}--{max(counts)}", paths, "{}")
        else:
            put(("NnUNetViTVal", r, "FPCount"), None, paths); put(("NnUNetViTVal", r, "FPCountRange"), None, paths)

    # ---- the key quantity: gain from adding the ViT, per base model (validation)
    put(("GainBNineStar", "Val"), V23["mean_std"][TIERS["b"]]["Mean"]["mean"] - V22["table"]["B9*"]["Mean"], [b23v, b22])
    fusion = load(BL / "b24_val/fusion_nnunet_vit.json"); prim = load(BL / "b24_val/nnunet_primary/summary.json")
    if fusion and prim:
        gains = [v - prim["Mean_Dice"] for v in fusion["mean_std"]["Mean_Dice"]["per_seed"]]
        put(("GainNnUNet", "Val"), statistics.fmean(gains), [BL / "b24_val/fusion_nnunet_vit.json", BL / "b24_val/nnunet_primary/summary.json"], "{:+.4f}")
        put(("GainNnUNet", "Val", "Std"), statistics.stdev(gains), [BL / "b24_val/fusion_nnunet_vit.json"])
    fusion = load(BL / "b24_val/fusion_segmamba_vit.json"); prim = load(BL / "b24_val/segmamba_primary/summary.json")
    if fusion and prim:
        gains = [v - prim["Mean_Dice"] for v in fusion["mean_std"]["Mean_Dice"]["per_seed"]]
        put(("GainSegMamba", "Val"), statistics.fmean(gains), [BL / "b24_val/fusion_segmamba_vit.json", BL / "b24_val/segmamba_primary/summary.json"], "{:+.4f}")
        put(("GainSegMamba", "Val", "Std"), statistics.stdev(gains), [BL / "b24_val/fusion_segmamba_vit.json"])
    else:
        put(("GainSegMamba", "Val"), None, [BL / "b24_val"], note="SegMamba pending")
    # ---- SegMamba decision-rule caveat (B24 post-hoc diagnostic 01, validation; NOT pre-declared): the scored SegMamba
    # row takes the argmax over labels, the fusion thresholds region probabilities at 0.5. Part of the fusion gain is the
    # rule change. rule part = region-rule row - scored row; ViT part = fusion mean - region-rule row.
    ph = BL / "b24_val/posthoc_segmamba_compare.json"; P = load(ph)
    if P:
        scored = P["rows"]["SegMamba scored (argmax label map; pre-declared)"]
        rule = P["rows"]["SegMamba region rule >= 0.5, no ViT (POST-HOC DIAGNOSTIC)"]
        fused = P["rows"]["SegMamba + ViT fusion, mean over seeds"]
        for key, label in (("Mean_Dice", "Dice"), ("Mean_LW_Dice", "LWDice")):
            put(("SegMambaRuleVal", label), rule[key], [ph])
            put(("SegMambaRulePart", label), rule[key] - scored[key], [ph], "{:+.4f}")
            put(("SegMambaViTPart", label), fused[key] - rule[key], [ph], "{:+.4f}")
            put(("SegMambaFusionTotal", label), fused[key] - scored[key], [ph], "{:+.4f}")
        for r in REGIONS:
            put(("SegMambaRulePart", r, "LWDice"), rule[f"{r}_LW_Dice"] - scored[f"{r}_LW_Dice"], [ph], "{:+.4f}")
        put(("SegMambaRuleShare", "LWDice"), 100 * (rule["Mean_LW_Dice"] - scored["Mean_LW_Dice"]) / (fused["Mean_LW_Dice"] - scored["Mean_LW_Dice"]), [ph], "{:.0f}")
    else:
        for name in ("SegMambaRuleVal", "SegMambaRulePart", "SegMambaViTPart", "SegMambaFusionTotal"):
            for label in ("Dice", "LWDice"):
                put((name, label), None, [ph], note="post-hoc diagnostic pending")
    # ---- B28 (pre-declared, validation): scan-level failure detection. D1 = pairwise Dice among the 5 nnU-Net folds
    # (Zenk et al. 2025), D2 = nnU-Net vs ViT (seeds 3/4/5), D3 = their average. Claim D2 < D1 in AURC: not supported.
    b28 = VIT / "results/b28_failure_detection/b28_results.json"; R28 = load(b28)
    if R28:
        M = R28["metrics"]
        put(("FailDetSupportedRegions",), R28["claim_supported_regions"], [b28], "{:d}")
        put(("FailDetScans",), R28["scans"], [b28], "{:d}")
        put(("FailDetPatients",), R28["patients"], [b28], "{:d}")
        for r in REGIONS:
            put(("FailDet", r, "Failures"), R28["counts"][r]["failures_dice<0.80"], [b28], "{:d}")
            put(("FailDet", r, "Random"), M[f"{r}/random"]["estimate"], [b28])
            for k, name in (("D1", "DOne"), ("D2", "DTwo"), ("D3", "DThree")):
                put(("FailDet", r, name, "AURC"), M[f"{r}/{k}/AURC"]["estimate"], [b28])
                put(("FailDet", r, name, "AUROC"), M[f"{r}/{k}/AUROC@0.80"]["estimate"], [b28], "{:.2f}")
            t = next(x for x in R28["claim_D2_beats_D1"] if x["region"] == r)
            put(("FailDet", r, "Delta"), t["delta_AURC_D2_minus_D1"], [b28], "{:+.4f}")
            put(("FailDet", r, "DeltaLo"), t["ci95"][0], [b28], "{:+.4f}")
            put(("FailDet", r, "DeltaHi"), t["ci95"][1], [b28], "{:+.4f}")
            put(("FailDet", r, "PHolm"), t["p_holm"], [b28], "{:.2f}")
            # exploratory only (secondary target, no test): lesion-wise AURC
            put(("FailDet", r, "LWDOne"), M[f"{r}/D1/AURC_lesionwise"]["estimate"], [b28], "{:.3f}")
            put(("FailDet", r, "LWDTwo"), M[f"{r}/D2/AURC_lesionwise"]["estimate"], [b28], "{:.3f}")
    else:
        put(("FailDetSupportedRegions",), None, [b28], note="B28 pending")
    put(("GainBSixteenTierB", "Test"), T23["mean_std"][TIERS["b"]]["Mean"]["mean"] - T23["B16_reference"]["Mean"], [b23t], "{:+.4f}")

    # ---- ablations: MAE vs no MAE (validation), specialists vs base
    put(("BaseMAEVal", "Mean"), V22["base_selection"]["base_mean_dice"]["mae"], [b22])
    put(("BaseNoMAEVal", "Mean"), V22["base_selection"]["base_mean_dice"]["nomae"], [b22])
    put(("MAEGain", "Val"), V22["base_selection"]["base_mean_dice"]["mae"] - V22["base_selection"]["base_mean_dice"]["nomae"], [b22], "{:+.4f}")
    mae = load(PM / "b21_mae/run_001/summary.json")
    put(("MAEGPUHours",), mae["gpu_hours"], [PM / "b21_mae/run_001/summary.json"], "{:.1f}")
    put(("SpecGainCTier", "Test"), T23["mean_std"][TIERS["c"]]["Mean"]["mean"] - T23["mean_std"][TIERS["b"]]["Mean"]["mean"], [b23t], "{:+.4f}")
    put(("SpecGainCTier", "Val"), V23["mean_std"][TIERS["c"]]["Mean"]["mean"] - V23["mean_std"][TIERS["b"]]["Mean"]["mean"], [b23v], "{:+.4f}")
    put(("TierBOverBSixteen", "Test", "Mean"), T23["mean_std"][TIERS["b"]]["Mean"]["mean"] - T23["B16_reference"]["Mean"], [b23t], "{:+.4f}")
    for r in REGIONS:
        put(("TierBOverBSixteen", "Test", r), T23["mean_std"][TIERS["b"]][r]["mean"] - T23["B16_reference"][r], [b23t], "{:+.4f}")

    # ---- error correlation (validation, per-scan Dice, Pearson r): ViT base vs B9*, B14 vs B9* (ET)
    per = PM / "b21_vit_base_nomae/run_001/fusion_diagnostic/per_case_fusion_dice.csv"
    rows_ = csv_rows(per)
    def pearson(x, y):
        pairs = [(a, b) for a, b in zip(x, y) if math.isfinite(a) and math.isfinite(b)]
        xs, ys = [a for a, _ in pairs], [b for _, b in pairs]
        mx, my = statistics.fmean(xs), statistics.fmean(ys)
        cov = sum((a - mx) * (b - my) for a, b in pairs)
        return cov / math.sqrt(sum((a - mx) ** 2 for a in xs) * sum((b - my) ** 2 for b in ys))
    for r in REGIONS:
        x = [float(row[f"B9* | {r}"]) for row in rows_]; y = [float(row[f"ViT base (no MAE) | {r}"]) for row in rows_]
        put(("CorrViTBNineStar", r), pearson(x, y), [per], "{:.2f}")
    x = [float(row["B9* | ET"]) for row in rows_]; y = [float(row["B14 (ET) + B9* (TC, WT) | ET"]) for row in rows_]
    put(("CorrBFourteenBNineStar", "ET"), pearson(x, y), [per], "{:.2f}")

    # ---- cost
    put(("ParamsViTBase",), V23["params"]["base"] / 1e6, [b23v], "{:.1f}")
    put(("ParamsBNineStar",), V23["params"]["B9*"] / 1e6, [b23v], "{:.1f}")
    put(("ParamsBFourteen",), V23["params"]["B14"] / 1e6, [b23v], "{:.1f}")
    for key, tier in TIERS.items():
        c = V23["cost"][tier]
        put(("Tier", key.upper(), "Params"), c["params"] / 1e6, [b23v], "{:.1f}")
        put(("Tier", key.upper(), "SecPerScan"), c["s_per_scan"], [b23v], "{:.2f}")
        put(("Tier", key.upper(), "GPUHours"), c["training_gpu_hours"]["mean"], [b23v], "{:.1f}")
    cb, cc = V23["cost"][TIERS["b"]], V23["cost"][TIERS["c"]]
    put(("CostRatioParamsCB",), cc["params"] / cb["params"], [b23v], "{:.1f}")
    put(("CostRatioSecCB",), cc["s_per_scan"] / cb["s_per_scan"], [b23v], "{:.1f}")
    put(("CostRatioGPUCB",), cc["training_gpu_hours"]["mean"] / cb["training_gpu_hours"]["mean"], [b23v], "{:.1f}")
    timing = BL / "b24_val/nnunet_primary/timing.json"; T = load(timing)
    put(("NnUNetParams",), T["params"] / 1e6, [timing], "{:.1f}")
    put(("NnUNetSecPerScan",), T["s_per_scan_excl_first2"], [timing], "{:.2f}")
    put(("NnUNetPeakMem",), T["peak_gpu_mem_gib"], [timing], "{:.1f}")
    gh = BL / "b24_training_gpu_hours.json"; G = load(gh)  # summed per-epoch times from the training logs
    put(("NnUNetGPUHours",), G["nnunet_primary"]["gpu_hours"] if G else None, [gh], "{:.1f}")
    put(("SegMambaGPUHours",), G["segmamba_primary"]["gpu_hours"] if G else None, [gh], "{:.1f}")
    timing = BL / "b24_val/segmamba_primary/timing.json"; T = load(timing)
    put(("SegMambaParams",), T["params"] / 1e6 if T else None, [timing], "{:.1f}")
    put(("SegMambaSecPerScan",), T["s_per_scan_excl_first2"] if T else None, [timing], "{:.2f}")
    put(("SegMambaPeakMem",), T["peak_gpu_mem_gib"] if T else None, [timing], "{:.1f}")


    # ---- B1 (B25, pre-declared): lesion-level post-processing of nnU-Net. Validation = out-of-fold (patient-grouped CV,
    # the main result); test = one pre-declared run on the previously opened 255-scan test split (secondary).
    b1v = VIT / "results/b25_b1/val/b1_val_table.json"; b1t = VIT / "results/b25_b1/test/b1_test_table.json"
    B1 = {"Val": (load(b1v), b1v), "Test": (load(b1t), b1t)}
    B1_ROWS = ["R0_nnunet_primary", "R1_size_thresholds", "R2_fold_uncertainty", "R3_fold_ensemble", "R4_cross_arch",
               "R5_within_arch", "R6_vit_only", "R7_fixed_threshold", "R8_resencl", "R9_resencl_b1"]
    for split, (D, src) in B1.items():
        for row in B1_ROWS:
            tag = row.split("_")[0]
            e = D["rows"].get(row) if D else None
            put(("BOne", split, tag, "MeanLW"), e["Mean_LW_Dice"] if e else None, [src])
            put(("BOne", split, tag, "MeanDice"), e["Mean_Dice"] if e else None, [src])
            for r in REGIONS:
                put(("BOne", split, tag, r, "LW"), e[f"{r}_LW_Dice"] if e else None, [src])
        best = max(B1_ROWS, key=lambda n: D["rows"][n]["Mean_LW_Dice"]) if D else None
        put(("BOne", split, "BestRow"), best.split("_")[0] if best else None, [src], "{}",
            note="row with the highest mean lesion-wise Dice among R0-R9")
        tests = (D.get("tests") or D.get("tests_provisional_unadjusted")) if D else []
        claim_tag = {"1: R4 > R1": "ClaimOne", "2: R4 > R5": "ClaimTwo", "4: R9 vs R8": "ClaimFour"}
        for t in tests:
            c = claim_tag[t["claim"]]
            put(("BOne", split, c, t["region"], "Diff"), t["mean_difference"], [src], "{:+.4f}")
            put(("BOne", split, c, t["region"], "PHolm"), t["p_holm9"], [src], ptex(t["p_holm9"]))
        for c in ("ClaimOne", "ClaimTwo"):
            ps = [t["p_holm9"] for t in tests if claim_tag[t["claim"]] == c]
            put(("BOne", split, c, "MinPHolm"), min(ps) if ps else None, [src], ptex(min(ps)) if ps else "{}",
                note="smallest Holm-adjusted p over ET, TC, WT")
        for r in REGIONS:
            put(("BOne", split, "ClaimThree", r), D["claim3_R4_minus_R0_standard_Dice"][r] if D else None, [src], "{:+.4f}")
        put(("BOne", split, "ClaimThreeHolds"), ("holds" if D["claim3_holds"] else "fails") if D else None, [src], "{}")
    put(("BOneTestScans",), int(re.search(r"(\d+) scans", B1["Test"][0]["status"]).group(1)) if B1["Test"][0] else None,
        [b1t], "{:d}", note="parsed from the table's status line")

    # ---- B26 official validation (organiser-scored, 219 hidden-label scans, nested label maps): lesion-wise Dice and
    # HD95 as copied from the Synapse dashboard into scores/<submission>/submission.json. A row is filled only when all
    # of its submissions have returned (all three seeds for seeded rows); otherwise it stays a visible TBD.
    b26 = VIT / "results/b26_official_validation/scores"
    off_rows = [("NnUNet", "nnU-Net primary", ["01_nnunet_primary"]), ("BSixteen", "B16", ["03_b16"]),
                ("TierA", "(a) ViT base", ["04_tier_a_seed3", "09_tier_a_seed4", "10_tier_a_seed5"]),
                ("TierB", "(b) B9* + ViT base", ["02_tier_b_seed3", "07_tier_b_seed4", "08_tier_b_seed5"]),
                ("TierC", "(c) B22", ["05_tier_c_seed3", "11_tier_c_seed4", "12_tier_c_seed5"]),
                ("NnUNetViT", "nnU-Net + ViT", ["06_nnunet_vit_seed3", "13_nnunet_vit_seed4", "14_nnunet_vit_seed5"])]
    # B26 slot 15 (B1 R4) was withdrawn by B1 addendum 04 (2026-12-06): 14 submissions, no B1 row (B26 addendum 05)
    keys = [(f"LesionWise_Dice_{r}", r, "LWDice", "{:.3f}") for r in REGIONS] + \
           [(f"LesionWise_Hausdorff95_{r}", r, "LWHD", "{:.1f}") for r in REGIONS]
    off_tex, returned, total, cases = [], 0, 0, set()
    for macro, label, subs in off_rows:
        paths = [b26 / s / "submission.json" for s in subs]
        got = [load(p) for p in paths if p.exists()]
        got = [g for g in got if g and g.get("scores")]
        returned += len(got); total += len(subs)
        cells = []
        for key, r, kind, f in keys:
            name = ("OffVal", macro, r, kind)
            if len(got) == len(subs):
                vals = [g["scores"][key] for g in got]
                cases |= {g["scores"]["cases_evaluated"] for g in got}
                text = f.format(statistics.fmean(vals))
                if len(vals) > 1:
                    text += r"{\scriptsize$\pm$" + f.format(statistics.stdev(vals)) + "}"
                put(name, text, [p for p in paths if p.exists()], "{}", note="mean (+- std over seeds) of the dashboard values")
            else:
                put(name, None, paths, note=f"{len(got)} of {len(subs)} submissions returned")
            cells.append("\\" + macro_name_existing(name))
        off_tex.append(f"{label} & " + " & ".join(cells) + r" \\")
    files = sorted(b26.glob("*/submission.json"))
    put(("OffValScans",), cases.pop() if len(cases) == 1 else None, files, "{:d}", note="cases evaluated by the organisers")
    put(("OffValReturned",), returned, files, "{:d}"); put(("OffValSubmissions",), total, files, "{:d}")
    (PAPER / "tables").mkdir(exist_ok=True)
    (PAPER / "tables/official_table.tex").write_text("% generated by paper/scripts/make_numbers.py -- do not edit\n"
                                                     + "\n".join(off_tex) + "\n\\bottomrule\n")

    # ---- supplement table S2: label-map nesting effect (B26 addendum 03), generated from the diagnostic file
    nest = VIT / "results/b26_official_validation/nesting_diagnostic.json"; ND = load(nest)
    names = [("ours_b16", "B16")] + [(f"ours_tier_{t}_seed{s}", f"Tier ({t}), seed {s}") for t in "abc" for s in (3, 4, 5)] \
        + [(f"fusion_nnunet_vit_seed{s}", f"nnU-Net + ViT, seed {s}") for s in (3, 4, 5)]
    rows_tex = []
    if ND:
        for key, label in names:
            o = ND[key]
            fmt = lambda v, d: f"{0.0:.{d}f}" if round(v, d) == 0 else minus(f"{v:+.{d}f}")  # no "-0.000"
            mean = " & ".join(fmt(o[f'extension_{r}_mean_change'], 5) for r in REGIONS)
            worst = " & ".join(fmt(o[f'extension_{r}_worst_scan_change'], 3) for r in REGIONS)
            rows_tex.append(f"{label} & {o['non_nested_voxels']:,} & {o['scans_affected']} & {mean} & {worst} \\\\")
        PROV["table_S2_nesting"] = {"sources": {str(nest.relative_to(VIT.parent)): sha(nest)}, "rows": len(rows_tex)}
    else:
        rows_tex.append(r"\multicolumn{9}{c}{\textbf{TBD}} \\")
    (PAPER / "tables").mkdir(exist_ok=True)
    (PAPER / "tables/nesting_table.tex").write_text("% generated by paper/scripts/make_numbers.py -- do not edit\n"
        + "nnU-Net primary & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 \\\\\n" + "\n".join(rows_tex) + "\n\\bottomrule\n")

    lines = ["% generated by paper/scripts/make_numbers.py -- do not edit", ""]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(MACROS.items())]
    (PAPER / "numbers.tex").write_text("\n".join(lines) + "\n")
    (PAPER / "numbers_provenance.json").write_text(json.dumps(PROV, indent=1, default=float) + "\n")
    tbd = sum(1 for v in PROV.values() if v.get("status") == "TBD")
    print(f"{len(MACROS)} macros ({tbd} TBD) -> paper/numbers.tex")


if __name__ == "__main__":
    main()
