"""ONE-SHOT, PRE-DECLARED B1 test run (pre-declaration §2, §6-§8; addenda 04, 05; plan: results/b25_b1/b1_test_plan.md).
Rows R0-R9 on our 255-scan test split ("previously opened set"), with the models FROZEN in addendum 05 (fit on all 204
validation scans). Reuses the B24 test run's nnU-Net primary predictions. Nothing is fit or selected on test.

Sets: `check` = the first 8 validation scans (the B24 check scans) run through this exact pipeline, compared with the
stored validation intermediates; `test` = the 255 test scans (after the lock). T = results/b25_b1/<set>/.
`ref` (addendum 06) = the same 8 scans built only from STORED validation intermediates (B25 cache, folds_val,
resencl_val, val*/components.csv): the frozen decisions and R-rows that the `check` run must reproduce downstream.
Addendum 06 tolerances (GPU reruns are not bit-deterministic): rerun masks may differ by at most
max(10 voxels, 0.05% of the stored mask's voxels); the verifier's keep/remove decisions must be identical and every
R-row's per-scan Dice and lesion-wise Dice within 2e-3 of the `ref` rows.

b16 env:   setup | lock | assert-locked | stream --fold F --pred DIR | finalize | resencl --pred DIR | cache --chunk K |
           decide | score | report | refbase | downstream
bratsmetrics env:   features --chunk K | rows | lwcheck
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "b25"))
B1 = ROOT / "results/b25_b1"
B24W = ROOT / "baselines/b24_test_tmp"            # B24 records and nnU-Net primary predictions (check, test)
B24R = ROOT / "results/baselines/b24_test"
REGIONS = ("ET", "TC", "WT")
SEEDS = (3, 4, 5)
CHUNK = 32
ROWS = ["R0_nnunet_primary", "R1_size_thresholds", "R2_fold_uncertainty", "R3_fold_ensemble", "R4_cross_arch",
        "R5_within_arch", "R6_vit_only", "R7_fixed_threshold", "R8_resencl", "R9_resencl_b1"]
DECIDED = {"R1": "R1_size_thresholds", "R2": "R2_fold_uncertainty", "R4": "R4_cross_arch", "R5": "R5_within_arch",
           "R6": "R6_vit_only", "R7": "R7_fixed_threshold", "R9": "R9_resencl_b1"}
FERREIRA = {"WT": 250, "TC": 150, "ET": 100}
TOL = {"mask_voxels": 10, "mask_fraction": 5e-4, "fold_mean": 1e-3, "row_dice": 2e-3}  # addendum 06
FOLD_COLS = ("fold_prob_mean", "fold_overlap", "fold_std_mean")  # nnU-Net-base features that depend on the fold reruns
CACHE25 = ROOT / "results/b25_diagnosis/cache"


def T(which: str) -> Path:
    return B1 / {"check": "check8", "ref": "check8_ref", "test": "test"}[which]


def records(which: str) -> list[dict]:
    return json.loads((B24W / f"{'check' if which == 'ref' else which}_records.json").read_text())


def folds_dir(which: str) -> Path:
    return B1 / "folds_val" if which == "ref" else T(which) / "folds"


def mask_compare(mine: np.ndarray, stored: np.ndarray) -> dict:
    """Addendum 06: differing voxels vs max(10, 0.05% of the stored mask's voxels, all 3 region channels)."""
    n, size = int((mine != stored).sum()), int(stored.sum())
    return {"voxels_differing": n, "stored_mask_voxels": size, "fraction": n / max(size, 1),
            "allowed": max(TOL["mask_voxels"], TOL["mask_fraction"] * size), "ok": n <= max(TOL["mask_voxels"], TOL["mask_fraction"] * size)}


def ids(which: str) -> list[str]:
    return [r["scan_id"] for r in records(which)]


def chunk_ids(which: str, k: int) -> list[str]:
    return ids(which)[k * CHUNK:(k + 1) * CHUNK]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(value, indent=2, default=float) + "\n")


def packed(prefix: str, masks) -> dict:
    a = np.asarray(masks).astype(bool)
    return {f"{prefix}__shape": np.array(a.shape), f"{prefix}__bits": np.packbits(a.ravel())}


def unpack(entry, key: str) -> np.ndarray:
    shape = tuple(int(s) for s in entry[f"{key}__shape"])
    return np.unpackbits(entry[f"{key}__bits"], count=int(np.prod(shape))).reshape(shape).astype(bool)


# ----------------------------------------------------------------------------------------------------- setup / lock
CODE = ["b25/b1_test.py", "b25/b1_test_infer.py", "b25/b1_features.py", "b25/b1_verifier.py", "b25/b1_fold_stream.py",
        "b25/b25_analyze.py", "baselines/b24_lesionwise.py", "baselines/b24_fusion_val.py", "baselines/b24_score_val.py",
        "baselines/b24_metrics.py", "experiments/evaluate_b23_tiers.py", "slurm/b1_test.sbatch",
        "results/b25_b1/b1_test_plan.md", "results/b25_b1/addendum_05_freeze.md", "results/b25_b1/addendum_06_check_tolerance.md",
        "results/b25_b1/val/patient/refit_all204.json", "results/b25_b1/val_resencl/patient/refit_all204.json"]


def setup():
    if (T("test") / "attempt.lock").exists():
        raise SystemExit("the one-shot B1 test run was already attempted")
    if not (B24R / "summary.json").exists() or json.loads((B24R / "summary.json").read_text()).get("status") != "completed":
        raise SystemExit("the B24 test run has not completed")
    for which in ("check", "test"):
        if len(ids(which)) != (8 if which == "check" else 255):
            raise SystemExit(f"{which} records")
        if not all((B24W / which / "nnunet_primary" / f"{c}.npz").exists() for c in ids(which)):
            raise SystemExit(f"B24 {which} nnU-Net predictions missing")
    write_json(T("test") / "config.json", {"experiment": "B1 one-shot pre-declared test run", "rows": ROWS,
               "frozen_models": "addendum 05", "check_tolerances": {"addendum": "06", **TOL}, "selection_from_test": False,
               "code_sha256": {c: sha256(ROOT / c) for c in CODE}, "created_utc": datetime.now(timezone.utc).isoformat()})
    print("setup done", flush=True)


def lock():
    if not (T("check") / "check_passed.json").exists():
        raise SystemExit("pipeline check has not passed")
    cfg = json.loads((T("test") / "config.json").read_text())
    changed = [c for c, h in cfg["code_sha256"].items() if sha256(ROOT / c) != h]
    if changed:
        raise SystemExit(f"code changed since setup: {changed}")
    fd = os.open(T("test") / "attempt.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, datetime.now(timezone.utc).isoformat().encode()); os.close(fd)
    print("lock taken: the one B1 test attempt starts now", flush=True)


def assert_locked():
    if not (T("test") / "attempt.lock").exists() or not (T("check") / "check_passed.json").exists():
        raise SystemExit("refusing: no lock / no passed check")


def guard(which: str):
    if which == "test":
        assert_locked()


# ---------------------------------------------------------------------------------------------- b16: inference side
def point_b24(which: str):
    import baselines.b24_fusion_val as fv
    fv.PRIMARY["nnunet"] = B24W / which / "nnunet_primary"
    return fv


def stream(which: str, fold: int, pred: Path):
    guard(which); point_b24(which)
    import b1_fold_stream as fs
    fs.OUT = T(which) / "folds"
    fs.add_fold(fold, pred, ids(which))


def finalize(which: str):
    guard(which)
    import b1_fold_stream as fs
    fs.OUT = T(which) / "folds"
    fs.finalize(ids(which))
    if which == "check":  # the 5-fold maps must reproduce the stored validation maps (addendum 06 tolerance)
        worst, per, bad = 0.0, {}, []
        for c in ids(which):
            a, b = np.load(T(which) / "folds" / f"{c}.npz"), np.load(B1 / "folds_val" / f"{c}.npz")
            for f in range(5):
                r = per[f"{c} fold{f}"] = mask_compare(unpack(a, f"mask_f{f}"), unpack(b, f"mask_f{f}"))
                if not r["ok"]:
                    bad.append(f"{c} fold {f}: {r['voxels_differing']} voxels (allowed {r['allowed']:.0f})")
            worst = max(worst, float(np.abs(a["mean"].astype(np.float32) - b["mean"].astype(np.float32)).max()))
        write_json(T(which) / "check_folds.json", {"tolerance": "addendum 06", "mean_max_abs_diff": worst,
                   "max_voxels_differing": max(r["voxels_differing"] for r in per.values()),
                   "max_fraction": max(r["fraction"] for r in per.values()), "per_mask": per})
        if bad:
            raise SystemExit("fold masks outside the addendum 06 tolerance: " + "; ".join(bad))
        if worst > TOL["fold_mean"]:
            raise SystemExit(f"5-fold mean differs from validation ({worst})")


def resencl(which: str, pred: Path):
    import torch
    from b1_fold_stream import probabilities, save
    from baselines.b24_fusion_val import nnunet_decoded
    from baselines.b24_metrics import pack
    from baselines.b24_score_val import prediction
    guard(which)
    out = T(which) / "resencl"; out.mkdir(parents=True, exist_ok=True)
    for c in ids(which):
        p = probabilities(pred, c); decoded = nnunet_decoded(p)
        if not torch.equal(decoded, prediction(pred / f"{c}.nii.gz", "nnunet")):
            raise RuntimeError(f"{c}: ResEnc L probabilities do not decode to its exported label map")
        k = pack(decoded)
        save(out / f"{c}.npz", {"prob": p.numpy().astype(np.float16), "mask__shape": k["shape"], "mask__bits": k["bits"]})
    if which == "check":  # addendum 06 tolerance (ResEnc L is also a GPU rerun)
        per = {c: mask_compare(unpack(np.load(out / f"{c}.npz"), "mask"), unpack(np.load(B1 / "resencl_val" / f"{c}.npz"), "mask"))
               for c in ids(which)}
        write_json(T(which) / "check_resencl.json", {"tolerance": "addendum 06", "per_scan": per,
                   "max_voxels_differing": max(r["voxels_differing"] for r in per.values())})
        bad = [f"{c}: {r['voxels_differing']} voxels (allowed {r['allowed']:.0f})" for c, r in per.items() if not r["ok"]]
        if bad:
            raise SystemExit("ResEnc L masks outside the addendum 06 tolerance: " + "; ".join(bad))
    print(f"ResEnc L kept for {len(ids(which))} scans", flush=True)


def cache(which: str, k: int):
    """B25-format cache entries for one chunk (deleted after the features), plus slim base files (kept)."""
    import torch
    from baselines.b24_metrics import regions_from_labelmap
    from baselines.b24_score_val import prediction
    from experiments.evaluate_b22_test import loader, manifest
    from experiments.evaluate_b23_tiers import load_vit, runs
    from src.proposed.vit_seg_training import vit_probabilities
    guard(which); fv = point_b24(which)
    want = set(chunk_ids(which, k))
    recs = [r for r in manifest("val" if which == "check" else "test") if r["scan_id"] in want]
    vits = {s: load_vit(runs(s)["base"], 3) for s in SEEDS}
    cdir, bdir = T(which) / "cache", T(which) / "base"; cdir.mkdir(parents=True, exist_ok=True); bdir.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for case, image, label in loader(recs):
            truth = label.bool()
            if not torch.equal(regions_from_labelmap(next(r["label"] for r in recs if r["scan_id"] == case)), truth):
                raise RuntimeError(f"{case}: label branch differs from the evaluator ground truth")
            exported = prediction(B24W / which / "nnunet_primary" / f"{case}.nii.gz", "nnunet")
            p_nn = fv.nnunet_probabilities(case)
            if not torch.equal(fv.nnunet_decoded(p_nn), exported):
                raise RuntimeError(f"{case}: nnU-Net probabilities do not decode to the exported masks")
            record = {**packed("truth", truth), **packed("nnunet", exported), "nnunet_prob": p_nn.numpy().astype(np.float16)}
            total = None
            for s in SEEDS:
                p = vit_probabilities(vits[s], image)
                record.update(packed(f"vit_s{s}", (p >= 0.5).cpu()))
                total = p if total is None else total + p
            record["vit_prob_mean"] = (total / len(SEEDS)).cpu().numpy().astype(np.float16)
            np.savez_compressed(cdir / f"{case}.npz", **record)
            res = np.load(T(which) / "resencl" / f"{case}.npz")
            np.savez_compressed(bdir / f"{case}.npz", **packed("truth", truth), **packed("nnunet", exported),
                                mask__shape=res["mask__shape"], mask__bits=res["mask__bits"])
            if which == "check":
                ref = np.load(B1.parent / "b25_diagnosis/cache" / f"{case}.npz")
                for key in ["truth", "nnunet"] + [f"vit_s{s}" for s in SEEDS]:
                    if not np.array_equal(unpack(record_np(record), key), unpack(ref, key)):
                        raise SystemExit(f"{case}: {key} differs from the B25 validation cache")
                if not np.array_equal(record["nnunet_prob"], ref["nnunet_prob"]):
                    raise SystemExit(f"{case}: nnU-Net probabilities differ from the B25 validation cache")
    print(f"cache chunk {k}: {len(recs)} scans", flush=True)


def record_np(record: dict) -> dict:
    return {k: np.asarray(v) for k, v in record.items()}


# ---------------------------------------------------------------------------------------- bratsmetrics: features, rows
FEATURE_COLS = ["volume", "is_largest", "is_fp", "log_volume", "rank", "dist_largest_mm", "inside_wt", "base_prob_mean",
                "base_prob_max", "fold_prob_mean", "fold_overlap", "fold_std_mean", "vit_prob_mean", "vit_majority_cover",
                "vit_seed_overlap"]


def features(which: str, k: int):
    import b1_features as bf
    guard(which)
    bf.CACHE, bf.FOLDS, bf.RESENCL = T(which) / "cache", T(which) / "folds", T(which) / "resencl"
    out = T(which) / "features"; out.mkdir(parents=True, exist_ok=True)
    for base in ("nnunet", "resencl"):
        bf.BASE = base
        results = [bf.analyse(c) for c in chunk_ids(which, k)]
        bf.write(out / f"components_{base}_{k:02d}.csv", [c for r in results for c in r["components"]] or [{"case": ""}])
        bf.write(out / f"scans_{base}_{k:02d}.csv", [s for r in results for s in r["scans"]])
    if which == "check":
        # Features from stored inputs only (nnU-Net base: B24 masks, nnU-Net and ViT probabilities) must equal validation
        # (1e-6, same component count). Features that depend on GPU reruns (the fold features; every ResEnc L-base
        # feature) are recorded, not tested: addendum 06 tests their effect downstream (decisions, R-row scores).
        diag = {}
        for base, ref_dir in (("nnunet", B1 / "val"), ("resencl", B1 / "val_resencl")):
            ref = {(r["case"], r["region"], r["component"]): r for r in csv.DictReader((ref_dir / "components.csv").open())}
            mine = [r for r in csv.DictReader((out / f"components_{base}_{k:02d}.csv").open()) if r["case"]]
            n_ref = sum(1 for key in ref if key[0] in set(chunk_ids(which, k)))
            d = diag[base] = {"components": len(mine), "components_validation": n_ref, "unmatched": 0, "max_abs_diff": {}}
            for r in mine:
                v = ref.get((r["case"], r["region"], r["component"]))
                if v is None:
                    d["unmatched"] += 1; continue
                for col in FEATURE_COLS:
                    a, b = r[col], v[col]
                    if a in ("True", "False") or b in ("True", "False"):
                        diff = 0.0 if a == b else 1.0
                    else:
                        diff = 0.0 if a == b else abs(float(a) - float(b))
                        diff = 0.0 if math.isnan(diff) and a.lower() == b.lower() else diff
                    d["max_abs_diff"][col] = max(d["max_abs_diff"].get(col, 0.0), diff)
                    if base == "nnunet" and col not in FOLD_COLS and not diff <= 1e-6:
                        raise SystemExit(f"{base} {r['case']} {r['region']} {r['component']} {col}: {a} vs {b}")
            if base == "nnunet" and (n_ref != len(mine) or d["unmatched"]):
                raise SystemExit(f"{base}: {len(mine)} components vs {n_ref} on validation")
        write_json(T(which) / f"check_features_{k:02d}.json", {"tolerance": "addendum 06", **diag})
    shutil.rmtree(T(which) / "cache")  # the chunk's probability cache is not kept
    print(f"features chunk {k} done", flush=True)


def merged(which: str, kind: str, base: str) -> list[dict]:
    rows = []
    for p in sorted((T(which) / "features").glob(f"{kind}_{base}_*.csv")):
        rows += [r for r in csv.DictReader(p.open()) if r.get("case")]
    return rows


def rows_stage(which: str):
    import cc3d
    guard(which)
    decisions = json.loads((T(which) / "decisions.json").read_text())
    for case in ids(which):
        e, folds = np.load(T(which) / "base" / f"{case}.npz"), np.load(folds_dir(which) / f"{case}.npz")
        truth, nn, rl = unpack(e, "truth"), unpack(e, "nnunet"), unpack(e, "mask")
        mean = folds["mean"].astype(np.float32)
        et = mean[0] > 0.5; tc = (mean[1] > 0.5) | et; wt = (mean[2] > 0.5) | tc
        masks = {"R0_nnunet_primary": nn, "R3_fold_ensemble": np.stack([et, tc, wt]), "R8_resencl": rl}
        for key, name in DECIDED.items():
            base = rl if key == "R9" else nn
            out = base.copy()
            for i, region in enumerate(REGIONS):
                removed = decisions[key][case][region]
                if removed:
                    cc = cc3d.connected_components(base[i].astype(np.uint8), connectivity=26)
                    if max(removed) > int(cc.max()):
                        raise RuntimeError(f"{case} {region}: component id out of range")
                    out[i] &= ~np.isin(cc, removed)
            masks[name] = out
        for name, m in masks.items():
            d = T(which) / "rows" / name / "masks"; d.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(d / f"{case}.npz", **packed("truth", truth), **packed("pred", m))
    print("rows built", flush=True)


def lwcheck(which: str):
    """The matching inside the features reproduces the official lesion-wise Dice of R0 and R8 on every scan (1e-9)."""
    guard(which)
    worst = 0.0
    for base, row in (("nnunet", "R0_nnunet_primary"), ("resencl", "R8_resencl")):
        off = {(r["case_ID"], g): float(r[f"{g}_LW_Dice"]) for r in csv.DictReader((T(which) / "rows" / row / "lesionwise.csv").open()) for g in REGIONS}
        for s in merged(which, "scans", base):
            worst = max(worst, abs(float(s["lw_dice_base"]) - off[(s["case"], s["region"])]))
    if worst > 1e-9:
        raise SystemExit(f"feature matching differs from the official lesion-wise metric ({worst:.2e})")
    write_json(T(which) / "lwcheck.json", {"max_abs_diff": worst})
    print(f"lesion-wise matching check passed ({worst:.1e})", flush=True)


# ------------------------------------------------------------------------------------- b16: frozen decisions, scores
def decide(which: str):
    from b1_verifier import FERREIRA as F2, SETS, features as cols_of, rule, size_bin
    assert F2 == FERREIRA
    guard(which)
    frozen = {"nnunet": json.loads((B1 / "val/patient/refit_all204.json").read_text()),
              "resencl": json.loads((B1 / "val_resencl/patient/refit_all204.json").read_text())}
    sets_of = {"R4": "SNFV", "R5": "SNF", "R6": "SNV", "R7": "SNFV", "R9": "SNFV"}
    decisions = {k: {c: {g: [] for g in REGIONS} for c in ids(which)} for k in DECIDED}
    for base, keys in (("nnunet", ["R1", "R2", "R4", "R5", "R6", "R7"]), ("resencl", ["R9"])):
        comps = merged(which, "components", base)
        for c in comps:
            c["component"], c["volume"] = int(c["component"]), int(c["volume"])
            c["is_largest"] = c["is_largest"] == "True"
            for n in FEATURE_COLS[3:]:
                c[n] = float(c[n])
        for c in comps:
            if "R1" in keys and c["volume"] < FERREIRA[c["region"]] and not c["is_largest"]:
                decisions["R1"][c["case"]][c["region"]].append(c["component"])
            if "R2" in keys and c["fold_overlap"] < 3 and not (c["region"] in ("TC", "WT") and c["is_largest"]):
                decisions["R2"][c["case"]][c["region"]].append(c["component"])
        for region in REGIONS:
            model = frozen[base][region]
            d_hat, m_hat = model["d_hat"], model["m_hat"]
            rc = [c for c in comps if c["region"] == region]
            q = {}
            for key in keys:
                if key in ("R1", "R2"):
                    continue
                m = model[sets_of[key]]
                if "coef" not in m:
                    raise SystemExit(f"{base} {region} {sets_of[key]}: frozen model is not a logistic model")
                if m["features"] != cols_of(SETS[sets_of[key]], region):
                    raise SystemExit(f"{base} {region} {key}: frozen feature list differs from the pre-declared set")
                X = np.array([[c[n] for n in m["features"]] for c in rc]).reshape(len(rc), len(m["features"]))
                z = ((X - np.array(m["mean"])) / np.array(m["scale"])) @ np.array(m["coef"]) + m["intercept"]
                q[key] = 1.0 / (1.0 + np.exp(-z))
            by_case = {}
            for i, c in enumerate(rc):
                by_case.setdefault(c["case"], []).append(i)
            for case, idx in by_case.items():
                for key in [k_ for k_ in keys if k_ in ("R4", "R5", "R6", "R9")]:
                    items = [{**rc[i], "q": float(q[key][i]), "d": d_hat[size_bin(rc[i]["volume"])]} for i in idx]
                    decisions[key][case][region] = rule(items, region, m_hat)
                if "R7" in keys:
                    for i in idx:
                        if (region == "ET" or not rc[i]["is_largest"]) and q["R7"][i] > 0.5:
                            decisions["R7"][case][region].append(rc[i]["component"])
    write_json(T(which) / "decisions.json", decisions)
    print("frozen decisions written", flush=True)


def score(which: str):
    from multiprocessing import get_context
    from baselines.b24_fusion_val import _score
    from baselines.b24_metrics import aggregate
    guard(which)
    for name in ROWS:
        folder = T(which) / "rows" / name
        with get_context("spawn").Pool(24) as pool:
            rows = pool.map(_score, [(c, str(folder / "masks" / f"{c}.npz")) for c in ids(which)], chunksize=2)
        with open(folder / "per_scan.csv", "w", newline="") as h:
            w = csv.DictWriter(h, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        s = aggregate(rows); s.update({"row": name, "scans": len(rows)}); write_json(folder / "summary.json", s)
    # R0 must reproduce the B24 nnU-Net primary row of the same set, scan by scan
    ref_dir = (B24R / "test/nnunet_primary") if which == "test" else (B24R / "check/nnunet_primary")
    ref = {r["case"]: r for r in csv.DictReader((ref_dir / "per_scan.csv").open())}
    mine = list(csv.DictReader((T(which) / "rows/R0_nnunet_primary/per_scan.csv").open()))
    worst = max(abs(float(r[f"{g}_Dice"]) - float(ref[r["case"]][f"{g}_Dice"])) for r in mine for g in REGIONS
                if r[f"{g}_Dice"] not in ("nan", "") and not math.isnan(float(r[f"{g}_Dice"])))
    if worst > 1e-9:
        raise SystemExit(f"R0 does not reproduce the B24 nnU-Net row ({worst:.2e})")
    write_json(T(which) / "score_checks.json", {"R0_vs_B24_max_abs_diff": worst})
    if which == "test":
        print("test scoring done (scores are shown only by `report`)", flush=True)
    else:
        print(f"{which}: scored (the pass/fail is `downstream`)", flush=True)


# ------------------------------------------------------------------------- addendum 06: reference set and downstream check
def refbase():
    """The 8 check scans from STORED validation intermediates only: base masks (B25 cache truth and nnU-Net masks,
    resencl_val masks) and the stored validation component features. Folds come from folds_val (folds_dir)."""
    out = T("ref")
    if out.exists():
        shutil.rmtree(out)
    (out / "base").mkdir(parents=True); (out / "features").mkdir()
    for c in ids("ref"):
        e, r = np.load(CACHE25 / f"{c}.npz"), np.load(B1 / "resencl_val" / f"{c}.npz")
        np.savez_compressed(out / "base" / f"{c}.npz", truth__shape=e["truth__shape"], truth__bits=e["truth__bits"],
                            nnunet__shape=e["nnunet__shape"], nnunet__bits=e["nnunet__bits"],
                            mask__shape=r["mask__shape"], mask__bits=r["mask__bits"])
    want = set(ids("ref"))
    for base, ref_dir in (("nnunet", B1 / "val"), ("resencl", B1 / "val_resencl")):
        reader = csv.DictReader((ref_dir / "components.csv").open())
        rows = [r for r in reader if r["case"] in want]
        with open(out / "features" / f"components_{base}_00.csv", "w", newline="") as h:
            w = csv.DictWriter(h, fieldnames=reader.fieldnames); w.writeheader(); w.writerows(rows)
    print(f"reference set built from stored validation intermediates ({len(want)} scans)", flush=True)


def _num(v: str) -> float:
    return float("nan") if v in ("", "nan", "NaN") else float(v)


def downstream():
    """Addendum 06 downstream check: identical keep/remove decisions; every R-row's per-scan Dice and lesion-wise Dice
    within 2e-3 of the reference rows. Writes check_passed.json only if both hold."""
    a, b = (json.loads((T(s) / "decisions.json").read_text()) for s in ("check", "ref"))
    differing = [f"{k} {c} {g}: {sorted(a[k][c][g])} vs {sorted(b[k][c][g])}" for k in DECIDED for c in ids("check")
                 for g in REGIONS if sorted(a[k][c][g]) != sorted(b[k][c][g])]
    worst, per_row, bad = {"Dice": 0.0, "LW_Dice": 0.0}, {}, []
    for name in ROWS:
        rd = {}
        for kind, fname, key in (("Dice", "per_scan.csv", "case"), ("LW_Dice", "lesionwise.csv", "case_ID")):
            mine, ref = ({r[key]: r for r in csv.DictReader((T(s) / "rows" / name / fname).open())} for s in ("check", "ref"))
            if set(mine) != set(ref) or set(mine) != set(ids("check")):
                raise SystemExit(f"{name} {fname}: scan lists differ")
            m = 0.0
            for c in mine:
                for g in REGIONS:
                    x, y = _num(mine[c][f"{g}_{kind}"]), _num(ref[c][f"{g}_{kind}"])
                    d = 0.0 if (math.isnan(x) and math.isnan(y)) else abs(x - y)
                    if math.isnan(d):
                        d = float("inf")
                    m = max(m, d)
            rd[kind] = m; worst[kind] = max(worst[kind], m)
            if m > TOL["row_dice"]:
                bad.append(f"{name} {kind}: {m:.2e}")
        per_row[name] = rd
    report = {"tolerance": "addendum 06", "decisions_identical": not differing, "decisions_differing": differing,
              "row_max_abs_diff": worst, "per_row": per_row, "row_tolerance": TOL["row_dice"],
              "fold_check": json.loads((T("check") / "check_folds.json").read_text()) | {"per_mask": "see check_folds.json"},
              "resencl_check_max_voxels": json.loads((T("check") / "check_resencl.json").read_text())["max_voxels_differing"]}
    write_json(T("check") / "check_downstream.json", report)
    print(json.dumps({k: report[k] for k in ("decisions_identical", "row_max_abs_diff")}), flush=True)
    if differing or bad:
        raise SystemExit("downstream check FAILED: " + "; ".join(differing + bad))
    write_json(T("check") / "check_passed.json", {"utc": datetime.now(timezone.utc).isoformat(), "scans": ids("check"),
               "tolerance": "addendum 06"})
    print("B1 pipeline check PASSED (addendum 06)", flush=True)


def holm(p):
    order = sorted(range(len(p)), key=lambda i: p[i]); adj = [0.0] * len(p); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i])); adj[i] = run
    return adj


def report():
    from scipy.stats import wilcoxon
    assert_locked()
    t = T("test"); table, lw = {}, {}
    for name in ROWS:
        s = json.loads((t / "rows" / name / "summary.json").read_text())
        rows = {r["case_ID"]: r for r in csv.DictReader((t / "rows" / name / "lesionwise.csv").open())}
        if len(rows) != 255:
            raise SystemExit(f"{name}: {len(rows)} lesion-wise rows")
        lw[name] = rows
        e = {f"{g}_Dice": s[f"{g}_Dice"] for g in REGIONS}; e["Mean_Dice"] = s["Mean_Dice"]
        for g in REGIONS:
            e[f"{g}_LW_Dice"] = statistics.fmean(float(v[f"{g}_LW_Dice"]) for v in rows.values())
            e[f"{g}_LW_HD95"] = statistics.fmean(float(v[f"{g}_LW_HD95"]) for v in rows.values())
        e["Mean_LW_Dice"] = statistics.fmean(e[f"{g}_LW_Dice"] for g in REGIONS)
        table[name] = e
    cases = sorted(lw["R0_nnunet_primary"])
    tests = []
    for claim, a, b in (("1: R4 > R1", "R4_cross_arch", "R1_size_thresholds"), ("2: R4 > R5", "R4_cross_arch", "R5_within_arch"),
                        ("4: R9 vs R8", "R9_resencl_b1", "R8_resencl")):
        for g in REGIONS:
            x = [float(lw[a][c][f"{g}_LW_Dice"]) for c in cases]; y = [float(lw[b][c][f"{g}_LW_Dice"]) for c in cases]
            d = [u - v for u, v in zip(x, y)]
            tests.append({"claim": claim, "region": g, "mean_difference": statistics.fmean(d), "scans_differing": sum(v != 0 for v in d),
                          "p_unadjusted": float(wilcoxon(x, y).pvalue) if any(d) else 1.0})
    for r, a in zip(tests, holm([r["p_unadjusted"] for r in tests])):
        r["p_holm9"] = a
    claim3 = {g: table["R4_cross_arch"][f"{g}_Dice"] - table["R0_nnunet_primary"][f"{g}_Dice"] for g in REGIONS}
    out = {"status": "B1 test (255 scans, previously opened set; secondary to validation); frozen models (addendum 05)",
           "rows": table, "tests": tests, "claim3_R4_minus_R0_standard_Dice": claim3,
           "claim3_holds": all(v >= -0.002 for v in claim3.values()), "selection_from_test": False}
    write_json(t / "b1_test_table.json", out)
    keys = ["ET_Dice", "TC_Dice", "WT_Dice", "Mean_Dice", "ET_LW_Dice", "TC_LW_Dice", "WT_LW_Dice", "Mean_LW_Dice"]
    lines = ["# B1 test (255 scans; previously opened set), frozen rules", "", "| Row | " + " | ".join(keys) + " |", "|---" * 9 + "|"]
    lines += [f"| {n} | " + " | ".join(f"{e[k]:.4f}" for k in keys) + " |" for n, e in table.items()]
    lines += ["", "| Claim | Region | Mean diff (LW) | Scans differing | p | p (Holm, 9) |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['claim']} | {r['region']} | {r['mean_difference']:+.4f} | {r['scans_differing']} | {r['p_unadjusted']:.3g} | {r['p_holm9']:.3g} |" for r in tests]
    lines += ["", "Claim 3 (R4 - R0 standard Dice >= -0.002): " + ", ".join(f"{g} {v:+.4f}" for g, v in claim3.items())
              + f" -> {'holds' if out['claim3_holds'] else 'FAILS'}"]
    (t / "b1_test_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage"); p.add_argument("--set", choices=("check", "ref", "test"), default="check")
    p.add_argument("--fold", type=int); p.add_argument("--pred"); p.add_argument("--chunk", type=int)
    a = p.parse_args()
    stages = {"setup": setup, "lock": lock, "assert-locked": assert_locked, "report": report,
              "stream": lambda: stream(a.set, a.fold, Path(a.pred)), "finalize": lambda: finalize(a.set),
              "resencl": lambda: resencl(a.set, Path(a.pred)), "cache": lambda: cache(a.set, a.chunk),
              "features": lambda: features(a.set, a.chunk), "rows": lambda: rows_stage(a.set),
              "lwcheck": lambda: lwcheck(a.set), "decide": lambda: decide(a.set), "score": lambda: score(a.set),
              "nchunks": lambda: print((len(ids(a.set)) + CHUNK - 1) // CHUNK),
              "refbase": refbase, "downstream": downstream}
    stages[a.stage]()


if __name__ == "__main__":
    main()
