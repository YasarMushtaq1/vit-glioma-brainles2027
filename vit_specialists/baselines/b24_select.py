"""B24 Stage 2: pre-declared whole-scan checkpoint selection (stdlib only). Validation only.

  python3 baselines/b24_select.py --baseline nnunet --order ORDER.txt

ORDER.txt: one "candidate_name saved_epoch" per line. For each candidate, results/baselines/b24_val/select_<baseline>/
<candidate>/summary.json must hold its standard Dice on the 204 validation scans without mirroring. The candidate with the
highest mean of ET/TC/WT Dice is selected; a tie goes to the later-saved checkpoint (higher saved epoch). Writes
results/baselines/b24_val/select_<baseline>/selection.json with every candidate's scores.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--baseline", required=True); parser.add_argument("--order", required=True)
    args = parser.parse_args()
    base = ROOT / "results/baselines/b24_val" / f"select_{args.baseline}"
    candidates = []
    for line in Path(args.order).read_text().splitlines():
        if line.strip():
            name, epoch = line.split()
            summary = json.loads((base / name / "summary.json").read_text())
            if summary["scans"] != 204:
                raise SystemExit(f"{name}: {summary['scans']} scans")
            candidates.append({"candidate": name, "saved_epoch": int(epoch), **{k: summary[k] for k in
                               ("ET_Dice", "TC_Dice", "WT_Dice", "Mean_Dice")}})
    chosen = max(candidates, key=lambda c: (c["Mean_Dice"], c["saved_epoch"]))
    record = {"baseline": args.baseline, "rule": "max mean(ET,TC,WT) standard Dice, no mirroring, 204 validation scans; "
              "tie -> later-saved", "selected": chosen["candidate"], "selected_saved_epoch": chosen["saved_epoch"],
              "selected_Mean_Dice": chosen["Mean_Dice"], "candidates": candidates}
    (base / "selection.json").write_text(json.dumps(record, indent=2) + "\n")
    for c in candidates:
        print(f"{c['candidate']:24s} ep {c['saved_epoch']:4d}  mean {c['Mean_Dice']:.4f}{'  <- selected' if c is chosen else ''}")


if __name__ == "__main__":
    main()
