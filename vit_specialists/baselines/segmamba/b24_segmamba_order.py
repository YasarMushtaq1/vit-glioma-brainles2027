"""B24 Stage 2 (addendum 09): list SegMamba's whole-scan selection candidates in save order (stdlib only).

  python3 baselines/segmamba/b24_segmamba_order.py --out ORDER.txt

Candidates (pre-declaration "Whole-scan selection"): b24_ckpt_ep0050 ... b24_ckpt_ep1000 (weights every 50 epochs) and the
official best_model_*.pt; final_model_* has the same weights as ep1000 and is counted once (as ep1000). The saved epoch
of best_model is read from the training log(s): the "[b24] epoch N" line that follows the last "best_model_<v>.pt"
save line for that file. Writes "checkpoint_file_name saved_epoch" lines (files in runs/run_001/model), sorted by saved epoch.
"""
import argparse
import re
from pathlib import Path

RUN = Path.home() / "vit_specialists/baselines/segmamba/runs/run_001/model"
LOGS = Path.home() / "vit_specialists/slurm/logs/logs"


def best_epoch(best: Path) -> int:
    epoch, pending = None, False
    for log in sorted(LOGS.glob("b24_segmamba_*.log")):
        for line in log.read_text(errors="replace").splitlines():
            if f"model is saved in {best}" in line:
                pending = True
            m = re.match(r"\[b24\] epoch (\d+) ", line)
            if m and pending:
                epoch, pending = int(m.group(1)) + 1, False  # log is 0-based; b24_ckpt_epNNNN are named epoch + 1
    if epoch is None:
        raise SystemExit(f"saved epoch of {best.name} not found in the training logs")
    return epoch


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--out", required=True)
    args = parser.parse_args()
    kept = sorted(RUN.glob("b24_ckpt_ep*.pt"))
    epochs = [int(p.stem.split("ep")[-1]) for p in kept]
    if epochs != list(range(50, 1001, 50)):
        raise SystemExit(f"expected b24_ckpt_ep0050..ep1000, found {epochs}")
    bests = sorted(RUN.glob("best_model_*.pt"))
    if len(bests) != 1:
        raise SystemExit(f"expected one best_model file, found {[b.name for b in bests]}")
    rows = [(p.name, e) for p, e in zip(kept, epochs)] + [(bests[0].name, best_epoch(bests[0]))]
    rows.sort(key=lambda r: (r[1], r[0]))
    Path(args.out).write_text("".join(f"{p} {e}\n" for p, e in rows))
    print(f"{len(rows)} candidates; best_model saved at epoch {rows[[r[0] for r in rows].index(bests[0].name)][1]}")


if __name__ == "__main__":
    main()
