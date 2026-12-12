"""B24 addendum 10: owner-approved deletion of SegMamba training-only files, after training has ended and before Stage 2
writes anything (segmamba env, CPU; run on the login node by b24_segmamba_cleanup.sh).

  python b24_segmamba_cleanup.py --sacct "COMPLETED 0:0" [--delete]

Checks (all must pass, else nothing is deleted):
  1. training job 60457 ended COMPLETED with exit code 0:0 and its log has "SEGMAMBA_TRAINING_DONE" and "[b24] epoch 999" (0-based);
  2. runs/run_001/model holds b24_ckpt_ep0050 ... ep1000 (20 files), exactly one best_model_*.pt and one final_model_*.pt;
  3. every one of those 22 checkpoints loads with torch.load and loads strictly into SegMamba(4, 4, [2,2,2,2],
     [48,96,192,384]) after the official filte_state_dict (CPU).
Deleted (owner's approval, 2026-12-04): work/data/fullres/train/<id>.npy for the 792 training IDs only (their .npz and
.pkl originals are kept; validation .npy are kept), runs/run_001/model/tmp_model_ep*.pt, runs/run_001/latest_checkpoint.pt.
Manifest -> results/baselines/b24_addendum_10_manifest.json: for every deleted file its name and size; SHA-256 for the
checkpoint files; for the .npy set the count, total bytes and the SHA-256 of the sorted name list; for the kept
checkpoints their SHA-256; the kept .npz/.pkl counts and bytes.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import torch

B = Path.home() / "vit_specialists/baselines/segmamba"
RUN = B / "runs/run_001"
DATA = B / "work/data/fullres/train"
OUT = Path.home() / "vit_specialists/results/baselines/b24_addendum_10_manifest.json"
LOG = Path.home() / "vit_specialists/slurm/logs/logs/b24_segmamba_60457.log"
sys.path.insert(0, str(Path(os.environ["SEGMAMBA_REPO"])))


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--sacct", required=True); parser.add_argument("--delete", action="store_true")
    args = parser.parse_args()
    if args.sacct.split() != ["COMPLETED", "0:0"]:
        raise SystemExit(f"training did not end cleanly: {args.sacct}")
    log = LOG.read_text(errors="replace")
    if "SEGMAMBA_TRAINING_DONE" not in log or "[b24] epoch 999 " not in log:  # epochs are logged 0-based (0..999)
        raise SystemExit("training log lacks SEGMAMBA_TRAINING_DONE / the last epoch (999, 0-based)")
    model_dir = RUN / "model"
    kept = sorted(model_dir.glob("b24_ckpt_ep*.pt"))
    if [int(p.stem.split("ep")[-1]) for p in kept] != list(range(50, 1001, 50)):
        raise SystemExit(f"unexpected 50-epoch copies: {[p.name for p in kept]}")
    best, final = sorted(model_dir.glob("best_model_*.pt")), sorted(model_dir.glob("final_model_*.pt"))
    if len(best) != 1 or len(final) != 1:
        raise SystemExit(f"best/final count: {len(best)}, {len(final)}")
    from model_segmamba.segmamba import SegMamba
    import importlib.util
    spec = importlib.util.spec_from_file_location("official_predict", Path(os.environ["SEGMAMBA_REPO"]) / "4_predict.py")
    official = importlib.util.module_from_spec(spec); spec.loader.exec_module(official)
    checked = {}
    for path in kept + best + final:
        state = torch.load(path, map_location="cpu")
        state = state["model"] if isinstance(state, dict) and "model" in state and "optimizer" in state else state
        model = SegMamba(in_chans=4, out_chans=4, depths=[2, 2, 2, 2], feat_size=[48, 96, 192, 384])
        model.load_state_dict(official.BraTSTrainer.filte_state_dict(None, state), strict=True)
        checked[path.name] = {"bytes": path.stat().st_size, "sha256": sha(path), "loads": True}
        print("loads:", path.name, flush=True)
    train_ids = (Path.home() / "vit_specialists/baselines/splits/train_ids.txt").read_text().split()
    npy = [DATA / f"{i}.npy" for i in train_ids]
    missing_npz = [i for i in train_ids if not (DATA / f"{i}.npz").exists() or not (DATA / f"{i}.pkl").exists()]
    if missing_npz:
        raise SystemExit(f"originals missing for {missing_npz[:3]}: nothing deleted")
    npy_present = [p for p in npy if p.exists()]
    tmp = sorted(model_dir.glob("tmp_model_ep*.pt")); latest = RUN / "latest_checkpoint.pt"
    ckpt_deleted = {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)} for p in tmp + ([latest] if latest.exists() else [])}
    manifest = {
        "approval": "owner, 2026-12-04: delete unpacked training .npy (keep .npz), tmp_model_ep*.pt and latest_checkpoint.pt "
                    "after training ends and before Stage 2 writes anything",
        "training_job": {"id": 60457, "sacct": args.sacct, "log_has_done_and_epoch_1000": True},
        "kept_checkpoints_verified": checked,
        "deleted_checkpoints": ckpt_deleted,
        "deleted_train_npy": {"count": len(npy_present), "bytes": sum(p.stat().st_size for p in npy_present),
                              "names_sha256": hashlib.sha256("\n".join(sorted(p.name for p in npy_present)).encode()).hexdigest(),
                              "regenerable_from": "the kept .npz (MedicalDataset unpacks .npz to .npy)"},
        "kept_train_originals": {"npz": len(train_ids), "npz_bytes": sum((DATA / f"{i}.npz").stat().st_size for i in train_ids),
                                 "pkl": len(train_ids)},
        "validation_npy_untouched": True, "deleted": False}
    OUT.write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"manifest written: {len(npy_present)} .npy ({manifest['deleted_train_npy']['bytes'] / 2**30:.1f} GiB), "
          f"{len(ckpt_deleted)} checkpoint files ({sum(v['bytes'] for v in ckpt_deleted.values()) / 2**30:.1f} GiB)", flush=True)
    if args.delete:
        for p in npy_present + tmp + ([latest] if latest.exists() else []):
            p.unlink()
        manifest["deleted"] = True
        OUT.write_text(json.dumps(manifest, indent=1) + "\n")
        print("deleted", flush=True)


if __name__ == "__main__":
    main()
