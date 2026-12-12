"""B21: MAE self-supervised pretraining of the ViT-S/8 encoder (images only, no labels).

Data: GLI TRAIN split only (frozen train.csv) + BraTS 2023 MEN and PED training/validation images.
No GLI validation or test patient is read. Crops: 4 random 128^3 crops per scan, 8 scans per step
(batch 32), baseline flips + nonzero channel-wise normalisation + intensity scale/shift.
MAE: 75% of 8^3 patches masked, decoder 256 x 4, MSE on per-patch-normalised masked voxels.
AdamW lr 1.5e-4 x 32/256, wd 0.05, betas (0.9, 0.95), 20-epoch warmup, cosine to 0, bf16.
Resumable; stops at the epoch budget or 24 h of cumulative training, whichever comes first.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from monai.data import DataLoader
from monai.transforms import Compose, NormalizeIntensity, RandFlip, RandScaleIntensity, RandShiftIntensity

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src  # noqa: E402
from src.data.brats_dataset import load_manifest  # noqa: E402
from src.proposed.b21_vit3d import CROP, MAE3D, ViTEncoder3D  # noqa: E402

SEED = 3
CACHE = ROOT / "data/cache"
SETS = ("gli_train", "MEN_train", "MEN_val", "PED_train", "PED_val")
RESULT = ROOT / "results/proposed_method/b21_mae/run_001"
CKPT = ROOT / "checkpoints/proposed_method/b21_mae/run_001"
SCANS_PER_STEP, CROPS_PER_SCAN = 8, 4
BATCH = SCANS_PER_STEP * CROPS_PER_SCAN
LR = 1.5e-4 * BATCH / 256
WEIGHT_DECAY, BETAS, WARMUP_EPOCHS = 0.05, (0.9, 0.95), 20
SNAPSHOT_EVERY = 25
MAX_TRAIN_HOURS = 24.0
SMOKE = False  # set in main(); a trial run writes nothing


# --------------------------------------------------------------------------- data

def case_list() -> dict:
    """All MAE cases, with the GLI part checked against the frozen splits."""
    train = load_manifest(src.B16_ROOT / "data/splits/train.csv", project_root=src.B16_ROOT)
    val = load_manifest(src.B16_ROOT / "data/splits/val.csv", project_root=src.B16_ROOT)
    train_ids = {r["scan_id"] for r in train}
    if {r["patient_group_id"] for r in train} & {r["patient_group_id"] for r in val}:
        raise RuntimeError("train/val patient overlap")
    cases = {}
    for set_name in SETS:
        ids = sorted(p.stem for p in (CACHE / set_name).glob("*.npy") if not p.stem.endswith("_seg"))
        if set_name == "gli_train" and set(ids) != train_ids:
            raise RuntimeError("gli_train cache does not match the frozen train split")
        if set_name != "gli_train" and any(i.startswith("BraTS-GLI") for i in ids):
            raise RuntimeError(f"{set_name} contains GLI cases")
        cases[set_name] = ids
    flat = [f"{s}/{i}" for s in SETS for i in cases[s]]
    return {"sets": {s: len(v) for s, v in cases.items()}, "total": len(flat),
            "sha256": hashlib.sha256("\n".join(flat).encode()).hexdigest(), "cases": flat,
            "gli_validation_cases": 0, "gli_test_cases": 0}


class MAECrops(torch.utils.data.Dataset):
    def __init__(self, cases: list[str], crops: int = CROPS_PER_SCAN):
        self.paths = [CACHE / f"{c}.npy" for c in cases]; self.crops = crops
        self.augment = Compose([RandFlip(prob=0.5, spatial_axis=0), RandFlip(prob=0.5, spatial_axis=1),
                                RandFlip(prob=0.5, spatial_axis=2),
                                NormalizeIntensity(nonzero=True, channel_wise=True),
                                RandScaleIntensity(factors=0.1, prob=1.0), RandShiftIntensity(offsets=0.1, prob=1.0)])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        volume = np.load(self.paths[index], mmap_mode="r")
        rng = np.random.default_rng([torch.initial_seed() % 2 ** 32, index])
        crops = []
        for _ in range(self.crops):
            start = [int(rng.integers(0, max(s - c, 0) + 1)) for s, c in zip(volume.shape[1:], CROP)]
            # always copy: float32-cached scans would otherwise yield a read-only view of the memory map
            crop = np.array(volume[:, start[0]:start[0] + CROP[0], start[1]:start[1] + CROP[1],
                                   start[2]:start[2] + CROP[2]], dtype=np.float32, copy=True)
            pad = [(0, c - s) for s, c in zip(crop.shape[1:], CROP)]
            if any(p[1] for p in pad):
                crop = np.pad(crop, [(0, 0)] + pad)
            crops.append(torch.as_tensor(self.augment(torch.from_numpy(crop))))
        return torch.stack(crops)


# --------------------------------------------------------------------------- helpers

def emit(message: str):
    stamp = datetime.now().strftime("%H:%M:%S"); line = f"[{stamp}] {message}"
    print(line, flush=True)
    if SMOKE:
        return
    RESULT.mkdir(parents=True, exist_ok=True)
    with (RESULT / "console.log").open("a") as handle:
        handle.write(line + "\n")


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(value, indent=2) + "\n")


def atomic_save(value, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix(".tmp")
    torch.save(value, tmp); tmp.replace(path)


def lr_at(step: int, steps_per_epoch: int, epochs: int) -> float:
    warm = WARMUP_EPOCHS * steps_per_epoch; total = epochs * steps_per_epoch
    if step < warm:
        return LR * step / warm
    return 0.5 * LR * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))


def param_groups(model: torch.nn.Module):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if p.ndim <= 1 or name.endswith(("pos_embed", "dec_pos", "mask_token")) else decay).append(p)
    return [{"params": decay, "weight_decay": WEIGHT_DECAY}, {"params": no_decay, "weight_decay": 0.0}]


def unpatchify(patches: torch.Tensor, grid, patch: int, channels: int) -> torch.Tensor:
    b = patches.shape[0]; gd, gh, gw = grid
    x = patches.reshape(b, gd, gh, gw, patch, patch, patch, channels).permute(0, 7, 1, 4, 2, 5, 3, 6)
    return x.reshape(b, channels, gd * patch, gh * patch, gw * patch)


@torch.no_grad()
def reconstruction_figure(mae: MAE3D, sample: torch.Tensor, epoch: int):
    import matplotlib
    matplotlib.use("Agg"); import matplotlib.pyplot as plt
    mae.eval(); torch.manual_seed(SEED)
    x = sample[None].cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, prediction, mask = mae(x)
    target = mae.patchify(x).float(); mean = target.mean(-1, keepdim=True); std = (target.var(-1, keepdim=True) + 1e-6).sqrt()
    recon = prediction.float() * std + mean
    p, c = mae.encoder.patch, mae.encoder.in_channels; grid = tuple(s // p for s in x.shape[2:])
    m = mask[..., None]
    pasted = unpatchify(recon * m + target * (1 - m), grid, p, c)[0].cpu()
    masked = unpatchify(target * (1 - m) + target.min() * m, grid, p, c)[0].cpu()
    original = x[0].float().cpu(); z = original.shape[-1] // 2
    fig, axes = plt.subplots(2, 3, figsize=(9, 6))
    for row, (channel, name) in enumerate(((0, "T1c"), (2, "FLAIR"))):
        for col, (volume, title) in enumerate(((original, "input"), (masked, "75% masked"), (pasted, "reconstruction"))):
            axes[row, col].imshow(volume[channel, :, :, z].T, cmap="gray", origin="lower")
            axes[row, col].set_title(f"{name} {title}", fontsize=9); axes[row, col].axis("off")
    fig.suptitle(f"B21 MAE epoch {epoch}"); fig.tight_layout()
    (RESULT / "reconstructions").mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULT / "reconstructions" / f"epoch_{epoch:04d}.png", dpi=110); plt.close(fig)
    mae.train()


def loss_curve():
    import matplotlib
    matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rows = list(csv.DictReader((RESULT / "metrics.csv").open()))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([int(r["epoch"]) for r in rows], [float(r["loss"]) for r in rows], color="#4a6fa5")
    ax.set_xlabel("epoch"); ax.set_ylabel("masked-patch MSE (normalised)"); ax.set_title("B21 MAE reconstruction loss")
    ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(RESULT / "loss_curve.png", dpi=110); plt.close(fig)


# --------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, required=True, help="fixed schedule length (cosine horizon)")
    p.add_argument("--job-hours", type=float, default=11.5, help="stop this job after the epoch passing this")
    p.add_argument("--workers", type=int, default=30)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--smoke-epochs", type=int, default=0, help="trial: run this many epochs, save nothing")
    a = p.parse_args()
    global SMOKE
    SMOKE = a.smoke_epochs > 0
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    job_start = time.time()

    cases = case_list()
    config = {"experiment": "B21 — MAE pretraining of the ViT-S/8 encoder", "seed": SEED,
              "epochs": a.epochs, "max_train_hours": MAX_TRAIN_HOURS, "scans_per_step": SCANS_PER_STEP,
              "crops_per_scan": CROPS_PER_SCAN, "batch": BATCH, "crop": list(CROP), "mask_ratio": 0.75,
              "patch": 8, "decoder": {"width": 256, "depth": 4, "heads": 8}, "lr": LR,
              "lr_rule": "1.5e-4 * batch / 256", "weight_decay": WEIGHT_DECAY, "betas": list(BETAS),
              "warmup_epochs": WARMUP_EPOCHS, "schedule": "linear warmup, cosine to 0 (per step)",
              "precision": "bf16 autocast, TF32", "encoder_drop_path": 0.1,
              "augmentation": "random 128^3 crop, flips (3 axes), NormalizeIntensity(nonzero, channel-wise), "
                              "RandScaleIntensity(0.1), RandShiftIntensity(0.1)",
              "data_sets": cases["sets"], "cases_total": cases["total"], "case_list_sha256": cases["sha256"],
              "labels_used": False, "gli_validation_cases": 0, "test_scans_accessed": 0}
    smoke = a.smoke_epochs > 0
    if not smoke:
        write_json(RESULT / "config.json", config); write_json(RESULT / "case_list.json", cases)

    torch.manual_seed(SEED); np.random.seed(SEED)
    mae = MAE3D(ViTEncoder3D()).cuda()
    optimizer = torch.optim.AdamW(param_groups(mae), lr=LR, betas=BETAS)
    loader = DataLoader(MAECrops(cases["cases"]), batch_size=SCANS_PER_STEP, shuffle=True, drop_last=True,
                        num_workers=a.workers, pin_memory=True, persistent_workers=True, prefetch_factor=2)
    steps_per_epoch = len(loader)
    state = {"epoch": 0, "step": 0, "train_seconds": 0.0, "compile": not a.no_compile}
    latest = CKPT / "latest.pth"
    if latest.exists() and not smoke:
        payload = torch.load(latest, map_location="cpu", weights_only=False)
        if payload["config"]["epochs"] != a.epochs or payload["config"]["case_list_sha256"] != cases["sha256"]:
            raise RuntimeError("resume config mismatch")
        mae.load_state_dict(payload["model"]); optimizer.load_state_dict(payload["optimizer"])
        state = payload["state"]; torch.set_rng_state(payload["rng_cpu"]); torch.cuda.set_rng_state(payload["rng_cuda"])
        emit(f"resume epoch={state['epoch']} step={state['step']} train_hours={state['train_seconds'] / 3600:.2f}")
    else:
        emit(f"start cases={cases['total']} {cases['sets']} sha={cases['sha256'][:12]} steps/epoch={steps_per_epoch} "
             f"lr={LR:.3e} epochs={a.epochs} test_access=0")
    model = mae
    if state["compile"]:
        try:
            model = torch.compile(mae)
        except Exception as error:  # noqa: BLE001
            emit(f"torch.compile unavailable ({error}); eager"); state["compile"] = False
    # fixed centre crop of the first GLI training scan, normalised like the baseline, for reconstruction figures
    figure_volume = np.load(CACHE / f"{cases['cases'][0]}.npy", mmap_mode="r")
    centre = [max(0, (s - c) // 2) for s, c in zip(figure_volume.shape[1:], CROP)]
    figure_crop = torch.as_tensor(NormalizeIntensity(nonzero=True, channel_wise=True)(torch.from_numpy(np.array(
        figure_volume[:, centre[0]:centre[0] + 128, centre[1]:centre[1] + 128, centre[2]:centre[2] + 128],
        dtype=np.float32, copy=True))))

    metrics_path = RESULT / "metrics.csv"
    if not metrics_path.exists() and not smoke:
        metrics_path.write_text("epoch,loss,lr,epoch_seconds,train_hours,steps\n")
    mae.train()
    capped = state["train_seconds"] >= MAX_TRAIN_HOURS * 3600
    if capped:
        emit("24 h training cap already reached; finalising only")
    while state["epoch"] < a.epochs and not capped:
        epoch = state["epoch"] + 1; tick = time.time(); losses = []
        for batch in loader:
            x = batch.cuda(non_blocking=True).flatten(0, 1)
            lr = lr_at(state["step"], steps_per_epoch, a.epochs)
            for group in optimizer.param_groups:
                group["lr"] = lr
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(x)[0]
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {state['step']}")
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            losses.append(float(loss.detach())); state["step"] += 1
        seconds = time.time() - tick; state["epoch"] = epoch; state["train_seconds"] += seconds
        if smoke:
            print(f"[smoke] epoch {epoch} loss={np.mean(losses):.4f} {seconds:.0f}s ({len(losses)} steps) "
                  f"peak_GPU_GiB={torch.cuda.max_memory_allocated() / 2 ** 30:.1f}", flush=True)
            if epoch >= a.smoke_epochs:
                return
            continue
        with metrics_path.open("a") as handle:
            handle.write(f"{epoch},{np.mean(losses):.6f},{lr:.6e},{seconds:.1f},{state['train_seconds'] / 3600:.4f},{state['step']}\n")
        emit(f"epoch {epoch}/{a.epochs} loss={np.mean(losses):.4f} lr={lr:.2e} {seconds:.0f}s "
             f"train_hours={state['train_seconds'] / 3600:.2f}")
        if epoch % SNAPSHOT_EVERY == 0 or epoch == a.epochs:
            atomic_save({"encoder": mae.encoder.state_dict(), "epoch": epoch, "config": config},
                        CKPT / f"encoder_epoch{epoch:04d}.pth")
            reconstruction_figure(mae, figure_crop, epoch); loss_curve()
        atomic_save({"model": mae.state_dict(), "optimizer": optimizer.state_dict(), "state": state, "config": config,
                     "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state()}, latest)
        if state["train_seconds"] >= MAX_TRAIN_HOURS * 3600:
            emit("24 h training cap reached"); break
        if time.time() - job_start >= a.job_hours * 3600:
            emit("job time budget reached; resubmit to resume"); return
    atomic_save({"encoder": mae.encoder.state_dict(), "epoch": state["epoch"], "config": config},
                CKPT / "encoder_final.pth")
    reconstruction_figure(mae, figure_crop, state["epoch"]); loss_curve()
    write_report(config, state)
    emit(f"B21 COMPLETE epochs={state['epoch']} train_hours={state['train_seconds'] / 3600:.2f} test_access=0")


def write_report(config, state):
    rows = list(csv.DictReader((RESULT / "metrics.csv").open()))
    first, last = rows[0], rows[-1]
    write_json(RESULT / "summary.json", {"status": "completed", "epochs_completed": state["epoch"],
               "epochs_planned": config["epochs"], "train_hours": state["train_seconds"] / 3600,
               "gpu_hours": state["train_seconds"] / 3600, "final_loss": float(last["loss"]),
               "first_epoch_loss": float(first["loss"]), "encoder": str(CKPT / "encoder_final.pth"),
               "test_scans_accessed": 0})
    write_json(RESULT / "provenance.json", {"created_utc": datetime.now(timezone.utc).isoformat(),
               "host": socket.gethostname(), "platform": platform.platform(), "python": sys.version,
               "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
               "case_list_sha256": config["case_list_sha256"], "test_scans_accessed": 0})
    (RESULT / "report.md").write_text(f"""# B21 — MAE pretraining of the ViT-S/8 encoder

{config['cases_total']} scans ({', '.join(f'{k} {v}' for k, v in config['data_sets'].items())}); case-list SHA-256 `{config['case_list_sha256']}`. No labels, no GLI validation or test patients.

| | |
|---|---|
| Epochs | {state['epoch']} of {config['epochs']} planned |
| Training time | {state['train_seconds'] / 3600:.2f} GPU-hours (1 × H100) |
| Batch | {config['batch']} crops ({config['scans_per_step']} scans × {config['crops_per_scan']}) of 128³ |
| Learning rate | {config['lr']:.3e} (1.5e-4 × batch/256), warmup {config['warmup_epochs']} epochs, cosine |
| Masked-patch loss | {float(first['loss']):.4f} (epoch 1) → {float(last['loss']):.4f} (epoch {last['epoch']}) |

Loss curve: `loss_curve.png`. Reconstructions every {SNAPSHOT_EVERY} epochs: `reconstructions/`. Encoder snapshots every {SNAPSHOT_EVERY} epochs and `encoder_final.pth` in `checkpoints/proposed_method/b21_mae/run_001/`.
""")


if __name__ == "__main__":
    main()
