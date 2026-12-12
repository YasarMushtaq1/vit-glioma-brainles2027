"""Shared supervised training / validation for the B21 ViT base model (stage 2) and specialists (stage 3).

Data come from the lossless cache (b21_cache.py): GLI TRAIN for training, GLI VALIDATION for
checkpoint selection only. The GLI test split is never read. Training crops follow the baseline
transform order (crop -> 3 flips -> NormalizeIntensity(nonzero, channel-wise) -> scale 0.1 ->
shift 0.1) with one approved change: crop centres are tumour (WT) voxels for half the samples and
uniformly random voxels for the other half (1:1 pos/neg), instead of uniformly random crops.
Loss: the baseline's MONAI DiceLoss (sigmoid, squared_pred, smooth_nr=0, smooth_dr=1e-5).
Validation: whole-volume baseline normalisation, 128^3 sliding window, overlap 0.5, Gaussian,
threshold 0.5, MONAI DiceMetric(include_background=True, reduction='mean_batch') per region.
"""
from __future__ import annotations

import csv
import json
import math
import platform
import socket
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from monai.data import DataLoader
from monai.inferers import sliding_window_inference
from monai.losses import DiceLoss
from monai.metrics import DiceMetric
from monai.transforms import (Compose, NormalizeIntensity, NormalizeIntensityd, RandFlipd, RandScaleIntensityd,
                              RandShiftIntensityd)

import src
from src.data.brats_dataset import load_manifest
from src.proposed.b21_vit3d import CROP, ViTSeg3D

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data/cache"
REGIONS = ("ET", "TC", "WT")
SEED = 3
SPLIT_SHA = "3f4d71aacaf97b68a4d75bfde213ccd283e1e5c7f59d5d6fd5128dec4f29acb0"


def baseline_loss() -> DiceLoss:
    return DiceLoss(smooth_nr=0, smooth_dr=1e-5, squared_pred=True, to_onehot_y=False, sigmoid=True)


# --------------------------------------------------------------------------- configuration

@dataclass
class RunConfig:
    experiment: str
    run: str                       # results/proposed_method/<run> and checkpoints/proposed_method/<run>
    out_channels: int              # 3 (ET, TC, WT) or 1 (specialist)
    region: str | None = None      # specialist region
    init: str = "mae"              # "mae" | "none" | "base"
    init_path: str = ""
    lr_head: float = 3e-4          # decoder, conv stem, head
    lr_encoder: float = 0.0        # flat encoder lr (specialists); ignored when llrd is set
    llrd: float | None = 0.75      # layer-wise decay (base model): encoder layer l gets lr_head * llrd^(13 - l)
    weight_decay: float = 0.05
    warmup_epochs: int = 10
    epochs: int = 150
    val_every: int = 2
    patience: int = 30            # epochs without gain before early stop
    batch: int = 2
    grad_clip: float = 1.0
    workers: int = 16
    compile: bool = True
    seed: int = SEED
    extra: dict = field(default_factory=dict)

    @property
    def regions(self) -> tuple[str, ...]:
        return REGIONS if self.out_channels == 3 else (self.region,)

    @property
    def selection(self) -> str:
        return "Mean" if self.out_channels == 3 else self.region


# --------------------------------------------------------------------------- data

def split_ids(split: str) -> list[str]:
    if split not in ("train", "val"):
        raise ValueError("only train and val are permitted; test is sealed")
    meta = json.loads((src.B16_ROOT / "data/splits/split_metadata.json").read_text())
    if meta["split_mapping_sha256"] != SPLIT_SHA or any(meta["patient_overlap"].values()):
        raise RuntimeError("split integrity failure")
    return [r["scan_id"] for r in load_manifest(src.B16_ROOT / f"data/splits/{split}.csv", project_root=src.B16_ROOT)]


class LabelledCrops(torch.utils.data.Dataset):
    def __init__(self, ids: list[str], channels: tuple[int, ...]):
        self.ids, self.channels = ids, list(channels)
        self.augment = Compose([RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
                                RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
                                RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
                                NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
                                RandScaleIntensityd(keys="image", factors=0.1, prob=1.0),
                                RandShiftIntensityd(keys="image", offsets=0.1, prob=1.0)])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        case = self.ids[index]
        image = np.load(CACHE / "gli_train" / f"{case}.npy", mmap_mode="r")
        label = np.load(CACHE / "gli_train" / f"{case}_seg.npy", mmap_mode="r")
        rng = np.random.default_rng([torch.initial_seed() % 2 ** 32, index])
        shape = image.shape[1:]
        centre = None
        if rng.random() < 0.5:  # positive: a tumour (WT) voxel
            foreground = np.flatnonzero(np.asarray(label[2]))
            if foreground.size:
                centre = np.unravel_index(foreground[rng.integers(foreground.size)], shape)
        if centre is None:      # negative: a uniformly random voxel
            centre = [int(rng.integers(0, s)) for s in shape]
        start = [int(np.clip(c - k // 2, 0, max(s - k, 0))) for c, k, s in zip(centre, CROP, shape)]
        window = tuple(slice(b, b + k) for b, k in zip(start, CROP))
        crop = np.array(image[(slice(None),) + window], dtype=np.float32, copy=True)
        target = np.array(label[(self.channels,) + window], dtype=np.float32, copy=True)
        pad = [(0, k - s) for s, k in zip(crop.shape[1:], CROP)]
        if any(p[1] for p in pad):
            crop = np.pad(crop, [(0, 0)] + pad); target = np.pad(target, [(0, 0)] + pad)
        out = self.augment({"image": torch.from_numpy(crop), "label": torch.from_numpy(target)})
        return torch.as_tensor(out["image"]), torch.as_tensor(out["label"])


class ValidationVolumes(torch.utils.data.Dataset):
    """Whole validation volumes, normalised exactly like the baseline's evaluation transform."""

    def __init__(self, ids: list[str]):
        self.ids = ids; self.normalise = NormalizeIntensity(nonzero=True, channel_wise=True)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        case = self.ids[index]
        image = torch.from_numpy(np.load(CACHE / "gli_val" / f"{case}.npy").astype(np.float32))
        label = torch.from_numpy(np.load(CACHE / "gli_val" / f"{case}_seg.npy"))
        return case, torch.as_tensor(self.normalise(image)), label


def validation_loader(workers: int = 8) -> DataLoader:
    return DataLoader(ValidationVolumes(split_ids("val")), batch_size=1, shuffle=False, num_workers=workers,
                      collate_fn=lambda batch: batch[0])


# --------------------------------------------------------------------------- inference & metrics

def vit_probabilities(model: torch.nn.Module, image: torch.Tensor) -> torch.Tensor:
    """(C, D, H, W) sigmoid probabilities in the cached (= B9*) voxel space."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = sliding_window_inference(image[None].cuda(), roi_size=CROP, sw_batch_size=4, predictor=model,
                                          overlap=0.5, mode="gaussian")
    return torch.sigmoid(logits.float())[0]


def case_dice(prediction: torch.Tensor, truth: torch.Tensor) -> float:
    """Binary Dice; NaN when both are empty (matches b1.binary_dice)."""
    denominator = int(prediction.sum()) + int(truth.sum())
    return float("nan") if denominator == 0 else 2.0 * int((prediction & truth).sum()) / denominator


@torch.no_grad()
def validate(model: torch.nn.Module, cfg: RunConfig, loader: DataLoader, per_case: bool = False):
    model.eval()
    metric = DiceMetric(include_background=True, reduction="mean_batch"); rows = []
    channels = [REGIONS.index(r) for r in cfg.regions]
    for case, image, label in loader:
        prediction = vit_probabilities(model, image) >= 0.5
        truth = label[channels].bool().cuda()
        metric(y_pred=prediction[None], y=truth[None])
        if per_case:
            row = {"case_ID": case}
            for i, region in enumerate(cfg.regions):
                row[f"{region}_Dice"] = case_dice(prediction[i], truth[i]); row[f"{region}_volume"] = int(truth[i].sum())
            rows.append(row)
    values = metric.aggregate().cpu().tolist(); metric.reset(); model.train()
    result = {region: float(v) for region, v in zip(cfg.regions, values)}
    if cfg.out_channels == 3:
        result["Mean"] = float(np.mean(values))
    result["validation_scans"] = len(loader.dataset); result["test_scans_accessed"] = 0
    return (result, rows) if per_case else result


# --------------------------------------------------------------------------- optimisation

def encoder_layer(name: str) -> int:
    if name.startswith(("encoder.patch_embed", "encoder.pos_embed")):
        return 0
    if name.startswith("encoder.blocks."):
        return int(name.split(".")[2]) + 1
    return 13  # encoder.norm


def parameter_groups(model: ViTSeg3D, cfg: RunConfig) -> list[dict]:
    groups: dict[tuple, dict] = {}
    for name, parameter in model.named_parameters():
        no_decay = parameter.ndim <= 1 or name.endswith("pos_embed")
        if name.startswith("encoder."):
            layer = encoder_layer(name)
            lr = cfg.lr_head * cfg.llrd ** (13 - layer) if cfg.llrd else cfg.lr_encoder
            key = ("encoder", layer if cfg.llrd else -1, no_decay)
        else:
            lr, key = cfg.lr_head, ("decoder", 0, no_decay)
        group = groups.setdefault(key, {"params": [], "base_lr": lr, "lr": lr, "name": f"{key[0]}{key[1]}",
                                        "weight_decay": 0.0 if no_decay else cfg.weight_decay})
        group["params"].append(parameter)
    return list(groups.values())


def schedule(step: int, steps_per_epoch: int, cfg: RunConfig) -> float:
    warm, total = cfg.warmup_epochs * steps_per_epoch, cfg.epochs * steps_per_epoch
    if step < warm:
        return (step + 1) / warm
    return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))


# --------------------------------------------------------------------------- model init

def build_model(cfg: RunConfig) -> tuple[ViTSeg3D, dict]:
    from src.proposed.b21_vit3d import load_base_into_specialist
    torch.manual_seed(cfg.seed)
    model = ViTSeg3D(out_channels=cfg.out_channels)
    info = {"init": cfg.init, "init_path": cfg.init_path}
    if cfg.init == "mae":
        payload = torch.load(cfg.init_path, map_location="cpu", weights_only=False)
        model.encoder.load_state_dict(payload["encoder"], strict=True)
        info["mae_epoch"] = payload["epoch"]
    elif cfg.init == "base":
        payload = torch.load(cfg.init_path, map_location="cpu", weights_only=False)
        manifest = load_base_into_specialist(model, payload["model"])
        info.update({"base_epoch": payload["epoch"], "copied_parameters": len(manifest),
                     "all_hashes_verified": all(r["hash_verified"] for r in manifest)})
    elif cfg.init != "none":
        raise ValueError(cfg.init)
    return model, info


# --------------------------------------------------------------------------- run

class Run:
    def __init__(self, cfg: RunConfig):
        self.cfg = cfg
        self.result = ROOT / "results/proposed_method" / cfg.run
        self.ckpt = ROOT / "checkpoints/proposed_method" / cfg.run
        self.result.mkdir(parents=True, exist_ok=True); self.ckpt.mkdir(parents=True, exist_ok=True)

    def emit(self, message: str):
        line = f"[{datetime.now():%m-%d %H:%M:%S}] {message}"
        print(line, flush=True)
        with (self.result / "console.log").open("a") as handle:
            handle.write(line + "\n")

    def save(self, value, name: str):
        tmp = self.ckpt / f"{name}.tmp"; torch.save(value, tmp); tmp.replace(self.ckpt / name)

    def train(self, job_hours: float = 23.0) -> bool:
        """Returns True when training is finished (epochs done or early stop)."""
        cfg = self.cfg; job_start = time.time()
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True; np.random.seed(cfg.seed)
        model, init_info = build_model(cfg); model = model.cuda()
        optimizer = torch.optim.AdamW(parameter_groups(model, cfg), betas=(0.9, 0.999))
        channels = tuple(REGIONS.index(r) for r in cfg.regions)
        train_ids = split_ids("train")
        loader = DataLoader(LabelledCrops(train_ids, channels), batch_size=cfg.batch, shuffle=True, drop_last=True,
                            num_workers=cfg.workers, pin_memory=True, persistent_workers=True, prefetch_factor=4)
        val_loader = validation_loader()
        steps_per_epoch = len(loader); loss_fn = baseline_loss()
        state = {"epoch": 0, "step": 0, "best": -1.0, "best_epoch": 0, "seconds": 0.0, "done": False}
        if (self.ckpt / "latest.pth").exists():
            payload = torch.load(self.ckpt / "latest.pth", map_location="cpu", weights_only=False)
            if payload["config"] != asdict(cfg):
                raise RuntimeError("resume config mismatch")
            model.load_state_dict(payload["model"]); optimizer.load_state_dict(payload["optimizer"])
            state = payload["state"]; torch.set_rng_state(payload["rng_cpu"]); torch.cuda.set_rng_state(payload["rng_cuda"])
            self.emit(f"resume epoch={state['epoch']} best={state['best']:.4f}@{state['best_epoch']}")
        else:
            (self.result / "config.json").write_text(json.dumps({**asdict(cfg), "init_info": init_info,
                "train_scans": len(train_ids), "validation_scans": len(val_loader.dataset),
                "split_sha256": SPLIT_SHA, "test_scans_accessed": 0, "loss": "MONAI DiceLoss (baseline settings)",
                "sampling": "1:1 tumour(WT)-centred / uniformly random 128^3 crops",
                "precision": "bf16 autocast, TF32", "steps_per_epoch": steps_per_epoch}, indent=2) + "\n")
            (self.result / "epoch_metrics.csv").write_text(
                "epoch,loss,lr_head,seconds," + ",".join(f"val_{r}" for r in cfg.regions)
                + (",val_Mean" if cfg.out_channels == 3 else "") + "\n")
            self.emit(f"start {cfg.experiment} init={init_info} steps/epoch={steps_per_epoch} test_access=0")
        if state["done"]:
            return True
        step_model = model
        if cfg.compile:
            try:
                step_model = torch.compile(model)
            except Exception as error:  # noqa: BLE001
                self.emit(f"torch.compile unavailable: {error}")
        model.train()
        while state["epoch"] < cfg.epochs:
            epoch = state["epoch"] + 1; tick = time.time(); losses = []
            for image, label in loader:
                scale = schedule(state["step"], steps_per_epoch, cfg)
                for group in optimizer.param_groups:
                    group["lr"] = group["base_lr"] * scale
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = step_model(image.cuda(non_blocking=True))
                loss = loss_fn(logits.float(), label.cuda(non_blocking=True))
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite loss at step {state['step']}")
                optimizer.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip); optimizer.step()
                losses.append(float(loss.detach())); state["step"] += 1
            values = {}
            if epoch % cfg.val_every == 0 or epoch == cfg.epochs:
                values = validate(model, cfg, val_loader)
                score = values[cfg.selection]
                if score > state["best"]:
                    state["best"], state["best_epoch"] = score, epoch
                    self.save({"model": model.state_dict(), "epoch": epoch, "metrics": values,
                               "config": asdict(cfg)}, "best.pth")
            seconds = time.time() - tick; state["epoch"] = epoch; state["seconds"] += seconds
            head_lr = next(g["lr"] for g in optimizer.param_groups if g["name"].startswith("decoder"))
            with (self.result / "epoch_metrics.csv").open("a") as handle:
                cells = [f"{values[r]:.6f}" if values else "" for r in cfg.regions]
                if cfg.out_channels == 3:
                    cells.append(f"{values['Mean']:.6f}" if values else "")
                handle.write(f"{epoch},{np.mean(losses):.6f},{head_lr:.3e},{seconds:.1f}," + ",".join(cells) + "\n")
            shown = " ".join(f"{k}={v:.4f}" for k, v in values.items() if k in REGIONS + ("Mean",))
            self.emit(f"epoch {epoch}/{cfg.epochs} loss={np.mean(losses):.4f} {seconds:.0f}s {shown} "
                      f"best={state['best']:.4f}@{state['best_epoch']}")
            stop = values and epoch - state["best_epoch"] >= cfg.patience
            state["done"] = bool(stop) or epoch == cfg.epochs
            self.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "state": state,
                       "config": asdict(cfg), "rng_cpu": torch.get_rng_state(),
                       "rng_cuda": torch.cuda.get_rng_state()}, "latest.pth")
            if stop:
                self.emit(f"early stop: no gain for {cfg.patience} epochs"); return True
            if time.time() - job_start >= job_hours * 3600:
                self.emit("job time budget reached; resubmit to resume"); return False
        return True

    def evaluate_best(self) -> tuple[dict, list[dict], dict]:
        """Per-case validation metrics of best.pth; returns (metrics, rows, training state)."""
        payload = torch.load(self.ckpt / "best.pth", map_location="cpu", weights_only=False)
        model = ViTSeg3D(out_channels=self.cfg.out_channels); model.load_state_dict(payload["model"])
        metrics, rows = validate(model.cuda(), self.cfg, validation_loader(), per_case=True)
        state = torch.load(self.ckpt / "latest.pth", map_location="cpu", weights_only=False)["state"]
        with (self.result / "per_case_metrics.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        (self.result / "provenance.json").write_text(json.dumps({
            "created_utc": datetime.now(timezone.utc).isoformat(), "host": socket.gethostname(),
            "platform": platform.platform(), "python": sys.version, "torch": torch.__version__,
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0), "best_epoch": payload["epoch"],
            "checkpoint": str(self.ckpt / "best.pth"), "split_sha256": SPLIT_SHA, "test_scans_accessed": 0},
            indent=2) + "\n")
        return metrics, rows, {**state, "best_epoch_metrics": payload["metrics"]}
