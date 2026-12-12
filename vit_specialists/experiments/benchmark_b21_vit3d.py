"""Stage 0 benchmark for the B21 ViT-S/8: parameters, FLOPs, memory, step time, loader and inference cost.

No training of note happens here: synthetic tensors drive the step-time loops, an untrained model
drives the inference timing. Only TRAIN and VALIDATION manifests are read; test access = 0.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import socket
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from monai.data import DataLoader, Dataset
from monai.inferers import sliding_window_inference
from monai.losses import DiceLoss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src  # noqa: E402  (extends src with the champion's read-only sources)
from src.data.brats_dataset import load_manifest  # noqa: E402
from src.data.transforms import build_train_transforms, build_validation_transforms  # noqa: E402
from src.proposed.b21_vit3d import CROP, MAE3D, ViTEncoder3D, ViTSeg3D, forward_flops, parameter_counts  # noqa: E402

B16 = src.B16_ROOT
RESULT = ROOT / "results/proposed_method/b21_vit3d"
TRAIN_SCANS, VAL_SCANS = 792, 204
CNN_EPOCH_MIN_RTX5090 = 10.0
# the baseline's loss (official_src/modules/training.py:166), used for a realistic step
LOSS = DiceLoss(smooth_nr=0, smooth_dr=1e-5, squared_pred=True, to_onehot_y=False, sigmoid=True)


def args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[2, 4])
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--loader-scans", type=int, default=48)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 8) - 1))
    p.add_argument("--inference-scans", type=int, default=4)
    p.add_argument("--skip-cnn", action="store_true")
    p.add_argument("--cnn-only", action="store_true", help="rerun only the CNN timing; merge into benchmark.json")
    return p.parse_args()


def sync():
    torch.cuda.synchronize()


def step_benchmark(model, batch, steps, warmup, mae=False):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05)
    x = torch.randn(batch, 4, *CROP, device="cuda")
    y = (torch.rand(batch, model.out_channels if not mae else 1, *CROP, device="cuda") > 0.95).float()
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); times = []
    for index in range(warmup + steps):
        sync(); tick = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x)
        loss = out[0] if mae else LOSS(out.float(), y)
        optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step(); sync()
        if index >= warmup:
            times.append(time.perf_counter() - tick)
    step = statistics.median(times)
    return {"batch": batch, "median_step_s": step, "p90_step_s": sorted(times)[int(0.9 * len(times)) - 1],
            "peak_memory_GiB": torch.cuda.max_memory_allocated() / 2 ** 30,
            "steps_per_epoch": math.ceil(TRAIN_SCANS / batch),
            "gpu_epoch_min": math.ceil(TRAIN_SCANS / batch) * step / 60}


def guarded(fn, *a, **k):
    try:
        return fn(*a, **k)
    except torch.OutOfMemoryError as error:
        torch.cuda.empty_cache(); return {"error": "OOM", "detail": str(error).splitlines()[0]}
    except Exception as error:  # noqa: BLE001 - recorded, not hidden
        torch.cuda.empty_cache(); return {"error": type(error).__name__, "detail": str(error)[:300]}


def loader_benchmark(scans, workers):
    records = load_manifest(B16 / "data/splits/train.csv")[:scans]
    loader = DataLoader(Dataset(records, transform=build_train_transforms(CROP)), batch_size=1,
                        num_workers=workers, shuffle=False)
    tick = time.perf_counter(); count = 0
    for _ in loader:
        count += 1
    seconds = time.perf_counter() - tick
    return {"scans": count, "workers": workers, "seconds": seconds, "scans_per_s": count / seconds,
            "epoch_min_if_loader_bound": TRAIN_SCANS / (count / seconds) / 60}


def validation_images(n):
    records = load_manifest(B16 / "data/splits/val.csv")[:n]
    transform = build_validation_transforms()
    return [(r["scan_id"], transform(r)["image"].unsqueeze(0)) for r in records]


def time_inference(predict, images):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); times = []
    with torch.inference_mode():
        predict(images[0][1].cuda())  # warm-up
        for _, image in images:
            image = image.cuda(); sync(); tick = time.perf_counter(); predict(image); sync()
            times.append(time.perf_counter() - tick)
    return {"scans": len(images), "shape": list(images[0][1].shape[2:]), "mean_s_per_scan": statistics.mean(times),
            "peak_memory_GiB": torch.cuda.max_memory_allocated() / 2 ** 30}


def vit_predictor(model):
    def predict(image):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return sliding_window_inference(image, roi_size=CROP, sw_batch_size=4, predictor=model,
                                            overlap=0.5, mode="gaussian")
    return predict


def cnn_inference(images):
    """B9* + B14 on the same scans, exactly as the B16 evaluator calls them (fp16 autocast, 240x240x160)."""
    from experiments import evaluate_b16_b9star_b14_ensemble as b16
    from experiments import train_b9_regional_et as b9_module
    from src.modules.training import inference
    from src.proposed.b15_contrast_et import build_from_b14_checkpoint, resolve_b14_best_checkpoint
    from src.proposed.letr_seg import LETRSeg
    before = b16.source_integrity()
    # b16.models() rebuilds B9* via the B1/B7 checkpoints, which this bundle does not ship. The B9*
    # checkpoint holds every weight, so build the bare architecture and load it strictly instead.
    source = LETRSeg(); source.record_diagnostics = False
    b9 = b9_module.B9RegionalET(source)
    b9.load_state_dict(torch.load(b16.B9_CKPT, map_location="cpu", weights_only=False)["model_state_dict"], strict=True)
    b9 = b9.cuda().eval()
    b14, _ = build_from_b14_checkpoint(resolve_b14_best_checkpoint(b16.PROJECT), "cuda"); b14.eval()
    def predict(image):
        return inference(image, "cuda", b9), inference(image, "cuda", b14)
    result = time_inference(predict, images)
    if b16.source_integrity() != before:
        raise RuntimeError("CNN checkpoint hashes changed")
    count = lambda m: sum(p.numel() for p in m.parameters())
    result.update({"B9star_parameters": count(b9), "B14_parameters": count(b14),
                   "checkpoint_sha256_verified_before_and_after": True})
    del b9, b14; torch.cuda.empty_cache()
    return result


def main():
    a = args(); RESULT.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True; torch.manual_seed(3)
    out = {"created_utc": datetime.now(timezone.utc).isoformat(), "host": socket.gethostname(),
           "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
           "python": platform.python_version(), "crop": list(CROP), "test_scans_accessed": 0}
    log = lambda key: print(f"[{key}] {json.dumps(out[key], default=str)}", flush=True)
    if a.cnn_only:
        out = json.loads((RESULT / "benchmark.json").read_text())
        out["cnn_inference"] = guarded(cnn_inference, validation_images(a.inference_scans)); log("cnn_inference")
        (RESULT / "benchmark.json").write_text(json.dumps(out, indent=2, default=str) + "\n")
        write_markdown(out); print("benchmark=DONE test_access=0", flush=True); return

    for patch in (8, 16):
        name = f"patch{patch}"
        model = ViTSeg3D(3, patch=patch).cuda()
        out[name] = {"parameters": parameter_counts(model),
                     "forward_GFLOPs_128": forward_flops(model, CROP, "cuda") / 1e9, "train": {}}
        for batch in a.batch_sizes:
            out[name]["train"][f"bs{batch}"] = guarded(step_benchmark, model, batch, a.steps, a.warmup)
        log(name)
        if patch == 8:
            compiled = guarded(lambda: torch.compile(ViTSeg3D(3, patch=8).cuda()))
            out[name]["train"]["bs2_compiled"] = (compiled if isinstance(compiled, dict)
                                                  else guarded(step_benchmark, compiled, 2, a.steps, 10))
            log(name)
            out[name]["inference_untrained"] = guarded(time_inference, vit_predictor(model.eval()),
                                                       validation_images(a.inference_scans))
            log(name)
        del model; torch.cuda.empty_cache()

    out["mae"] = {}
    for batch in (2, 4, 8):
        mae = MAE3D(ViTEncoder3D()).cuda()
        mae.out_channels = 1
        out["mae"][f"bs{batch}"] = guarded(step_benchmark, mae, batch, a.steps, a.warmup, mae=True)
        out["mae"]["parameters"] = sum(p.numel() for p in mae.parameters())
        del mae; torch.cuda.empty_cache()
    log("mae")

    out["loader"] = guarded(loader_benchmark, a.loader_scans, a.workers); log("loader")
    if not a.skip_cnn:
        out["cnn_inference"] = guarded(cnn_inference, validation_images(a.inference_scans)); log("cnn_inference")

    (RESULT / "benchmark.json").write_text(json.dumps(out, indent=2, default=str) + "\n")
    write_markdown(out)
    print("benchmark=DONE test_access=0", flush=True)


def fmt(value, spec=".2f"):
    return format(value, spec) if isinstance(value, (int, float)) else "—"


def write_markdown(o):
    p8, p16 = o["patch8"], o["patch16"]
    rows = []
    for label, block in (("ViT-S/8", p8), ("ViT-S/16 (fallback)", p16)):
        for key, r in block["train"].items():
            if "error" in r:
                rows.append(f"| {label} | {key} | {r['error']} | | | |"); continue
            rows.append(f"| {label} | {key.replace('bs', '').replace('_compiled', ' (torch.compile)')} | "
                        f"{fmt(r['peak_memory_GiB'], '.1f')} | {fmt(r['median_step_s'], '.3f')} | "
                        f"{r['steps_per_epoch']} | {fmt(r['gpu_epoch_min'], '.1f')} |")
    mae_rows = [f"| {k.replace('bs', '')} | {fmt(r.get('peak_memory_GiB'), '.1f')} | {fmt(r.get('median_step_s'), '.3f')} | "
                f"{fmt(r.get('gpu_epoch_min'), '.1f')} |" for k, r in o["mae"].items() if k.startswith("bs")]
    inf, cnn, ld = p8.get("inference_untrained", {}), o.get("cnn_inference", {}), o["loader"]
    pc = p8["parameters"]
    text = f"""# B21 ViT-S/8 — Stage 0 benchmark

{o['gpu']}, PyTorch {o['torch']} (CUDA {o['cuda']}), bf16 autocast, TF32 on. Crop 128×128×128, synthetic tensors for step timing. Test scans accessed: 0.

## Size

| Part | Parameters |
|---|---:|
| Encoder (ViT-S/8, 12 × 384, 6 heads) | {pc['encoder']:,} |
| Conv stem (1, 1/2, 1/4) | {pc['conv_stem']:,} |
| Decoder | {pc['decoder']:,} |
| Head (3 channels) | {pc['head']:,} |
| **Total** | **{pc['total']:,}** |

Forward FLOPs per 128³ crop: **{p8['forward_GFLOPs_128']:.0f} GFLOPs** (ViT-S/8); {p16['forward_GFLOPs_128']:.0f} GFLOPs (ViT-S/16 fallback, {p16['parameters']['total']:,} parameters).

## Training step (AdamW, baseline Dice loss, grad clip 1.0)

| Model | Batch | Peak memory (GiB) | Step (s) | Steps / epoch | GPU time / epoch (min) |
|---|---|---:|---:|---:|---:|
{chr(10).join(rows)}

GPU time per epoch = steps × median step, 792 training scans. Data loading measured separately:
{ld.get('workers', '—')} workers sustain {fmt(ld.get('scans_per_s'), '.1f')} scans/s with the baseline training transforms at 128³,
which alone would take {fmt(ld.get('epoch_min_if_loader_bound'), '.1f')} min per epoch.

## MAE pretraining step (75% masking, decoder 256 × 4)

| Batch | Peak memory (GiB) | Step (s) | GPU time / 792 scans (min) |
|---|---:|---:|---:|
{chr(10).join(mae_rows)}

## Inference per validation scan

| Model | Window | Time per scan (s) | Peak memory (GiB) |
|---|---|---:|---:|
| ViT-S/8 (untrained, timing only) | 128³, overlap 0.5, Gaussian, sw batch 4 | {fmt(inf.get('mean_s_per_scan'))} | {fmt(inf.get('peak_memory_GiB'), '.1f')} |
| B9* + B14 (B16 members, both) | 240×240×160, overlap 0.5, constant | {fmt(cnn.get('mean_s_per_scan'))} | {fmt(cnn.get('peak_memory_GiB'), '.1f')} |

Scan shape after the baseline's evaluation transforms: {inf.get('shape', '—')}.

## CNN reference

The CNN models (B9*, B14) trained at about 10 min per epoch on one RTX 5090 with 224×224×144 crops, batch 1.
"""
    (RESULT / "benchmark.md").write_text(text)


if __name__ == "__main__":
    main()
