"""Read-only access to the frozen CNN members B9* and B14, with SHA-256 checks.

The B16 evaluator rebuilds B9* through the B1/B7/baseline checkpoints, which the b16_champion
bundle does not ship. The B9* checkpoint holds every weight, so the bare architecture
(LETRSeg wrapped by B9RegionalET) is built and loaded strictly instead. Inference is called
exactly as the B16 evaluator calls it (official ``inference``: fp16 autocast, 240x240x160 window).
"""
from __future__ import annotations

import torch

from experiments import evaluate_b16_b9star_b14_ensemble as b16
from experiments import train_b9_regional_et as b9_module
from src.modules.training import inference
from src.proposed.b15_contrast_et import build_from_b14_checkpoint, resolve_b14_best_checkpoint
from src.proposed.letr_seg import LETRSeg

B9_SHA, B14_SHA = b16.B9_SHA, b16.B14_SHA


def integrity() -> tuple[dict, dict]:
    """Raises if either checkpoint hash differs from the recorded B16 value."""
    return b16.source_integrity()


def load_b9star(device: str = "cuda") -> torch.nn.Module:
    source = LETRSeg(); source.record_diagnostics = False
    model = b9_module.B9RegionalET(source)
    payload = torch.load(b16.B9_CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return _freeze(model.to(device))


def load_b14(device: str = "cuda") -> torch.nn.Module:
    model, payload = build_from_b14_checkpoint(resolve_b14_best_checkpoint(b16.PROJECT), device)
    if payload["epoch"] != 20:
        raise RuntimeError("B14 best checkpoint identity mismatch")
    return _freeze(model)


def _freeze(model: torch.nn.Module) -> torch.nn.Module:
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def cnn_probabilities(model: torch.nn.Module, image: torch.Tensor) -> torch.Tensor:
    """Sigmoid probabilities (C, D, H, W) exactly as the B16 evaluator computes them."""
    return torch.sigmoid(inference(image, "cuda", model))[0].float()
