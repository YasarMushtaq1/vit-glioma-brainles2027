"""B24 (addendum 05): check that every saved nnU-Net checkpoint loads (none truncated by the quota failures).

  source baselines/nnunet/nnunet_env.sh && python baselines/nnunet/b24_check_checkpoints.py [--include-latest]

Loads each checkpoint_ep*.pth, checkpoint_best.pth (and checkpoint_final.pth if present) with torch.load on CPU, checks
the keys nnU-Net's own load_checkpoint reads, loads the weights into the plans' network, and prints the stored epoch.
checkpoint_latest.pth is skipped by default because the running job may be writing it. Read-only.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import torch

FOLD = Path(os.environ["nnUNet_results"]) / os.environ["DATASET_NAME"] / "nnUNetTrainer__nnUNetPlans__3d_fullres" / "fold_0"
KEYS = ("network_weights", "optimizer_state", "grad_scaler_state", "logging", "_best_ema", "current_epoch", "init_args",
        "trainer_name", "inference_allowed_mirroring_axes")


def network():
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
    plans = PlansManager(json.loads((FOLD.parent / "plans.json").read_text()))
    config = plans.get_configuration("3d_fullres")
    dataset = json.loads((FOLD.parent / "dataset.json").read_text())
    outputs = len(dataset["labels"]) - 1  # region-based: one output per region (background excluded)
    return get_network_from_plans(config.network_arch_class_name, config.network_arch_init_kwargs,
                                  config.network_arch_init_kwargs_req_import, 4, outputs, allow_init=True,
                                  deep_supervision=True)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--include-latest", action="store_true")
    args = parser.parse_args()
    names = sorted(p.name for p in FOLD.glob("checkpoint_ep*.pth")) + \
        [n for n in ("checkpoint_best.pth", "checkpoint_final.pth") if (FOLD / n).exists()]
    if args.include_latest and (FOLD / "checkpoint_latest.pth").exists():
        names.append("checkpoint_latest.pth")
    net, failed = network(), []
    for name in names:
        path = FOLD / name
        try:
            state = torch.load(path, map_location="cpu", weights_only=False)
            missing = [k for k in KEYS if k not in state]
            if missing:
                raise KeyError(f"missing keys {missing}")
            weights = {k[10:] if k.startswith("_orig_mod.") else k: v for k, v in state["network_weights"].items()}
            net.load_state_dict(weights)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
            print(f"OK   {name:28s} epoch {state['current_epoch']:4d}  {path.stat().st_size / 2**20:7.1f} MiB  sha {digest}")
        except Exception as error:  # noqa: BLE001 - report every failure, then exit non-zero
            failed.append(name); print(f"FAIL {name:28s} {type(error).__name__}: {error}")
    print(f"{len(names) - len(failed)}/{len(names)} checkpoints load")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
