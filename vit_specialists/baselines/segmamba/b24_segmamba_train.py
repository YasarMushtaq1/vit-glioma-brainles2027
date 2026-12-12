"""B24: train SegMamba with its official recipe (ge-xing/SegMamba 3_train.py, unchanged) on our split, resumable.

  source baselines/segmamba/segmamba_env.sh && python $B24/segmamba/b24_segmamba_train.py --run run_001

What is ours (everything else is the official BraTSTrainer: SegMamba(in 4, out 4, depths [2,2,2,2], feat [48,96,192,384]),
CE loss on 4 labels, SGD lr 1e-2 momentum 0.99 nesterov wd 3e-5, poly schedule, AMP, grad clip 12, batch 2, patch 128^3,
nnU-Net-style augmentation, 1000 epochs x 250 steps, validation every 2 epochs on 100 foreground patches, best/final saves):
  * datasets: train = our 792 train scans, val = our 204 validation scans (official: random 70/10/20 of all scans);
  * kept checkpoints: model weights every 50 epochs (b24_ckpt_epNNNN.pt), in addition to their own best_model_* and
    final_model_* (and their tmp_model every 100 epochs). Candidates for the pre-declared secondary row;
  * resume: a full training checkpoint (model, optimizer, AMP scaler, scheduler step, best score, epoch) after every
    validation; on restart training continues from it. The official Trainer.train() has no resume; train() below is
    its body with a start epoch added. Seeds are the framework's own (script 123, Trainer.train 42).
--smoke: tiny run (N steps/epoch, few val patches) in a separate folder, to test the pipeline and time the steps.
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

KEEP_EVERY = 50
REPO = Path(os.environ["SEGMAMBA_REPO"]); WORK = Path(os.environ["SEGMAMBA_WORK"]); B24 = Path(os.environ["B24"])
sys.path.insert(0, str(REPO))
spec = importlib.util.spec_from_file_location("segmamba_official_train", REPO / "3_train.py")
official = importlib.util.module_from_spec(spec); spec.loader.exec_module(official)  # defines BraTSTrainer; set_determinism(123)
from light_training.dataloading.dataset import MedicalDataset  # noqa: E402
from light_training.utils.lr_scheduler import PolyLRScheduler  # noqa: E402
from monai.utils import set_determinism  # noqa: E402
from torch.utils.tensorboard import SummaryWriter  # noqa: E402


def split_paths(split: str) -> list[str]:
    ids = (B24 / f"splits/{split}_ids.txt").read_text().split()
    paths = [str(WORK / "data/fullres/train" / f"{i}.npz") for i in ids]
    missing = [p for p in paths if not Path(p).exists()]
    if missing:
        raise RuntimeError(f"{len(missing)} preprocessed cases missing, e.g. {missing[:2]}")
    return paths


class ResumableTrainer(official.BraTSTrainer):
    def checkpoint_path(self) -> Path:
        return Path(self.logdir) / "latest_checkpoint.pt"

    def save_checkpoint(self, next_epoch: int):
        state = {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                 "grad_scaler": self.grad_scaler.state_dict(), "scheduler_ctr": self.scheduler.ctr,
                 "global_step": self.global_step, "best_mean_dice": self.best_mean_dice, "next_epoch": next_epoch}
        tmp = self.checkpoint_path().with_suffix(".tmp"); torch.save(state, tmp); tmp.replace(self.checkpoint_path())

    def restore(self) -> int:
        if not self.checkpoint_path().exists():
            return 0
        state = torch.load(self.checkpoint_path(), map_location="cpu")
        self.model.load_state_dict(state["model"]); self.optimizer.load_state_dict(state["optimizer"])
        self.grad_scaler.load_state_dict(state["grad_scaler"]); self.scheduler.ctr = state["scheduler_ctr"]
        self.global_step = state["global_step"]; self.best_mean_dice = state["best_mean_dice"]
        print(f"resumed from {self.checkpoint_path()} at epoch {state['next_epoch']} (best {self.best_mean_dice:.4f})", flush=True)
        return state["next_epoch"]

    def train(self, train_dataset, val_dataset=None):  # official Trainer.train (env "pytorch", scheduler "poly") + resume
        print(f"augmentation: {self.augmentation}")
        set_determinism(42 + self.local_rank)
        para = sum([np.prod(list(p.size())) for p in self.model.parameters()])
        print(f"model parameters is {para / 1000 / 1000}M ")
        self.global_step = 0
        self.model.to(self.device)
        os.makedirs(self.logdir, exist_ok=True)
        self.writer = SummaryWriter(self.logdir)
        self.train_loader, self.val_loader = self.get_multi_processor_loader(train_dataset, val_dataset)
        self.max_steps = self.max_epochs * len(self.train_loader)
        lr = self.optimizer.state_dict()["param_groups"][0]["lr"]
        self.scheduler = PolyLRScheduler(self.optimizer, initial_lr=lr, max_steps=self.max_steps)
        start = self.restore()
        for epoch in range(start, self.max_epochs):
            self.epoch = epoch
            t0 = time.time()
            self.train_epoch(epoch)
            seconds = time.time() - t0
            if (self.epoch + 1) % self.val_every == 0:
                self.validate()
                self.save_checkpoint(epoch + 1)
            if (self.epoch + 1) % KEEP_EVERY == 0:  # B24 candidates for the whole-scan-selected secondary row
                keep = Path(official.model_save_path) / f"b24_ckpt_ep{epoch + 1:04d}.pt"
                os.makedirs(keep.parent, exist_ok=True); torch.save(self.model.state_dict(), keep)
            print(f"[b24] epoch {epoch} train {seconds:.1f}s total {time.time() - t0:.1f}s best {self.best_mean_dice:.4f}", flush=True)
            with open(Path(self.logdir) / "epoch_times.jsonl", "a") as f:
                f.write(json.dumps({"epoch": epoch, "train_s": seconds, "total_s": time.time() - t0}) + "\n")
            self.model.train()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="run_001")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-steps", type=int, default=20)
    parser.add_argument("--smoke-epochs", type=int, default=2)
    args = parser.parse_args()
    logdir = B24 / "segmamba/runs" / (f"smoke_{args.run}" if args.smoke else args.run)
    official.model_save_path = str(logdir / "model")  # validation_end saves best_model_*/final_model_* here
    trainer = ResumableTrainer(env_type=official.env, max_epochs=args.smoke_epochs if args.smoke else official.max_epoch,
                               batch_size=official.batch_size, device=official.device, logdir=str(logdir),
                               val_every=official.val_every, num_gpus=official.num_gpus, master_port=17759,
                               training_script=__file__)
    if args.smoke:
        trainer.num_step_per_epoch, trainer.val_number = args.smoke_steps, 4
    train_paths, val_paths = split_paths("train"), split_paths("val")
    print(f"training data is {len(train_paths)}; validation data is {len(val_paths)} (project split)", flush=True)
    trainer.train(train_dataset=MedicalDataset(train_paths), val_dataset=MedicalDataset(val_paths))


if __name__ == "__main__":
    main()
