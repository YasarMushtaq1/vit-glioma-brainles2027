"""B24: nnU-Net v2 training (default nnUNetTrainer, 3d_fullres, fold 0 = our split) that also keeps every 50-epoch checkpoint.

  source baselines/nnunet/nnunet_env.sh && python baselines/nnunet/b24_nnunet_train.py [--c]

Identical to `nnUNetv2_train 240 3d_fullres 0 [--c]` (it calls nnU-Net's own run_training with the default trainer),
except that whenever nnU-Net writes checkpoint_latest.pth (every save_every = 50 epochs) a copy is kept as
checkpoint_ep{N}.pth, N = epochs completed. nnU-Net otherwise overwrites checkpoint_latest and deletes it at the end.
The kept copies are the candidates for the pre-declared secondary row (checkpoint chosen by whole-scan validation Dice with
our evaluator), together with checkpoint_best.pth and checkpoint_final.pth. Training itself is unchanged; the trainer
class name stays nnUNetTrainer, so folders and nnUNetv2_predict work as usual.
"""
import argparse
import os
import shutil
from os.path import basename, dirname, join

from nnunetv2.run.run_training import run_training
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

_original_save = nnUNetTrainer.save_checkpoint


def save_checkpoint_and_keep(self, filename: str) -> None:
    _original_save(self, filename)
    if basename(filename) == "checkpoint_latest.pth" and self.local_rank == 0 and os.path.isfile(filename):
        shutil.copyfile(filename, join(dirname(filename), f"checkpoint_ep{self.current_epoch + 1:04d}.pth"))


nnUNetTrainer.save_checkpoint = save_checkpoint_and_keep

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--c", action="store_true", help="continue from checkpoint_latest (nnU-Net's own resume)")
    args = parser.parse_args()
    run_training(os.environ["DATASET_ID"], "3d_fullres", 0, trainer_class_name="nnUNetTrainer",
                 plans_identifier="nnUNetPlans", continue_training=args.c)
