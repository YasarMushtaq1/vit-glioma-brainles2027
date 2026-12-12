# B24 addendum 10 — deletion of SegMamba training-only files (owner-approved 2026-12-04)

**Approval (owner, 2026-12-04).** "After SegMamba training ends and before Stage 2 writes anything: delete the unpacked
training .npy arrays (keep the .npz originals), the tmp_model_ep*.pt files and latest_checkpoint.pt. Check that training
exited cleanly and that final_model and all 50-epoch copies load before deleting. Write a manifest."

**Procedure.**
1. SegMamba Stage 2 (job 60635) was put on hold.
2. `baselines/segmamba/b24_segmamba_cleanup.sh` runs on the login node (nohup). It waits for training job 60457 to leave
   the queue, then runs `b24_segmamba_cleanup.py`, which deletes only if all three checks pass:
   1. sacct reports `COMPLETED 0:0`, and the log contains `SEGMAMBA_TRAINING_DONE` and `[b24] epoch 1000`;
   2. the 20 50-epoch copies (ep0050–ep1000), plus exactly one `best_model` and one `final_model`, are present;
   3. each of these 22 checkpoints loads strictly into the official SegMamba architecture on the CPU.
3. Only after the deletions does it release 60635. If any check fails, nothing is deleted and 60635 stays held.

**What is deleted.**
- `work/data/fullres/train/<id>.npy` for the 792 training IDs (about 38.5 GiB). Their `.npz` and `.pkl` originals stay,
  and the validation `.npy` files are untouched.
- `runs/run_001/model/tmp_model_ep*.pt`.
- `runs/run_001/latest_checkpoint.pt`.

**Manifest:** `b24_addendum_10_manifest.json`. It records names, sizes, SHA-256 of the deleted and the kept checkpoints,
the `.npy` count, bytes and name-list hash, and the counts of the kept originals.

None of the deleted files is a Stage 2 input. Stage 2 reads only the validation `.npz`/`.npy` and the 22 kept
checkpoints.

**Corrections before anything was deleted or Stage 2 ran (2026-12-04, 22:30 HPC time).**
1. **The cleanup check stopped correctly but for a wrong reason.** Training ended `COMPLETED 0:0`, and the log has
   `SEGMAMBA_TRAINING_DONE`. But the training log numbers epochs from 0 (epoch 0 … 999 = 1000 epochs), so the line
   `[b24] epoch 1000` never exists. The check now requires `[b24] epoch 999`. Nothing had been deleted.
2. **The same numbering affects `b24_segmamba_order.py` (addendum 09).** It read best_model's save epoch from the 0-based
   log line, while the 50-epoch copies are named epoch + 1 (`b24_ckpt_ep0050` is saved after logged epoch 49). It now
   adds 1, so best_model is placed on the same scale for the pre-declared tie-break (later-saved wins).
   Stage 2 had not started.

**Re-creation and second deletion (2026-12-04, 22:35 HPC time).**
- **What happened.** SegMamba's official `MedicalDataset.__init__` calls `unpack_dataset(folder)`, which unpacks every
  `.npz` in the folder, not only the requested cases. So the first Stage 2 prediction call (22:30) recreated all 792
  training `.npy` arrays (38.5 GiB). They are identical decompressions of the kept `.npz`.
- **What I missed.** This addendum's statement that the deleted files are not Stage 2 inputs is correct, but the
  re-creation side effect was not checked before. That is my mistake.
- **Fix, within the same approval.** `b24_segmamba_cleanup_after_stage2.sh` waits until Stage 2 (60635) has left the
  queue, then deletes the 792 training `.npy` again. Their `.npz` originals stay. The result is appended to the manifest
  as `second_deletion`.
- **Prevention.** Any later SegMamba inference (the B24 test run) reads from a folder that holds only the cases being
  predicted, so the official unpacking cannot touch the training data.
