# B1 addendum 07: Part B stopped by the quota guard; disk freed; resumed (2026-12-10)

## What happened
- Part B (job 63788, node g002) started 2026-12-10 05:19 and took the test lock (`results/b25_b1/test/attempt.lock`).
- Fold 0 was completed: 255 test scans predicted, all streamed into the running fold sums, `fold_0.done` written.
- Fold 1 predicted all 255 scans and had streamed 125 of them when the free quota reached 19.86 GiB, below the 20 GiB
  minimum. The B24 quota guard stopped the step after 35 min, as designed.
- Cause: the streamed per-scan records (running sum and sum of squares in float32, plus the packed fold masks, about
  60 MB per scan) and nnU-Net's 4 GB temporary prediction folder needed more space than the 36 GiB free at the start.
- **No score, no feature and no decision had been computed on the test set.** Nothing was printed except progress
  counters.

## Owner's decision (2026-12-10)
1. Confirm that no queued or planned job (B1 Part B, the B29 test) reads SegMamba's unpacked training arrays in
   `baselines/segmamba/work/data/fullres/train/*.npy`, then delete those arrays, keeping the `.npz` originals, with a
   manifest.
2. Resume the same test attempt with `B1_RESUME=1`. This is **the same single pre-declared attempt** continued, not a
   new one: the lock is kept, and the code hashes recorded at setup are unchanged.

## Checks done before the deletion
- No job was queued or running.
- **Not read by B1 Part B:**
  - `b25/b1_test.py`, `b25/b1_fold_stream.py`, `b25/b1_test_infer.py` and `slurm/b1_test.sbatch` contain no reference
    to SegMamba's work folder.
- **Not read by the B29 test:**
  - SegMamba test inference (`baselines/segmamba/b24_test_segmamba.py`) preprocesses the test scans into its own
    temporary `--work` folder, which is deleted afterwards.
  - The other B29 scripts read only saved predictions.
- **The arrays are recoverable:**
  - The `.npy` files are SegMamba's unpacked copies of the `.npz` originals (`light_training` `unpack_dataset`); the
    loader recreates them from the `.npz` if needed.
  - For 10 random cases (`random.Random(7)`), `npz['data']` equals `<case>.npy` and `npz['seg']` equals
    `<case>_seg.npy`, element for element.
  - The file set was exactly 996 × (`<case>.npy`, `<case>_seg.npy`).

## Deletion
- 1,992 files deleted, 55,216,992,011 bytes in total.
- Kept: 996 `.npz` and 996 `.pkl` files.
- Manifest: `results/b25_b1/addendum_07_segmamba_npy_manifest.json` (every file name and size, the equality checks,
  and how to restore), SHA-256 `c757f072b3d6879d93aa7b38636de6e6c4f7791d184346a2ed3f5727133511a2`.
- Free quota after the deletion: 71.65 GiB (before: 20.22 GiB).

## Resume
- `sbatch --export=ALL,PART=B,B1_RESUME=1 ../b1_test.sbatch`.
- **Fold 0** is skipped (`fold_0.done`).
- **Fold 1** is predicted again; `b1_fold_stream.add_fold` skips every scan whose record already contains fold 1.
  - Each record is written atomically (temporary file, then `os.replace`), so the 125 finished scans are not added
    twice.
  - The one temporary file left by the kill is overwritten.
- **Mixed inference runs for fold 1:** its first 125 scans come from the stopped run and the remaining 130 from the
  resumed run (same model and checkpoint). GPU reruns are not bit-identical (addendum 06), but the differences are of
  the size addendum 06 already measured (at most a few voxels per mask).
- **Unchanged:** the quota guard (20 GiB minimum) and every other step.
- **Planned order:**
  1. B1 Part B finishes.
  2. The B29 test runs.
  3. After the B29 test, B24's nnU-Net test predictions (`baselines/b24_test_tmp/test/nnunet_primary`) are deleted.

  They stay until the B29 test, which reuses them under its pre-declaration (§8).
