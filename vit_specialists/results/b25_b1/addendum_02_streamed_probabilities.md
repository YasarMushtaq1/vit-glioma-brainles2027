# B25/B1 addendum 02 — streamed fold probabilities (storage-only change, owner-approved 2026-12-04)

**Approval (owner, 2026-12-04).** "Stream fold probabilities (keep only the 5-fold mean map), recorded in a B1 addendum
as a storage-only change."

**Change.** The 5 Dataset250 fold models are run one fold at a time, on the 204 validation scans and later on the 219
official validation scans. After each fold's probability maps are written:
1. they are added to a running sum, which becomes the 5-fold mean map, and to a running sum of squares, which gives the
   voxel-wise standard deviation;
2. a binary mask (probability ≥ 0.5) is kept, packed, to count fold overlaps;
3. the fold's own probability map is then deleted.

Only these are kept per scan: the 5-fold mean map (float16, used as the R3 base and for the "F" features), the voxel-wise
standard deviation (float16), and the 5 packed fold masks.

**Effect on the pre-declared method: none.** Every feature in pre-declaration §4 group F — the mean of the 5-fold mean
probability, the number of overlapping folds, and the mean voxel-wise std — and the R2 and R3 rows are computed from
exactly these quantities.

Disk: about 14 GiB instead of about 40 GiB.
