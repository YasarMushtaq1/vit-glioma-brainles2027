# B24 addendum 04 — root cause of the interruptions: home quota (2026-12-03)

Root cause of the failures in addenda 02 and 03: the per-user BeeGFS quota on $HOME is 400 GiB and was reached
(405.9 GiB used at 14:05). Every write then failed with "Disk quota exceeded":
- nnU-Net 60038 (02:32), 60205 (11:16), 60349 (14:03): could not write its console output / log -> exit 120 / 1.
  Each time the quota was pushed over by SegMamba writing data (official preprocessing; then the official loader unpacking
  `.npz` to `.npy`). This replaces "cause not established" in addendum 03.
- SegMamba official preprocessing (job 60206): 623 of the 996 `.npz` files are truncated (not valid zip files); all `.pkl`
  files are valid. These 623 files must be regenerated before any SegMamba step; the SegMamba Stage 0 results so far are void.
- Job 60350 (SegMamba Stage 0, third attempt) stopped on one of the truncated files.

nnU-Net: no checkpoint was written while the quota was exceeded (`checkpoint_latest` = `checkpoint_ep0350`, 11:06:57;
`checkpoint_best` 10:57:28; earlier copies 01:27-02:30) and the resume from `checkpoint_latest` loaded and trained normally.
Resumed with `--c` as job 60355 (14:09, epoch 350; epochs 350-387 repeated relative to 60205). Nothing else changed.

Space freed: only B24's own regenerable `.npy` files (SegMamba loader output, ~10 GiB). No file of B9*, B14, B16, B21, B22,
B23 or their data caches was touched.
