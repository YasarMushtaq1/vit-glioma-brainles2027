# B24 addendum 02 — cluster interruption (2026-12-03)

At 02:32 HPC time both B24 jobs on node g002 were killed during a cluster outage (login node unreachable at the same time):
- nnU-Net full training, job 60038 (exit 120), after 304 epochs started; last saved checkpoint `checkpoint_latest` = 300 epochs
  completed (copy `checkpoint_ep0300.pth` kept).
- SegMamba Stage 0, job 60013, during the official preprocessing (second pass, 714/996 scans written; `.preprocessed` flag not set).

Action (no code changed):
- nnU-Net resumed with nnU-Net's own `--c` (job 60205, 10:54 HPC time), restarting at epoch 300 from `checkpoint_latest`.
  Epochs 300-303 of the killed run are repeated. Deviation: after the resume the data-augmentation / sampling random stream
  differs from an uninterrupted run (nnU-Net's own resume behaviour); training mathematics unchanged.
- SegMamba Stage 0 resubmitted unchanged (job 60206); the official preprocessing is rerun from the start and overwrites every
  output file, so no partially written file is used.
