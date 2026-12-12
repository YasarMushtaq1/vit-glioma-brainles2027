#!/bin/bash
# B24 addendum 10: login-node waiter. Waits for SegMamba training (60457) to leave the queue, runs the checks + approved
# deletions (b24_segmamba_cleanup.py), then releases the held Stage 2 job (60635). If any check fails, nothing is deleted
# and 60635 stays held (the owner is told). Started with nohup; log: slurm/logs/logs/b24_segmamba_cleanup.log
set -uo pipefail
while squeue -h -j 60457 2>/dev/null | grep -q .; do sleep 300; done
sleep 60  # let sacct settle
STATE=$(sacct -j 60457 -X -n -o State,ExitCode | awk '{print $1, $2}')
echo "$(date) training ended: $STATE"
source $HOME/vit_specialists/baselines/segmamba/segmamba_env.sh >/dev/null
if python $HOME/vit_specialists/baselines/segmamba/b24_segmamba_cleanup.py --sacct "$STATE" --delete; then
  beegfs-ctl --getquota --uid $(id -u) | tail -1
  scontrol release 60635 && echo "$(date) released 60635 (SegMamba Stage 2)"
  echo CLEANUP_DONE
else
  echo "$(date) CLEANUP_FAILED: nothing deleted, 60635 still held"
fi
