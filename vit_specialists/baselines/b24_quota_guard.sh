# B24 disk-space guard (addendum 05). Source from a job script, then:
#   quota_require                 abort now if free quota < B24_MIN_FREE_GIB (or the quota cannot be read)
#   guarded CMD ARGS...           run CMD; every B24_QUOTA_POLL s check free quota and stop CMD (TERM, then KILL) if it
#                                 drops below B24_MIN_FREE_GIB; returns CMD's exit code, or 97 if the guard stopped it
# Free quota = hard limit - used, from `beegfs-ctl --getquota --uid` (the per-user $HOME quota that caused addenda
# 02-04). Nothing here writes to $HOME except the job's own log lines.
B24_MIN_FREE_GIB=${B24_MIN_FREE_GIB:-20}
B24_QUOTA_POLL=${B24_QUOTA_POLL:-20}

quota_free_gib() {
  beegfs-ctl --getquota --uid "$(id -u)" 2>/dev/null | awk -F'|' -v user="$(id -un)" '
    function gib(s,   a, n) { n = split(s, a, " "); if (a[1] == "unlimited") return -1;
      if (a[2] == "TiB") return a[1] * 1024; if (a[2] == "GiB") return a[1]; if (a[2] == "MiB") return a[1] / 1024;
      if (a[2] == "KiB") return a[1] / 1048576; if (a[2] == "Byte" || a[2] == "B") return a[1] / 1073741824; return -2 }
    { name = $1; gsub(/ /, "", name) }
    name == user { used = gib($4); hard = gib($5);
      if (hard == -1) { print 999999; exit } if (used < 0 || hard < 0) exit; printf "%.2f\n", hard - used; exit }'
}

_below_min() { awk -v f="$1" -v m="$B24_MIN_FREE_GIB" 'BEGIN { exit !(f < m) }'; }

quota_require() {
  local free; free=$(quota_free_gib)
  if [ -z "$free" ]; then echo "B24 QUOTA GUARD: cannot read the quota (beegfs-ctl); aborting" >&2; exit 96; fi
  if _below_min "$free"; then echo "B24 QUOTA GUARD: free quota $free GiB < $B24_MIN_FREE_GIB GiB; aborting" >&2; exit 97; fi
  echo "B24 QUOTA GUARD: free quota $free GiB (minimum $B24_MIN_FREE_GIB GiB)"
}

guarded() {
  quota_require
  "$@" &
  local pid=$! free stopped=0 rc
  while kill -0 "$pid" 2>/dev/null; do
    free=$(quota_free_gib)
    if [ -n "$free" ] && _below_min "$free"; then
      echo "B24 QUOTA GUARD: free quota $free GiB < $B24_MIN_FREE_GIB GiB; stopping: $*" >&2
      pkill -TERM -P "$pid" 2>/dev/null; kill -TERM "$pid" 2>/dev/null; sleep 30
      pkill -KILL -P "$pid" 2>/dev/null; kill -KILL "$pid" 2>/dev/null; stopped=1; break
    fi
    sleep "$B24_QUOTA_POLL"
  done
  rc=0; wait "$pid" || rc=$?  # `|| rc=` keeps set -e from ending the job before the guard reports
  [ "$stopped" = 1 ] && return 97
  return $rc
}
