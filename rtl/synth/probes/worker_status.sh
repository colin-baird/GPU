#!/usr/bin/env bash
# Show what the Quartus worker has in flight: one line per job dir whose
# .flow.lock is held (job, current stage resolved via the quartus process
# whose cwd is that dir, last run.log line), then the raw process list.
# Read-only -- touches nothing.
# Usage: worker_status.sh
set -euo pipefail

ssh -o BatchMode=yes -o ConnectTimeout=10 quartus-vm '
    # stage_of <jobdir>: name of the quartus_* stage running in that dir.
    stage_of() {
        local dir=$1 pid cwd
        for pid in $(pgrep -f "quartus_(sh|map|fit|sta)" 2>/dev/null); do
            cwd=$(readlink "/proc/$pid/cwd" 2>/dev/null) || continue
            if [ "$cwd" = "$HOME/$dir" ] || [ "$cwd" = "$dir" ]; then
                ps -o comm= -p "$pid" 2>/dev/null | head -1
                return
            fi
        done
        echo "starting"
    }
    found=0
    for d in builds/*/; do
        d=${d%/}
        job=$(basename "$d")
        if [ -e "$d/.flow.lock" ] && ! flock -n "$d/.flow.lock" -c true 2>/dev/null; then
            found=1
            last=$(tail -1 "$d/run.log" 2>/dev/null | tr -d "\r" | cut -c1-100)
            printf "IN-FLIGHT %-30s %-12s %s\n" "$job" "$(stage_of "$d")" "$last"
        fi
    done
    [ "$found" -eq 0 ] && echo "no lock-held flows"
    echo "--- quartus processes (any origin, including pre-lock launches) ---"
    ps -eo pid,etime,args | grep -E "quartus_(sh|map|fit|sta)" | grep -v grep || echo "(none)"
'
