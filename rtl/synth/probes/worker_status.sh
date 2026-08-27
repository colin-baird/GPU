#!/usr/bin/env bash
# Show what the Quartus worker has in flight: one line per job dir whose
# .flow.lock is held (job, current stage resolved via the quartus process
# whose cwd is that dir, the --parallel=N it launched at from run.log's first
# line, last run.log line), then every idle job dir's completion marker,
# then the raw process list.
# Read-only -- touches nothing.
# Usage: worker_status.sh
set -euo pipefail

ssh -o BatchMode=yes -o ConnectTimeout=10 quartus-vm '
    # stage_of <jobdir>: name of the quartus_* stage running in that dir.
    # Match on comm (exact stage name, held even under Rosetta) rather than
    # the full cmdline: the flock/bash/timeout/sh wrappers all carry the flow
    # string in THEIR cmdlines and would shadow the real stage.
    stage_of() {
        local dir=$1 stage pid cwd
        for stage in quartus_sh quartus_map quartus_fit quartus_sta; do
            for pid in $(pgrep -x "$stage" 2>/dev/null); do
                cwd=$(readlink "/proc/$pid/cwd" 2>/dev/null) || continue
                if [ "$cwd" = "$HOME/$dir" ] || [ "$cwd" = "$dir" ]; then
                    echo "$stage"
                    return
                fi
            done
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
            par=$(head -1 "$d/run.log" 2>/dev/null | grep -o "^parallel=[0-9]*" || echo "parallel=?")
            printf "IN-FLIGHT %-30s %-12s %-11s %s\n" "$job" "$(stage_of "$d")" "$par" "$last"
        fi
    done
    [ "$found" -eq 0 ] && echo "no lock-held flows"
    # Finished flows carry the completion marker the launcher writes; status=0 is
    # what harvest.sh requires (no marker on an idle dir = the flow died).
    echo "--- finished flows (.flow.done, harvestable when status=0) ---"
    for f in builds/*/.flow.done; do
        [ -f "$f" ] || continue
        d=$(dirname "$f")
        flock -n "$d/.flow.lock" -c true 2>/dev/null || continue
        printf "DONE      %-30s %s\n" "$(basename "$d")" "$(cat "$f")"
    done
    echo "--- quartus processes (any origin, including pre-lock launches) ---"
    ps -eo pid,etime,args | grep -E "quartus_(sh|map|fit|sta)" | grep -v grep || echo "(none)"
'
