#!/usr/bin/env bash
# Show what the synthesis worker has in flight: one line per job dir whose
# .flow.lock is held (job, tool, current stage resolved via the tool process
# whose cwd is that dir, the thread count it launched at from run.log's first
# line, last run.log line), then every idle job dir's completion marker, then
# free memory and the raw process list.
# Read-only -- touches nothing.
#
# BOTH TOOLS SHARE ONE builds/ TREE on one VM, so this shows both: the Quartus
# jobs (rtl-*, `parallel=N` in run.log, one process per stage) and the Vivado
# jobs (vv-*, `threads=N`, ONE process running every stage in-process -- so a
# Vivado row's stage reads `vivado` and its progress must be read from the last
# run.log line rather than from the process name). Free memory is printed
# because it is what the Vivado flow's admission control gates on: one Vivado
# invocation costs ~5 GB (rtl/synth/vivado/common/admit.sh).
# Usage: worker_status.sh
set -euo pipefail

ssh -o BatchMode=yes -o ConnectTimeout=10 quartus-vm '
    # stage_of <jobdir>: name of the quartus_* stage running in that dir.
    # Match on comm (exact stage name, held even under Rosetta) rather than
    # the full cmdline: the flock/bash/timeout/sh wrappers all carry the flow
    # string in THEIR cmdlines and would shadow the real stage.
    stage_of() {
        local dir=$1 stage pid cwd
        for stage in quartus_sh quartus_map quartus_fit quartus_sta vivado; do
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
            par=$(head -1 "$d/run.log" 2>/dev/null | grep -oE "^(parallel|threads)=[0-9]+" || echo "parallel=?")
            tool=$(cat "$d/.flow.tool" 2>/dev/null || echo quartus)
            printf "IN-FLIGHT %-26s %-7s %-12s %-11s %s\n" "$job" "$tool" "$(stage_of "$d")" "$par" "$last"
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
    echo "--- memory (the Vivado flow admission gate: ~5 GB per invocation) ---"
    free -m | head -2
    echo "--- tool processes (any origin, including pre-lock launches) ---"
    ps -eo pid,etime,args | grep -E "quartus_(sh|map|fit|sta)|(^| )vivado( |$)" | grep -v grep || echo "(none)"
'
