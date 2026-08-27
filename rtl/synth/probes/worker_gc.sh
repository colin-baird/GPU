#!/usr/bin/env bash
# Reclaim worker disk: delete db/ and incremental_db/ from job dirs that are
# NOT in flight and whose flow finished more than <days> ago (default 7).
# harvest.sh is read-only on the worker and the launcher clears a job dir's
# build state only at its next submission, so a job that is fitted once and
# never resubmitted keeps its db/ (tens of MB to a few GB) until this runs.
# Usage: worker_gc.sh [days] [--dry-run]
# Each deletion runs under the job's flow lock, non-blocking: a dir whose flow
# is running is skipped, never raced. Reports and markers are never touched --
# only the two database directories go, which is exactly what the next
# submission would clear anyway.
set -euo pipefail
DAYS=7; DRY=
for a in "$@"; do
    case $a in
        --dry-run) DRY=1 ;;
        ''|*[!0-9]*) echo "usage: $0 [days] [--dry-run]" >&2; exit 1 ;;
        *) DAYS=$a ;;
    esac
done

ssh -o BatchMode=yes -o ConnectTimeout=10 quartus-vm "
    days=${DAYS}; dry=${DRY:-0}
    echo \"before: \$(df -h / | awk 'NR==2 {print \$4}') free\"
    for d in builds/*/; do
        d=\${d%/}
        [ \"\$d\" = builds/ssh-test ] && continue   # the provisioning smoke build: the known-good reference, kept
        [ -d \"\$d/db\" ] || [ -d \"\$d/incremental_db\" ] || continue
        # Young build state stays: a marker or db written within the window
        # belongs to a round somebody may still be looking at.
        if [ -n \"\$(find \"\$d\" -maxdepth 1 \( -name .flow.done -o -name db \) -mtime -\$days -print -quit)\" ]; then
            echo \"keep   \$d (younger than \$days days)\"; continue
        fi
        size=\$(du -sh \"\$d/db\" \"\$d/incremental_db\" 2>/dev/null | awk '{s=s\" \"\$1} END {print s}')
        if [ \"\$dry\" = 1 ]; then
            echo \"would  \$d:\$size\"; continue
        fi
        if flock -n \"\$d/.flow.lock\" rm -rf \"\$d/db\" \"\$d/incremental_db\" 2>/dev/null; then
            echo \"freed  \$d:\$size\"
        else
            echo \"skip   \$d (flow in flight)\"
        fi
    done
    echo \"after:  \$(df -h / | awk 'NR==2 {print \$4}') free\"
"
