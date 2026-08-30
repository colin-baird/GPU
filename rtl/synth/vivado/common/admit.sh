#!/bin/sh
# Admission control + thread count for one Vivado flow.
#
# Runs ON THE WORKER, from INSIDE the flow's own flock (so this job's lock is
# already held and is excluded by the -1 below), invoked by flow.sh as:
#   sh ../.vivado_admit.sh <builds-dir> [thread-override]
# Prints the thread count on stdout; exits 9 if the flow must NOT start.
#
# WHY THIS EXISTS AND THE QUARTUS LADDER DOES NOT SERVE (worker doc rule V1).
# For Quartus the scarce resource is CPU and the policy is purely a thread
# ladder: any number of flows may stack, each just gets fewer threads. For
# Vivado the scarce resource is RAM. One Vivado invocation costs ~5 GB before
# the design contributes anything -- a trivial 4-stage 8-bit pipeline on
# xcku5p peaked at 4.96 GB RSS -- on a 15 GB VM that is also serving Quartus
# fits at 3-7 GB. So this helper can REFUSE, which choose_parallel.sh never
# does:
#
#   - at most 2 Vivado flows at once, counted by the .flow.tool marker the
#     launcher writes into each job dir;
#   - a free-memory floor, which is what catches the case the count cannot
#     see: a big quartus_fit already holding several GB.
#
# Refusing is the whole point. An over-committed launch does not degrade, it
# OOM-kills something -- and the something is as likely to be a Quartus fit
# four hours into a whole-SM round as it is to be this flow.
builds=${1:?usage: admit.sh <builds-dir> [thread-override]}
override=${2:-}

# MemAvailable, not MemFree: page cache is reclaimable and a VM that has been
# running fits all day will show almost no MemFree while being perfectly able
# to host another flow.
avail_mb=$(awk '/^MemAvailable:/ {print int($2 / 1024)}' /proc/meminfo)
floor_mb=${VIVADO_RAM_FLOOR_MB:-6144}

held=0
viv=0
for f in "$builds"/*/.flow.lock; do
    [ -e "$f" ] || continue
    if ! flock -n "$f" -c true 2>/dev/null; then
        held=$((held + 1))
        d=$(dirname "$f")
        if [ -f "$d/.flow.tool" ] && grep -qx vivado "$d/.flow.tool" 2>/dev/null; then
            viv=$((viv + 1))
        fi
    fi
done
others=$((held - 1));   [ "$others" -lt 0 ] && others=0
vothers=$((viv - 1));   [ "$vothers" -lt 0 ] && vothers=0

if [ "$vothers" -ge 2 ]; then
    echo "admission REFUSED: ${vothers} Vivado flows already in flight (max 2); see worker_status.sh" >&2
    exit 9
fi
if [ "$avail_mb" -lt "$floor_mb" ]; then
    echo "admission REFUSED: ${avail_mb} MB available, floor ${floor_mb} MB -- a Vivado flow needs ~5 GB and would OOM-kill a neighbour (VIVADO_RAM_FLOOR_MB to override)" >&2
    exit 9
fi

if [ -n "$override" ]; then echo "$override"; exit 0; fi

# Thread ladder over ALL flows, Vivado and Quartus alike -- they share 8 vCPUs.
if   [ "$others" -eq 0 ]; then echo 8
elif [ "$others" -eq 1 ]; then echo 4
else echo 2
fi
