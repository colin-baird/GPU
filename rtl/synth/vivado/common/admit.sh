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
# xcku5p peaked at 4.96 GB RSS -- on a 16 GB VM that is also serving Quartus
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
#
# THE THREAD COUNT IS A RAM DECISION TOO. `synth_design` at N threads forks
# HELPER PROCESSES -- about min(N, 4) of them -- and under Rosetta every one
# is a full x86 image costing ~4 GB, while the flow's own "Memory (MB): peak"
# line reports the main process alone. So the ~5 GB figure above is a
# SINGLE-process figure: a whole-SM synthesis at 8 threads is five processes
# and an OOM, at 2 threads three processes and 12 GB (the measurements are in
# resources/vivado_synthesis_worker.md, rule V1). The ladder below is
# therefore capped by free memory at ~4 GB per thread beyond the first: at
# 13.5 GB available that is 2 threads, not 8. VIVADO_THREADS pins past the
# cap; a whole-SM job should pin 1 rather than trust the estimate on a VM it
# shares.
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
if   [ "$others" -eq 0 ]; then thr=8
elif [ "$others" -eq 1 ]; then thr=4
else thr=2
fi
# ... capped by RAM: one process for the first thread (the floor), ~4 GB per
# helper process after it (VIVADO_MB_PER_THREAD to override the estimate).
per_thr_mb=${VIVADO_MB_PER_THREAD:-4096}
ram_thr=$(( 1 + (avail_mb - floor_mb) / per_thr_mb ))
[ "$ram_thr" -lt 1 ] && ram_thr=1
[ "$ram_thr" -lt "$thr" ] && thr=$ram_thr
echo "$thr"
