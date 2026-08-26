#!/bin/sh
# Pick the --parallel=N value a flow's quartus_fit and quartus_sta run at
# (quartus_map stays single-threaded -- see submit_common.sh), from how many
# OTHER job directories currently hold a flow lock at the moment it starts:
#   0 others -> 8   (the flow has the VM's 8 vCPUs to itself)
#   1 other  -> 4   (two flows share them)
#   2+ others -> 2  (three or more: RAM is the binding constraint at 15 GB --
#                    a whole-SM fit peaks at ~5.5 GB single-threaded and
#                    higher with threads)
# Usage (on the worker, from INSIDE the flow's own flock, so the caller's lock
# is already held and is excluded by the -1 below):
#   sh ../.choose_parallel.sh <builds-dir> [override]
# A non-empty <override> is returned verbatim: QUARTUS_PARALLEL=<n> on a submit
# pins the value, which is how a ledger number is reproduced -- fitter results
# are NOT invariant under N (the same netlist places differently at 1 and 8),
# so a gate that must be re-checked against a prior round is pinned to that
# round's N.
# The chosen value is what the launcher writes as the first line of run.log.
builds=${1:?usage: choose_parallel.sh <builds-dir> [override]}
override=${2:-}
if [ -n "$override" ]; then echo "$override"; exit 0; fi
held=0
for f in "$builds"/*/.flow.lock; do
    [ -e "$f" ] || continue
    flock -n "$f" -c true 2>/dev/null || held=$((held + 1))
done
others=$((held - 1))
[ "$others" -lt 0 ] && others=0
if   [ "$others" -eq 0 ]; then echo 8
elif [ "$others" -eq 1 ]; then echo 4
else echo 2
fi
