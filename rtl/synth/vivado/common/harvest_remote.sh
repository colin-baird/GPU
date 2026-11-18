#!/bin/sh
# The Vivado harvest's worker-side half. Runs ON THE WORKER, in the job dir,
# UNDER THE JOB'S FLOW LOCK:
#   flock -n -E 73 .flow.lock sh ../.vivado_harvest_remote.sh <rev> [--allow-unmarked]
# so it cannot run while a flow holds the lock (73 = refused, from flock).
# Verifies that the flow which produced these reports ran to completion, then
# streams the artifact set to stdout as a tar archive.
#
# READ-ONLY: nothing here deletes or rewrites anything in the job dir. flow.sh
# owns every destructive step and writes .flow.done as its last act inside the
# lock, so a report present here was produced by the flow the marker records.
#
# Exit codes (distinct from a flow status and from flock's 73):
#   74  no .flow.done marker
#   75  the marker records a nonzero flow status
#   76  the report set is incomplete, or a report was written after the flow
#       ended (a hand-run stage)
set -eu
rev=${1:?usage: harvest_remote.sh <rev> [--allow-unmarked]}
allow_unmarked=${2:-}

if [ -f .flow.done ]; then
    status=$(sed -n 's/^status=\([0-9]*\).*/\1/p' .flow.done)
    if [ "${status:-}" != 0 ]; then
        echo "harvest REFUSED: the flow did not succeed -- .flow.done says '$(cat .flow.done)'; read run.log and ${rev}.vivado.log" >&2
        exit 75
    fi
elif [ "${allow_unmarked}" = --allow-unmarked ]; then
    echo "WARNING: harvesting $(pwd) WITHOUT a completion marker (HARVEST_ALLOW_UNMARKED); completion is unverified" >&2
else
    echo "harvest REFUSED: no .flow.done in $(pwd) -- the flow has not finished (killed, timed out, or holder hung up)" >&2
    exit 74
fi

# metrics.txt is written by build.tcl's LAST statement, so its presence is the
# proof that every stage ran and every report was emitted -- the Vivado
# analogue of the Quartus set's fit-summary/STA-summary ordering check, which
# has no counterpart here because one process writes all of these.
set -- "${rev}.metrics.txt" "${rev}.util.rpt" "${rev}.util_hier.rpt" \
       "${rev}.route.rpt" "${rev}.timing.rpt" "${rev}.vivado.log" run.log
for f in "$@"; do
    if [ ! -f "$f" ]; then
        echo "harvest REFUSED: ${f} is missing from $(pwd) -- the flow did not reach that stage" >&2
        exit 76
    fi
    if [ -f .flow.done ] && [ "$f" -nt .flow.done ]; then
        echo "harvest REFUSED: ${f} was written AFTER the flow finished (a hand-run stage?); resubmit the flow" >&2
        exit 76
    fi
done

paths=$(ls "${rev}".paths_*.rpt 2>/dev/null || true)
[ -f .flow.done ] && set -- "$@" .flow.done
# Written at staging, before the lock and admission; flow.sh rewrites run.log
# only after both. A provenance newer than run.log is a refused later
# submission's, so it is left out and the index refuses as for a missing one.
if [ -f provenance.txt ] && [ provenance.txt -nt run.log ]; then
    echo "WARNING: provenance.txt is newer than this round's run.log (a later submission staged over it); not harvested" >&2
elif [ -f provenance.txt ]; then
    set -- "$@" provenance.txt
fi
# shellcheck disable=SC2086  # $paths is a whitespace-separated file list
tar cf - "$@" ${paths}
