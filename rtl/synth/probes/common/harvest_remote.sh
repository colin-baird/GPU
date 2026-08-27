#!/bin/sh
# Runs ON THE WORKER, inside builds/<job>/, UNDER THE JOB'S FLOW LOCK -- the
# harvester invokes it as
#   flock -n -E 73 .flow.lock sh ../.harvest_remote.sh <rev> [--allow-unmarked]
# so it cannot run while a flow holds the lock (exit 73 = refused, from flock).
# It verifies that the flow which produced the job dir's reports ran to
# completion, then streams the artifact set to stdout as a tar archive.
#
# READ-ONLY: nothing here deletes or rewrites anything in the job dir. The
# launcher (submit_common.sh::probe_launch_cmd) owns every destructive step --
# it clears db/, incremental_db/, the prior round's reports and the completion
# marker inside its own lock before the flow starts, and writes .flow.done
# (status=<flow exit> finished=<utc> rev=<rev>) as the flow's last act. So:
#   - a report present in the dir was produced by the flow the marker records;
#   - no marker means the flow never finished (killed, timed out, holder hung
#     up) -- or was launched before the marker existed (--allow-unmarked, the
#     one-time transition for such a round, still refuses under a held lock).
#
# Exit codes (distinct from the flow's own statuses and from flock's 73):
#   74  no .flow.done marker
#   75  the marker records a nonzero flow status
#   76  the report set is incomplete, or a report was written after the flow
#       ended / the STA summary predates the fit summary (a hand-run stage)
set -eu
rev=${1:?usage: harvest_remote.sh <rev> [--allow-unmarked]}
allow_unmarked=${2:-}

if [ -f .flow.done ]; then
    status=$(sed -n 's/^status=\([0-9]*\).*/\1/p' .flow.done)
    if [ "${status:-}" != 0 ]; then
        echo "harvest REFUSED: the flow did not succeed -- .flow.done says '$(cat .flow.done)'; read run.log" >&2
        exit 75
    fi
elif [ "${allow_unmarked}" = --allow-unmarked ]; then
    echo "WARNING: harvesting $(pwd) WITHOUT a completion marker (HARVEST_ALLOW_UNMARKED); completion is unverified" >&2
else
    echo "harvest REFUSED: no .flow.done in $(pwd) -- the flow has not finished (killed, timed out, or holder hung up), or it was launched before the completion marker existed (HARVEST_ALLOW_UNMARKED=1 for that one case)" >&2
    exit 74
fi

set -- "${rev}.fit.summary" "${rev}.fit.rpt" "${rev}.sta.summary" "${rev}.sta.rpt" run.log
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
if [ "${rev}.fit.summary" -nt "${rev}.sta.summary" ]; then
    echo "harvest REFUSED: ${rev}.sta.summary predates ${rev}.fit.summary -- the STA numbers are not this fit's" >&2
    exit 76
fi

# The per-corner path reports, when the flow ran report_paths.tcl; a probe
# launched --no-paths ships none, which is not an error.
paths=$(ls "${rev}".paths_*.rpt 2>/dev/null || true)
[ -f .flow.done ] && set -- "$@" .flow.done
# shellcheck disable=SC2086  # $paths is a whitespace-separated file list
tar cf - "$@" ${paths}
