#!/usr/bin/env bash
# Harvest a finished probe job's reports and run the fit assertion.
# Usage: harvest.sh <job> <rev> <expected.json>
#   e.g. harvest.sh rtl-mult-pack-n3 mult_pack_n3 mult_pack/expected_n3.json
# Reports land in results/<job>/ (gitignored); numbers go into
# resources/fpga_resource_budget.md by hand (estimate -> fit-confirmed).
#
# READ-ONLY ON THE WORKER, AND MECHANICALLY REFUSED UNTIL THE FLOW IS DONE.
# The pull runs as one remote command under the job's flow lock, non-blocking
# (`flock -n .flow.lock sh ../.harvest_remote.sh <rev>`): while a flow holds
# the lock the harvest exits 3 without touching anything, the same way a
# double submission is refused. The remote helper then requires the flow's
# completion marker (.flow.done, status=0 -- written by the launcher as the
# flow's last act) and a complete, consistent report set before it streams the
# artifact set back. Nothing on the worker is deleted here: the launcher
# clears db/, the prior reports and the marker inside its own lock at the next
# submission (submit_common.sh), and ./worker_gc.sh reclaims idle build state.
# So a harvest issued too early -- on seeing fit.summary, on a stale
# sta.summary, on a second ssh session's time-shifted view -- is refused
# instead of deleting db/ under a running quartus_sta and destroying the round.
# Exit codes: 3 flow in flight; 74 no completion marker; 75 flow failed;
# 76 report set incomplete/inconsistent (each with the remote helper's reason
# on stderr). HARVEST_ALLOW_UNMARKED=1 waives ONLY the marker's presence, for a
# round launched before the marker existed; the lock is never waived.
#
# EXACTLY ONE PRIOR ROUND IS KEPT. A re-fit of the same job writes the same
# file names, so an in-place harvest used to destroy the round it is being
# compared against -- and a red gate's whole diagnostic value is in comparing
# the two. Any result set already in results/<job>/ is therefore moved aside to
# results/<job>/prev-<stamp>/ before the new one lands, and any OLDER prev-*
# set is deleted: one round of history, not an unbounded pile. The rotation
# happens only once the new set has been fetched, so a refused harvest leaves
# the local results exactly as they were.
#
# THE PATH REPORTS ARE PART OF THE SET. common/report_paths.tcl emits the
# per-corner setup-path reports that say WHERE a failing design fails; they were
# pulled by hand every time a gate went red. They are included when the job
# has them (a probe launched with --no-paths ships none, which is not an error).
set -euo pipefail
JOB=${1:?usage: harvest.sh <job> <rev> <expected.json>}
REV=${2:?}
EXPECTED=${3:?}
HERE=$(cd "$(dirname "$0")" && pwd)
DEST=${HERE}/results/${JOB}

# The remote helper is refreshed onto the worker at every harvest: one file
# beside the job dirs, replaced by an atomic rename (the same convention as the
# launcher's choose_parallel.sh) so a concurrent harvest never runs a
# half-written copy.
scp -q "${HERE}/common/harvest_remote.sh" "quartus-vm:builds/.harvest_remote.sh.$$" \
    && ssh -o BatchMode=yes quartus-vm "mv -f builds/.harvest_remote.sh.$$ builds/.harvest_remote.sh"

mkdir -p "${DEST}"
TARBALL=$(mktemp "${DEST}/.harvest.XXXXXX")
trap 'rm -f "${TARBALL}"' EXIT

# One locked remote command does the verification AND the pull, so the set it
# streams is the set it verified, from a single filesystem view.
set +e
ssh -o BatchMode=yes quartus-vm \
    "cd builds/${JOB} && flock -n -E 73 .flow.lock sh ../.harvest_remote.sh ${REV} ${HARVEST_ALLOW_UNMARKED:+--allow-unmarked}" \
    > "${TARBALL}"
rc=$?
set -e
case ${rc} in
    0) ;;
    73) echo "harvest of ${JOB} REFUSED: a flow holds builds/${JOB}/.flow.lock -- it is still running (see ./worker_status.sh); harvest after the submit task reports the flow finished"; exit 3 ;;
    74|75|76) echo "harvest of ${JOB} REFUSED (see the reason above); nothing pulled, local results untouched"; exit "${rc}" ;;
    *) echo "harvest of ${JOB} FAILED: ssh exit ${rc}; nothing pulled, local results untouched"; exit "${rc}" ;;
esac

# Rotate the previous round out of the way, stamped with ITS OWN time (the fit
# summary's mtime) rather than this harvest's, so the directory name names the
# round it holds. Only THIS probe's artifact set rotates — the harvested
# ${REV}.* reports, run.log and the marker — so unrelated files parked in the
# results dir (older campaigns' archives, hand-written notes) stay where they
# are instead of being swept into a prev- directory whose stamp misdescribes
# them.
if [ -n "$(find "${DEST}" -maxdepth 1 -type f \( -name "${REV}.*" -o -name run.log -o -name .flow.done \) -print -quit)" ]; then
    if [ -f "${DEST}/${REV}.fit.summary" ]; then
        STAMP=$(date -u -r "${DEST}/${REV}.fit.summary" +%Y%m%dT%H%M%SZ)
    else
        STAMP=$(date -u +%Y%m%dT%H%M%SZ)
    fi
    rm -rf "${DEST}"/prev-*
    mkdir -p "${DEST}/prev-${STAMP}"
    find "${DEST}" -maxdepth 1 -type f \( -name "${REV}.*" -o -name run.log -o -name .flow.done \) \
        -exec mv -t "${DEST}/prev-${STAMP}/" {} +
    echo "previous round set aside in results/${JOB}/prev-${STAMP}/"
fi

tar xf "${TARBALL}" -C "${DEST}"
[ -f "${DEST}/.flow.done" ] && echo "harvested ${JOB}: $(cat "${DEST}/.flow.done")"

# --fit-rpt adds the LUTRAM figures (memory LABs / memory ALMs / MLAB bits),
# which have no fit-summary line; it is a no-op for designs with no LUTRAM.
python3 "${HERE}/common/parse_fit.py" \
    --fit "${DEST}/${REV}.fit.summary" \
    --fit-rpt "${DEST}/${REV}.fit.rpt" \
    --sta "${DEST}/${REV}.sta.summary" \
    --expected "${HERE}/${EXPECTED}"
