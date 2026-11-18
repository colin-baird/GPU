#!/usr/bin/env bash
# Harvest a finished Vivado probe job's reports and run the assertion.
# Usage: harvest.sh <job> <rev> <expected.json>
#   e.g. harvest.sh vv-alu-unit alu_unit alu_unit/expected.json
# Reports land in results/<job>/ (gitignored) beside the job's provenance.txt
# and a summary.json; the verdict row goes to the tracked results_index.tsv,
# which a dirty or missing provenance leaves alone unless VV_INDEX_ALLOW_DIRTY=1.
#
# READ-ONLY ON THE WORKER, AND MECHANICALLY REFUSED UNTIL THE FLOW IS DONE --
# the same three mechanisms the Quartus harvest uses, for the same reasons:
# the pull runs as ONE remote command under the job's flow lock, non-blocking,
# so a flow in flight is a refusal (exit 3); the remote helper requires the
# flow's completion marker with status=0 and a complete report set; and nothing
# on the worker is deleted here (flow.sh clears the prior round inside its own
# lock at the next submission).
# Exit codes: 3 flow in flight; 74 no completion marker; 75 flow failed;
# 76 report set incomplete. HARVEST_ALLOW_UNMARKED=1 waives ONLY the marker's
# presence; the lock is never waived.
#
# EXACTLY ONE PRIOR ROUND IS KEPT. A re-fit of the same job writes the same
# file names, and a red gate's whole diagnostic value is in comparing the two,
# so any result set already in results/<job>/ is moved aside to
# results/<job>/prev-<stamp>/ before the new one lands, and any OLDER prev-*
# set is deleted. The rotation happens only once the new set has been fetched,
# so a refused harvest leaves the local results exactly as they were.
set -euo pipefail
JOB=${1:?usage: harvest.sh <job> <rev> <expected.json>}
REV=${2:?}
EXPECTED=${3:?}
HERE=$(cd "$(dirname "$0")" && pwd)
DEST=${HERE}/results/${JOB}
VV_HOST=${VV_HOST:-quartus-vm}

scp -q "${HERE}/common/harvest_remote.sh" "${VV_HOST}:builds/.vivado_harvest_remote.sh.$$" \
    && ssh -o BatchMode=yes "${VV_HOST}" "mv -f builds/.vivado_harvest_remote.sh.$$ builds/.vivado_harvest_remote.sh"

mkdir -p "${DEST}"
TARBALL=$(mktemp "${DEST}/.harvest.XXXXXX")
trap 'rm -f "${TARBALL}"' EXIT

set +e
ssh -o BatchMode=yes "${VV_HOST}" \
    "cd builds/${JOB} && flock -n -E 73 .flow.lock sh ../.vivado_harvest_remote.sh ${REV} ${HARVEST_ALLOW_UNMARKED:+--allow-unmarked}" \
    > "${TARBALL}"
rc=$?
set -e
case ${rc} in
    0) ;;
    73) echo "harvest of ${JOB} REFUSED: a flow holds builds/${JOB}/.flow.lock -- it is still running (see ./worker_status.sh)"; exit 3 ;;
    74|75|76) echo "harvest of ${JOB} REFUSED (see the reason above); nothing pulled, local results untouched"; exit "${rc}" ;;
    *) echo "harvest of ${JOB} FAILED: ssh exit ${rc}; nothing pulled, local results untouched"; exit "${rc}" ;;
esac

# The previous round is stamped with ITS OWN time (the metrics file's mtime),
# so the directory name names the round it holds. Only this probe's artifact
# set rotates; unrelated files parked in the results dir stay where they are.
if [ -n "$(find "${DEST}" -maxdepth 1 -type f \( -name "${REV}.*" -o -name run.log -o -name .flow.done -o -name provenance.txt -o -name summary.json \) -print -quit)" ]; then
    if [ -f "${DEST}/${REV}.metrics.txt" ]; then
        STAMP=$(date -u -r "${DEST}/${REV}.metrics.txt" +%Y%m%dT%H%M%SZ)
    else
        STAMP=$(date -u +%Y%m%dT%H%M%SZ)
    fi
    rm -rf "${DEST}"/prev-*
    mkdir -p "${DEST}/prev-${STAMP}"
    find "${DEST}" -maxdepth 1 -type f \( -name "${REV}.*" -o -name run.log -o -name .flow.done -o -name provenance.txt -o -name summary.json \) \
        -exec mv -t "${DEST}/prev-${STAMP}/" {} +
    echo "previous round set aside in results/${JOB}/prev-${STAMP}/"
fi

tar xf "${TARBALL}" -C "${DEST}"
[ -f "${DEST}/.flow.done" ] && echo "harvested ${JOB}: $(cat "${DEST}/.flow.done")"

python3 "${HERE}/common/parse_vivado.py" \
    --metrics "${DEST}/${REV}.metrics.txt" \
    --util    "${DEST}/${REV}.util.rpt" \
    --route   "${DEST}/${REV}.route.rpt" \
    --expected "${HERE}/${EXPECTED}" \
    --job "${JOB}" --provenance "${DEST}/provenance.txt" \
    --summary "${DEST}/summary.json" --index "${HERE}/results_index.tsv" \
    ${VV_INDEX_ALLOW_DIRTY:+--allow-dirty}
