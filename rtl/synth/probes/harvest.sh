#!/usr/bin/env bash
# Harvest a finished probe job's reports and run the fit assertion.
# Usage: harvest.sh <job> <rev> <expected.json>
#   e.g. harvest.sh rtl-mult-pack-n3 mult_pack_n3 mult_pack/expected_n3.json
# Reports land in results/<job>/ (gitignored); numbers go into
# resources/fpga_resource_budget.md by hand (estimate -> fit-confirmed).
# Deletes the remote db/ after harvesting (worker disk is tight).
#
# EXACTLY ONE PRIOR ROUND IS KEPT. A re-fit of the same job writes the same
# file names, so an in-place harvest used to destroy the round it is being
# compared against -- and a red gate's whole diagnostic value is in comparing
# the two. Any result set already in results/<job>/ is therefore moved aside to
# results/<job>/prev-<stamp>/ before the new one lands, and any OLDER prev-*
# set is deleted: one round of history, not an unbounded pile.
#
# THE PATH REPORTS ARE PART OF THE SET. common/report_paths.tcl emits the
# per-corner setup-path reports that say WHERE a failing design fails; they were
# pulled by hand every time a gate went red. They are copied here when the job
# has them (a probe launched with --no-paths ships none, which is not an error).
set -euo pipefail
JOB=${1:?usage: harvest.sh <job> <rev> <expected.json>}
REV=${2:?}
EXPECTED=${3:?}
HERE=$(cd "$(dirname "$0")" && pwd)
DEST=${HERE}/results/${JOB}

# Rotate the previous round out of the way, stamped with ITS OWN time (the fit
# summary's mtime) rather than this harvest's, so the directory name names the
# round it holds. Only THIS probe's artifact set rotates — the harvested
# ${REV}.* reports and run.log — so unrelated files parked in the results dir
# (older campaigns' archives, hand-written notes) stay where they are instead
# of being swept into a prev- directory whose stamp misdescribes them.
if [ -d "${DEST}" ] && [ -n "$(find "${DEST}" -maxdepth 1 -type f \( -name "${REV}.*" -o -name run.log \) -print -quit)" ]; then
    if [ -f "${DEST}/${REV}.fit.summary" ]; then
        STAMP=$(date -u -r "${DEST}/${REV}.fit.summary" +%Y%m%dT%H%M%SZ)
    else
        STAMP=$(date -u +%Y%m%dT%H%M%SZ)
    fi
    rm -rf "${DEST}"/prev-*
    mkdir -p "${DEST}/prev-${STAMP}"
    find "${DEST}" -maxdepth 1 -type f \( -name "${REV}.*" -o -name run.log \) \
        -exec mv -t "${DEST}/prev-${STAMP}/" {} +
    echo "previous round set aside in results/${JOB}/prev-${STAMP}/"
fi
mkdir -p "${DEST}"

rsync -a "quartus-vm:builds/${JOB}/${REV}.fit.summary" \
         "quartus-vm:builds/${JOB}/${REV}.fit.rpt" \
         "quartus-vm:builds/${JOB}/${REV}.sta.summary" \
         "quartus-vm:builds/${JOB}/${REV}.sta.rpt" \
         "quartus-vm:builds/${JOB}/run.log" \
         "${DEST}/"

# The per-corner path reports, when the flow ran report_paths.tcl. The glob is
# expanded by the REMOTE shell, so it is tested there too: rsync would fail the
# whole harvest on a job that has none. Only reports NEWER than this run's
# fit.summary are pulled: the remote job dir keeps prior rounds' reports (only
# db/ is cleaned below), so an unqualified glob re-harvests stale reports from
# an earlier round as if they were this one's — mixing two rounds' path data
# in one results dir.
if ssh quartus-vm "ls builds/${JOB}/${REV}.paths_*.rpt" >/dev/null 2>&1; then
    ssh quartus-vm "find builds/${JOB} -maxdepth 1 -name '${REV}.paths_*.rpt' \
        ! -newer builds/${JOB}/${REV}.fit.summary -delete" 2>/dev/null || true
    if ssh quartus-vm "ls builds/${JOB}/${REV}.paths_*.rpt" >/dev/null 2>&1; then
        rsync -a "quartus-vm:builds/${JOB}/${REV}.paths_*.rpt" "${DEST}/"
    else
        echo "note: only stale prior-round path reports found in builds/${JOB}; none pulled"
    fi
else
    echo "note: no path reports in builds/${JOB} (probe launched --no-paths?)"
fi

# Prior rounds' path reports are removed with the databases so the next
# harvest's glob can only ever match reports this run produced.
ssh quartus-vm "rm -rf builds/${JOB}/db builds/${JOB}/incremental_db && rm -f builds/${JOB}/${REV}.paths_*.rpt"

# --fit-rpt adds the LUTRAM figures (memory LABs / memory ALMs / MLAB bits),
# which have no fit-summary line; it is a no-op for designs with no LUTRAM.
python3 "${HERE}/common/parse_fit.py" \
    --fit "${DEST}/${REV}.fit.summary" \
    --fit-rpt "${DEST}/${REV}.fit.rpt" \
    --sta "${DEST}/${REV}.sta.summary" \
    --expected "${HERE}/${EXPECTED}"
