#!/usr/bin/env bash
# Harvest a finished probe job's reports and run the fit assertion.
# Usage: harvest.sh <job> <rev> <expected.json>
#   e.g. harvest.sh rtl-mult-pack-n3 mult_pack_n3 mult_pack/expected_n3.json
# Reports land in results/<job>/ (gitignored); numbers go into
# resources/fpga_resource_budget.md by hand (estimate -> fit-confirmed).
# Deletes the remote db/ after harvesting (worker disk is tight).
set -euo pipefail
JOB=${1:?usage: harvest.sh <job> <rev> <expected.json>}
REV=${2:?}
EXPECTED=${3:?}
HERE=$(cd "$(dirname "$0")" && pwd)
DEST=${HERE}/results/${JOB}
mkdir -p "${DEST}"

rsync -a "quartus-vm:builds/${JOB}/${REV}.fit.summary" \
         "quartus-vm:builds/${JOB}/${REV}.fit.rpt" \
         "quartus-vm:builds/${JOB}/${REV}.sta.summary" \
         "quartus-vm:builds/${JOB}/${REV}.sta.rpt" \
         "quartus-vm:builds/${JOB}/run.log" \
         "${DEST}/"
ssh quartus-vm "rm -rf builds/${JOB}/db builds/${JOB}/incremental_db"

python3 "${HERE}/common/parse_fit.py" \
    --fit "${DEST}/${REV}.fit.summary" \
    --sta "${DEST}/${REV}.sta.summary" \
    --expected "${HERE}/${EXPECTED}"
