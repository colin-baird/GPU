#!/usr/bin/env bash
# Submit one Vivado probe to the worker VM. Usage: submit.sh <probe> [timeout-secs]
# <probe> names a row of probes.tsv: the top, the default timeout, thread
# count and constraint file (`-` for none), and the sources in compile order
# (a `.f` entry expands to its list; paths are relative to rtl/). The job dir
# is vv-<probe> with `_` as `-`, or $VV_JOB. Blocks for the whole flow; the
# README's Flow section has the launch, poll and harvest commands.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
RTL_DIR=$(cd "${RTL_DIR:-${here}/../..}" && pwd)
# Relative VV_XDC values, and the probes.tsv defaults, name files in this dir.
cd "${here}"

PROBE=${1:?usage: submit.sh <probe> [timeout-secs]}
case ${PROBE} in *[!a-z0-9_]*) row= ;; *) row=$(awk -F'\t' -v p="${PROBE}" '$1 == p' probes.tsv) ;; esac
[ -n "${row}" ] || { echo "unknown probe '${PROBE}' (probes.tsv lists the probes)"; exit 4; }
IFS=$'\t' read -r _ TOP timeout threads xdc sources <<< "${row}"
JOB=${VV_JOB:-vv-${PROBE//_/-}}
TIMEOUT=${2:-${timeout}}
if [ "${threads}" != - ]; then : "${VIVADO_THREADS:=${threads}}"; export VIVADO_THREADS; fi
if [ "${xdc}" != - ]; then VV_XDC=${VV_XDC:-${xdc}}; export VV_XDC; fi

. "${here}/submit_common.sh"

vv_check_worker
vv_refuse_if_locked "${JOB}"

SOURCES=()
for s in ${sources}; do
    [ -f "${RTL_DIR}/${s}" ] || { echo "probe ${PROBE}: no file ${s} under ${RTL_DIR}"; exit 4; }
    case ${s} in
        *.f) mapfile -t -O "${#SOURCES[@]}" SOURCES < <(vv_sources_from_f "${RTL_DIR}/${s}") ;;
        *)   SOURCES+=("${RTL_DIR}/${s}") ;;
    esac
done
vv_stage "${JOB}" "${SOURCES[@]}"

vv_launch "${JOB}" "${PROBE}" "${TOP}" "${TIMEOUT}"
