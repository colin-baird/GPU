#!/usr/bin/env bash
#
# Simulation thread-count identity for one --json bench invocation.
#
# Runs `<bench> <args...>` once with --sim-threads=1 and once with each other
# count given, and requires the --json output byte-identical to the one-thread
# run and its "status" to be "pass". The thread count is a wall-time knob
# only (SimConfig::sim_threads): the multi-SM machine's SM ticks and the
# hbm_f2 DRAM engine's channel ticks run on the simulation thread pool, and
# no simulated number may depend on how many threads ran them. The count is
# passed on the command line, so the GPU_SIM_THREADS=1 that `check` exports
# seeds nothing here.
#
# Usage:
#   sim_threads_json_identity.sh --threads "4 [8 ...]" -- <bench> <args...>
#
# Output: one RESULT line per thread count, then SUMMARY; nonzero exit on any
# difference or failing run.

set -euo pipefail

THREADS=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --threads) THREADS="$2"; shift 2 ;;
        --) shift; break ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
[[ $# -ge 1 ]] || { echo "no bench command given" >&2; exit 2; }
[[ -n "$THREADS" ]] || { echo "--threads is required" >&2; exit 2; }
[[ -x "$1" ]] || { echo "bench not found: $1" >&2; exit 2; }

TMP="$(mktemp -d "${TMPDIR:-/tmp}/sim_threads_json.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

total=0
failed=0
for threads in 1 $THREADS; do
    out="$TMP/t$threads.json"
    rc=0
    "$@" --json --sim-threads="$threads" >"$out" 2>"$TMP/t$threads.err" || rc=$?
    total=$((total + 1))
    why=""
    if [[ $rc -ne 0 ]]; then
        why="exit=$rc"
    elif ! grep -q '"status": "pass"' "$out"; then
        why="status-not-pass"
    elif ! grep -q '"total_cycles": [1-9]' "$out"; then
        why="no-total-cycles"
    elif [[ $threads -ne 1 ]] && ! cmp -s "$TMP/t1.json" "$out"; then
        why="json-differs-from-1-thread"
    fi
    if [[ -z "$why" ]]; then
        echo "RESULT threads=$threads status=pass"
    else
        echo "RESULT threads=$threads status=fail reason=$why"
        failed=$((failed + 1))
        if [[ $why == json-differs-from-1-thread ]]; then
            diff "$TMP/t1.json" "$out" | head -40 || true
        else
            head -40 "$out"
            tail -20 "$TMP/t$threads.err"
        fi
    fi
done
echo "SUMMARY total=$total passed=$((total - failed)) failed=$failed"
[[ $failed -eq 0 ]]
