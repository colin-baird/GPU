#!/usr/bin/env bash
#
# hbm_f2 DRAM-engine thread-count identity check.
#
# The engine's thread count (--hbm-dram-threads) is a wall-time knob: every
# simulated quantity of an hbm_f2 run must be independent of it. Each
# workload below runs at one thread and again at several, and the full
# runner output must be byte-identical apart from the `Wall time:` line.
# The thread count is passed on the command line on every run, so the
# GPU_SIM_HBM_DRAM_THREADS=1 that `check` exports seeds nothing here.
#
# The workloads are the six-SM partition kernel under two address maps:
#   * passthrough, striped at bit 12 — every access is on pseudo-channel 0,
#     whose queues saturate (the IP refuses commands);
#   * identity, striped at bit 12 over eight channels per SM — reads and
#     writes land on seven pseudo-channels at once, so completions of
#     several channels share DRAM ticks and batches.
#
# Usage:
#   run_hbm_threads_identity.sh --sim <gpu_sim> --elf <multi_sm_partition_kernel.elf>
#
# Output: one RESULT line per (workload, thread count), then SUMMARY; the exit
# status is nonzero on any difference.

set -euo pipefail

SIM=""
ELF=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --sim) SIM="$2"; shift 2 ;;
        --elf) ELF="$2"; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
[[ -x "$SIM" ]] || { echo "gpu_sim not found: $SIM" >&2; exit 2; }
[[ -f "$ELF" ]] || { echo "kernel ELF not found: $ELF" >&2; exit 2; }

TMP="$(mktemp -d "${TMPDIR:-/tmp}/hbm_threads_identity.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

# multi_sm6.manifest's multi_sm6_partition entry: its shape, arguments and
# input images.
DATA="$(cd "$(dirname "$0")" && pwd)/data"
COMMON=(--memory-backend=hbm_f2 --num-sms=6 --num-warps=8
        --arg0=0x100000 --arg1=0x102000 --arg2=0x104000 --arg3=48
        "--data=$DATA/multi_sm_a.bin@0x100000" "--data=$DATA/multi_sm_a.bin@0x101000"
        "--data=$DATA/multi_sm_b.bin@0x102000" "--data=$DATA/multi_sm_b.bin@0x103000")
declare -A MAPS=(
    [pc0_saturated]="--hbm-slice-map=passthrough --hbm-ch-sel-lsb=12"
    [seven_pcs]="--hbm-slice-map=identity --hbm-ch-sel-lsb=12 --hbm-channels-per-sm=8"
)
# The minimum number of pseudo-channels each workload must touch: a map that
# silently collapsed onto one channel would leave the multi-channel ordering
# untested.
declare -A MIN_PCS=([pc0_saturated]=1 [seven_pcs]=7)

total=0
failed=0
for name in pc0_saturated seven_pcs; do
    # shellcheck disable=SC2206
    map=(${MAPS[$name]})
    for threads in 1 4 32; do
        out="$TMP/$name.t$threads.txt"
        rc=0
        "$SIM" "${COMMON[@]}" "${map[@]}" --hbm-dram-threads="$threads" \
            --dramsim3-output-dir="$TMP/dram_$name.t$threads" "$ELF" >"$out" 2>&1 || rc=$?
        grep -v '^Wall time:' "$out" >"$out.cmp" || true
        total=$((total + 1))
        status=pass
        why=""
        if [[ $rc -ne 0 ]]; then
            status=fail; why="exit=$rc"
        elif ! grep -q '^HBM fabric (dramsim3):' "$out"; then
            status=fail; why="no-dramsim3-fabric-line"
        elif [[ $(grep -c '^  PC [0-9]*: reads=' "$out") -lt ${MIN_PCS[$name]} ]]; then
            status=fail; why="too-few-pseudo-channels"
        elif [[ $threads -ne 1 ]] && ! cmp -s "$TMP/$name.t1.txt.cmp" "$out.cmp"; then
            status=fail; why="output-differs-from-1-thread"
        fi
        echo "RESULT name=$name threads=$threads status=$status${why:+ reason=$why}"
        if [[ $status != pass ]]; then
            failed=$((failed + 1))
            if [[ $why == output-differs-from-1-thread ]]; then
                diff "$TMP/$name.t1.txt.cmp" "$out.cmp" | head -40 || true
            else
                head -40 "$out"
            fi
        fi
    done
done
echo "SUMMARY total=$total passed=$((total - failed)) failed=$failed"
[[ $failed -eq 0 ]]
