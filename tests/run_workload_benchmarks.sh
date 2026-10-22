#!/usr/bin/env bash

set -euo pipefail

build_dir="build"
fixed_memory=0
jobs=""
declare -a selected_benchmarks=()
declare -a benchmark_args=()

# Resolve repo root from this script's location so the default DRAMSim3 .ini
# path works regardless of caller's cwd.
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/.." && pwd)"
default_dramsim3_ini="$repo_root/sim/configs/dram/DDR3_4Gb_x16_800.ini"

usage() {
    cat <<'EOF'
Usage: ./tests/run_workload_benchmarks.sh [--build-dir <dir>] [--bench <name>]... [--fixed-memory] [--jobs <N>] [-- <benchmark args>...]

Runs the canonical workload benchmark suite and emits structured RESULT lines
for automation and gate runs to summarize.

By default the suite runs against the DRAMSim3 backend with the DE-10 Nano
DDR3-800 config (sim/configs/dram/DDR3_4Gb_x16_800.ini). Pass --fixed-memory
to fall back to the FixedLatencyMemory backend for ad-hoc runs.

Benchmarks run CONCURRENTLY by default (see --jobs). Each one is a separate
single-threaded process and every number the suite reports is a simulated
quantity — cycles, issued instructions, IPC — so concurrency changes only how
long the sweep takes, never what it measures. Output stays in the canonical
benchmark order regardless of completion order.

Options:
  --build-dir <dir>   Build directory containing benchmark executables. Default: build
  --bench <name>      Run only the named benchmark. May be repeated.
  --fixed-memory      Run benchmarks against the fixed-latency backend instead of DRAMSim3.
  --jobs <N>          Benchmarks to run concurrently. Default: number of CPUs
                      (capped at 8). Use --jobs 1 for the serial sweep.
  --help              Show this help.

Any arguments after `--` are passed through to each benchmark executable.

Structured output:
  RESULT name=<bench> status=<pass|fail|missing> cycles=<N|na> issued_instructions=<N|na> ipc=<V|na>
  BEGIN_RAW name=<bench>
  ... raw benchmark stdout/stderr ...
  END_RAW name=<bench>
  SUMMARY total=<N> passed=<N> failed=<N>
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --build-dir)
            build_dir="$2"
            shift 2
            ;;
        --bench)
            selected_benchmarks+=("$2")
            shift 2
            ;;
        --fixed-memory)
            fixed_memory=1
            shift
            ;;
        --jobs)
            jobs="$2"
            shift 2
            ;;
        --help)
            usage
            exit 0
            ;;
        --)
            shift
            benchmark_args=("$@")
            break
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

# Backend selection: prepend backend flags to benchmark_args so any pass-through
# args supplied by the caller after `--` win on conflict (last `--memory-backend=`
# wins in the binaries' left-to-right CLI parser).
declare -a backend_args=()
if [[ $fixed_memory -eq 1 ]]; then
    backend_args+=("--memory-backend=fixed")
else
    backend_args+=("--memory-backend=dramsim3")
    backend_args+=("--dramsim3-config-path=${default_dramsim3_ini}")
fi
benchmark_args=("${backend_args[@]}" "${benchmark_args[@]}")

# C (kernel_cc) benchmarks are the PRIMARY set — the canonical numbers the
# project tunes and reports (see CLAUDE.md General Instructions: C is the
# target benchmark language). The hand-written .S benchmarks follow as
# REFERENCE entries, kept as performance baselines / A-B parity canaries;
# a widening C-vs-.S gap on a pair is a compilation-quality work item.
benchmark_specs=(
    # --- primary (kernel_cc / C) ---
    "matmul_shared_cc:tests/matmul_shared_cc/matmul_shared_cc_bench"
    "gemv_cc:tests/gemv_cc/gemv_cc_bench"
    "fused_linear_activation_cc:tests/fused_linear_activation_cc/fused_linear_activation_cc_bench"
    "softmax_row_cc:tests/softmax_row_cc/softmax_row_cc_bench"
    "embedding_gather_cc:tests/embedding_gather_cc/embedding_gather_cc_bench"
    "layernorm_lite_cc:tests/layernorm_lite_cc/layernorm_lite_cc_bench"
    "softmax_cc:tests/softmax_cc/softmax_cc_bench"
    "rmsnorm_cc:tests/rmsnorm_cc/rmsnorm_cc_bench"
    "mlp_forward_cc:tests/mlp_forward_cc/mlp_forward_cc_bench"
    "layernorm_full_cc:tests/layernorm_full_cc/layernorm_full_cc_bench"
    "softmax_causal_cc:tests/softmax_causal_cc/softmax_causal_cc_bench"
    "attention_head_cc:tests/attention_head_cc/attention_head_cc_bench"
    "attn_ctx_epilog_cc:tests/attn_ctx_epilog_cc/attn_ctx_epilog_cc_bench"
    "requant_epilog_cc:tests/requant_epilog_cc/requant_epilog_cc_bench"
    "resid_add16_cc:tests/resid_add16_cc/resid_add16_cc_bench"
    "gpt2_prefill_cc:tests/gpt2_prefill_cc/gpt2_prefill_cc_bench"
    "gpt2_decode_gen_cc:tests/gpt2_decode_cc/gpt2_decode_gen_cc_bench"
    "gpt2_decode_batch_cc:tests/gpt2_decode_cc/gpt2_decode_batch_cc_bench"
    "gpt2_prefill_cc_sms6:tests/gpt2_prefill_cc/gpt2_prefill_cc_bench:--num-sms=6 --memory-backend=hbm_f2"
    "gpt2_decode_gen_cc_sms6:tests/gpt2_decode_cc/gpt2_decode_gen_cc_bench:--num-sms=6 --memory-backend=hbm_f2"
    "gpt2_decode_batch_cc_sms6:tests/gpt2_decode_cc/gpt2_decode_batch_cc_bench:--num-sms=6 --memory-backend=hbm_f2"
    # --- reference (hand-written .S baselines) ---
    "matmul:tests/matmul/matmul_bench"
    "matmul_shared:tests/matmul_shared/matmul_shared_bench"
    "gemv:tests/gemv/gemv_bench"
    "fused_linear_activation:tests/fused_linear_activation/fused_linear_activation_bench"
    "softmax_row:tests/softmax_row/softmax_row_bench"
    "embedding_gather:tests/embedding_gather/embedding_gather_bench"
    "layernorm_lite:tests/layernorm_lite/layernorm_lite_bench"
)

is_selected() {
    local name="$1"
    if [[ ${#selected_benchmarks[@]} -eq 0 ]]; then
        return 0
    fi

    local selected
    for selected in "${selected_benchmarks[@]}"; do
        if [[ "$selected" == "$name" ]]; then
            return 0
        fi
    done
    return 1
}

parse_metric() {
    local output="$1"
    local label="$2"
    printf '%s\n' "$output" | awk -F': ' -v key="$label" '$1 == "  " key { print $2; exit }'
}

print_result() {
    local name="$1"
    local status="$2"
    local cycles="$3"
    local issued="$4"
    local ipc="$5"
    echo "RESULT name=${name} status=${status} cycles=${cycles} issued_instructions=${issued} ipc=${ipc}"
}

# Concurrency. Each benchmark is one process, single-threaded unless it runs
# the hbm_f2 fabric, so the sweep is embarrassingly parallel; the cap keeps a
# full-suite run from swamping a developer machine (the GPT-2 entries are the
# memory-hungry ones).
if [[ -z "$jobs" ]]; then
    host_cpus="$( (command -v nproc >/dev/null && nproc) || echo 1)"
    jobs=$(( host_cpus < 8 ? host_cpus : 8 ))
    (( jobs < 1 )) && jobs=1
fi
if ! [[ "$jobs" =~ ^[0-9]+$ ]] || [[ "$jobs" -lt 1 ]]; then
    echo "--jobs must be a positive integer, got: ${jobs}" >&2
    exit 2
fi
# A concurrent sweep runs the hbm_f2 DRAM engine on one thread unless the
# caller chose a count (SimConfig::hbm_dram_threads).
if [[ "$jobs" -gt 1 && -z "${GPU_SIM_HBM_DRAM_THREADS:-}" ]]; then
    export GPU_SIM_HBM_DRAM_THREADS=1
fi

# Per-benchmark stdout+stderr and exit status land in this scratch dir; the
# report is assembled from it afterwards in benchmark_specs order, so the
# RESULT / BEGIN_RAW / SUMMARY stream is byte-identical to the serial sweep's
# regardless of who finishes first. Consumers (tools/bench_compare.py, the
# gate-running automation) parse that order.
work_dir="$(mktemp -d "${TMPDIR:-/tmp}/workload_bench.XXXXXX")"
cleanup() { rm -rf "$work_dir"; }
trap cleanup EXIT

declare -a run_names=()

# Run one benchmark to completion, capturing output and exit status. Runs in a
# background subshell; writes only to files keyed by its own index.
run_benchmark() {
    local idx="$1"
    local exe_path="$2"
    local -a entry_args=()
    # The entry's own arguments (the spec's optional third field) come after
    # the sweep's, so an entry that pins its memory backend wins.
    if [[ -n "${3:-}" ]]; then read -r -a entry_args <<< "$3"; fi
    local rc=0
    "$exe_path" "${benchmark_args[@]}" "${entry_args[@]}" > "${work_dir}/${idx}.out" 2>&1 || rc=$?
    echo "$rc" > "${work_dir}/${idx}.rc"
}

idx=0
for spec in "${benchmark_specs[@]}"; do
    # name:path[:args] -- the optional third field is the entry's own
    # arguments (the multi-SM entries pin --num-sms and the hbm_f2 backend:
    # the DDR3 model ticks one DRAMSim3 engine per SM channel, which no
    # sweep can afford at six SMs).
    name="${spec%%:*}"
    rest="${spec#*:}"
    rel_path="${rest%%:*}"
    entry_args=""
    if [[ "$rest" == *:* ]]; then entry_args="${rest#*:}"; fi

    if ! is_selected "$name"; then
        continue
    fi

    run_names+=("$name")
    exe_path="${build_dir%/}/${rel_path}"

    if [[ ! -x "$exe_path" ]]; then
        # Record the missing executable the same way a run would, so the
        # report loop below has no special case.
        echo "missing benchmark executable: ${exe_path}" > "${work_dir}/${idx}.out"
        echo "missing" > "${work_dir}/${idx}.rc"
        idx=$((idx + 1))
        continue
    fi

    # Throttle to `jobs` concurrent benchmarks. `wait -n` returns when any one
    # of them exits; the exit status is read from the .rc file, never from
    # wait, so `set -e` has nothing to trip over.
    while [[ "$(jobs -rp | wc -l)" -ge "$jobs" ]]; do
        wait -n || true
    done

    run_benchmark "$idx" "$exe_path" "$entry_args" &
    idx=$((idx + 1))
done

wait

total=0
passed=0
failed=0

for i in "${!run_names[@]}"; do
    name="${run_names[$i]}"
    output="$(cat "${work_dir}/${i}.out")"
    rc="$(cat "${work_dir}/${i}.rc")"
    total=$((total + 1))

    if [[ "$rc" == "missing" ]]; then
        print_result "$name" "missing" "na" "na" "na"
        echo "BEGIN_RAW name=${name}"
        printf '%s\n' "$output"
        echo "END_RAW name=${name}"
        failed=$((failed + 1))
        continue
    fi

    if [[ "$rc" -ne 0 ]]; then
        print_result "$name" "fail" "na" "na" "na"
        echo "BEGIN_RAW name=${name}"
        printf '%s\n' "$output"
        echo "END_RAW name=${name}"
        failed=$((failed + 1))
        continue
    fi

    cycles="$(parse_metric "$output" "cycles")"
    issued="$(parse_metric "$output" "issued instructions")"
    if [[ -n "$cycles" && -n "$issued" ]]; then
        ipc="$(awk -v issued="$issued" -v cycles="$cycles" 'BEGIN { if (cycles > 0) printf "%.6f", issued / cycles; else print "na" }')"
        print_result "$name" "pass" "$cycles" "$issued" "$ipc"
        echo "BEGIN_RAW name=${name}"
        printf '%s\n' "$output"
        echo "END_RAW name=${name}"
        passed=$((passed + 1))
    else
        # Exit code 0 but no performance metrics — treat as failure
        print_result "$name" "fail" "na" "na" "na"
        echo "BEGIN_RAW name=${name}"
        printf '%s\n' "$output"
        echo "  (benchmark exited 0 but produced no performance metrics)"
        echo "END_RAW name=${name}"
        failed=$((failed + 1))
    fi
done

echo "SUMMARY total=${total} passed=${passed} failed=${failed}"

if [[ $failed -ne 0 ]]; then
    exit 1
fi
