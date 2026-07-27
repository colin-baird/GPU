#!/usr/bin/env bash

set -euo pipefail

build_dir="build"
fixed_memory=0
declare -a selected_benchmarks=()
declare -a benchmark_args=()

# Resolve repo root from this script's location so the default DRAMSim3 .ini
# path works regardless of caller's cwd.
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/.." && pwd)"
default_dramsim3_ini="$repo_root/sim/configs/dram/DDR3_4Gb_x16_800.ini"

usage() {
    cat <<'EOF'
Usage: ./tests/run_workload_benchmarks.sh [--build-dir <dir>] [--bench <name>]... [--fixed-memory] [-- <benchmark args>...]

Runs the canonical workload benchmark suite and emits structured RESULT lines
for the validation agent to summarize.

By default the suite runs against the DRAMSim3 backend with the DE-10 Nano
DDR3-800 config (sim/configs/dram/DDR3_4Gb_x16_800.ini). Pass --fixed-memory
to fall back to the FixedLatencyMemory backend for ad-hoc runs.

Options:
  --build-dir <dir>   Build directory containing benchmark executables. Default: build
  --bench <name>      Run only the named benchmark. May be repeated.
  --fixed-memory      Run benchmarks against the fixed-latency backend instead of DRAMSim3.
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
    "requant_epilog_cc:tests/requant_epilog_cc/requant_epilog_cc_bench"
    "resid_add16_cc:tests/resid_add16_cc/resid_add16_cc_bench"
    "gpt2_prefill_cc:tests/gpt2_prefill_cc/gpt2_prefill_cc_bench"
    "gpt2_decode_gen_cc:tests/gpt2_decode_cc/gpt2_decode_gen_cc_bench"
    "gpt2_decode_batch_cc:tests/gpt2_decode_cc/gpt2_decode_batch_cc_bench"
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

total=0
passed=0
failed=0

for spec in "${benchmark_specs[@]}"; do
    name="${spec%%:*}"
    rel_path="${spec#*:}"

    if ! is_selected "$name"; then
        continue
    fi

    total=$((total + 1))
    exe_path="${build_dir%/}/${rel_path}"

    if [[ ! -x "$exe_path" ]]; then
        print_result "$name" "missing" "na" "na" "na"
        echo "BEGIN_RAW name=${name}"
        echo "missing benchmark executable: ${exe_path}"
        echo "END_RAW name=${name}"
        failed=$((failed + 1))
        continue
    fi

    if output="$("$exe_path" "${benchmark_args[@]}" 2>&1)"; then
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
        continue
    fi

    print_result "$name" "fail" "na" "na" "na"
    echo "BEGIN_RAW name=${name}"
    printf '%s\n' "$output"
    echo "END_RAW name=${name}"
    failed=$((failed + 1))
done

echo "SUMMARY total=${total} passed=${passed} failed=${failed}"

if [[ $failed -ne 0 ]]; then
    exit 1
fi
