#!/usr/bin/env bash
#
# RTL issue-stream differential driver.
#
# Runs manifest entries on two backends with byte-identical command lines --
# apart from --backend and the trace destination -- each writing its
# ISSUE/WRITEBACK boundary-capture stream (--issue-boundary-trace), then hands
# the two files to tools/issue_stream_diff.py, which aligns their cycle
# origins and reports the first record-level divergence and the per-warp,
# per-unit cycle drift. This is the localizing companion of run_kernel_diff.sh:
# that script says whether the two machines computed the same bytes, this one
# says where their schedules first part.
#
# Usage:
#   run_issue_diff.sh --build-dir <dir> [--manifest <file>]
#                     [--backend-a <name>] [--backend-b <name>]
#                     [--test <name>]... [--out-dir <dir>] [--context <n>]
#                     [--ignore-field <f>]... [--quiet] [--keep-temp]
#
# Defaults: --backend-a perf_sim, --backend-b rtl, the manifest beside this
# script, every entry. --backend-b perf_sim is SELF-CHECK mode: the same
# backend on both sides must report zero divergence, which validates the
# driver and the comparator with no RTL present. --out-dir keeps every trace
# and the comparator's report (<name>.{a,b}.trace, <name>.diff.txt,
# <name>.diff.json) for a realignment pass to read; without it the files live
# in a temporary directory removed on exit. --quiet prints only the RESULT
# lines and the first-divergence block, not the full comparator report.
#
# Output is machine-readable:
#   RESULT name=<n> status=<match|diverged|missing|error> backend_a=<a> \
#          backend_b=<b> offset=<k|na> first=<category/stream@sim_cycle|none> \
#          cycles_a=<N|na> cycles_b=<N|na>
#   SUMMARY total=<N> matched=<N> diverged=<N> errors=<N>
# Exit status is nonzero if any entry diverged or failed to run.

set -euo pipefail

build_dir=""
manifest=""
backend_a="perf_sim"
backend_b="rtl"
out_dir=""
context=6
quiet=0
keep_temp=0
declare -a filters=()
declare -a ignore_fields=()

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
comparator="${script_dir}/../../tools/issue_stream_diff.py"

usage() {
    sed -n '3,33p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --build-dir)  build_dir="$2"; shift 2 ;;
        --build-dir=*) build_dir="${1#*=}"; shift ;;
        --manifest)   manifest="$2"; shift 2 ;;
        --manifest=*) manifest="${1#*=}"; shift ;;
        --backend-a)  backend_a="$2"; shift 2 ;;
        --backend-a=*) backend_a="${1#*=}"; shift ;;
        --backend-b)  backend_b="$2"; shift 2 ;;
        --backend-b=*) backend_b="${1#*=}"; shift ;;
        --test)       filters+=("$2"); shift 2 ;;
        --test=*)     filters+=("${1#*=}"); shift ;;
        --out-dir)    out_dir="$2"; shift 2 ;;
        --out-dir=*)  out_dir="${1#*=}"; shift ;;
        --context)    context="$2"; shift 2 ;;
        --context=*)  context="${1#*=}"; shift ;;
        --ignore-field)   ignore_fields+=("$2"); shift 2 ;;
        --ignore-field=*) ignore_fields+=("${1#*=}"); shift ;;
        --quiet)      quiet=1; shift ;;
        --keep-temp)  keep_temp=1; shift ;;
        -h|--help)    usage; exit 0 ;;
        *) echo "Error: unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ -z "$build_dir" ]]; then
    echo "Error: --build-dir is required" >&2
    exit 2
fi
build_dir="$(cd "$build_dir" && pwd)"
[[ -n "$manifest" ]] || manifest="${script_dir}/kernels.manifest"
if [[ ! -f "$manifest" ]]; then
    echo "Error: manifest not found: $manifest" >&2
    exit 2
fi
manifest_dir="$(cd "$(dirname "$manifest")" && pwd)"
if [[ ! -f "$comparator" ]]; then
    echo "Error: comparator not found: $comparator" >&2
    exit 2
fi

runner="${build_dir}/runner/gpu_sim"
if [[ ! -x "$runner" ]]; then
    echo "Error: runner binary not found: $runner" >&2
    exit 2
fi

if [[ -n "$out_dir" ]]; then
    mkdir -p "$out_dir"
    work_dir="$(cd "$out_dir" && pwd)"
    tmp_dir=""
else
    tmp_dir="$(mktemp -d "${TMPDIR:-/tmp}/rtl_issue_diff.XXXXXX")"
    work_dir="$tmp_dir"
fi
cleanup() {
    if [[ -n "$tmp_dir" ]]; then
        if [[ "$keep_temp" -eq 0 ]]; then
            rm -rf "$tmp_dir"
        else
            echo "Kept temporary directory: $tmp_dir"
        fi
    fi
}
trap cleanup EXIT

# Expand the two manifest placeholders. Plain parameter substitution rather
# than eval, so a manifest can never inject shell.
expand() {
    local text="$1"
    text="${text//\$\{BUILD_DIR\}/$build_dir}"
    text="${text//\$\{MANIFEST_DIR\}/$manifest_dir}"
    printf '%s' "$text"
}

# The runner's --num-warps, --max-cycles and --argN parse base TEN only.
to_decimal() {
    printf '%d' "$(( $1 ))"
}

total=0
matched=0
diverged=0
errors=0

run_entry() {
    local name="$1" elf="$2" warps="$3" max_cycles="$4"
    local -n _args="$5"
    local -n _datas="$6"
    local lookup="$7"

    total=$((total + 1))

    local missing=""
    [[ -f "$elf" ]] || missing="$elf"
    if [[ -z "$missing" && -n "$lookup" && ! -f "$lookup" ]]; then missing="$lookup"; fi
    if [[ -z "$missing" ]]; then
        local d
        for d in ${_datas[@]+"${_datas[@]}"}; do
            local path="${d%@*}"
            if [[ ! -f "$path" ]]; then missing="$path"; break; fi
        done
    fi
    if [[ -n "$missing" ]]; then
        echo "RESULT name=${name} status=missing backend_a=${backend_a} backend_b=${backend_b} offset=na first=none cycles_a=na cycles_b=na"
        echo "  missing input: ${missing}"
        return 0
    fi

    local -a common=("$elf" "--num-warps=$(to_decimal "$warps")"
                     "--max-cycles=$(to_decimal "$max_cycles")")
    local i=0
    local a
    for a in ${_args[@]+"${_args[@]}"}; do
        common+=("--arg${i}=$(to_decimal "$a")")
        i=$((i + 1))
    done
    for a in ${_datas[@]+"${_datas[@]}"}; do
        common+=("--data=${a}")
    done
    [[ -z "$lookup" ]] || common+=("--lookup-table=${lookup}")

    local -a codes=() cycles=() traces=()
    local side backend
    for side in a b; do
        if [[ "$side" == "a" ]]; then backend="$backend_a"; else backend="$backend_b"; fi
        local trace="${work_dir}/${name}.${side}.trace"
        local -a cmd=("$runner" "${common[@]}" "--backend=${backend}"
                      "--issue-boundary-trace=${trace}")
        local out_file="${work_dir}/${name}.${side}.out"
        local code=0
        "${cmd[@]}" >"$out_file" 2>&1 || code=$?
        codes+=("$code")
        traces+=("$trace")
        local cyc
        cyc="$(awk '/^Total cycles:/ { print $3; exit }' "$out_file")"
        cycles+=("${cyc:-na}")
    done

    if [[ "${codes[0]}" -ne 0 || "${codes[1]}" -ne 0 || ! -s "${traces[0]}" || ! -s "${traces[1]}" ]]; then
        errors=$((errors + 1))
        echo "RESULT name=${name} status=error backend_a=${backend_a} backend_b=${backend_b} offset=na first=none cycles_a=${cycles[0]} cycles_b=${cycles[1]}"
        echo "  non-clean run or empty trace: ${backend_a} exit=${codes[0]}, ${backend_b} exit=${codes[1]}"
        local s
        for s in a b; do
            echo "BEGIN_RAW name=${name} side=${s}"
            cat "${work_dir}/${name}.${s}.out"
            echo "END_RAW name=${name} side=${s}"
        done
        return 0
    fi

    local -a cmp_args=("${traces[0]}" "${traces[1]}" "--context=${context}"
                       "--json=${work_dir}/${name}.diff.json")
    [[ "${cycles[0]}" == "na" ]] || cmp_args+=("--total-cycles-sim=${cycles[0]}")
    [[ "${cycles[1]}" == "na" ]] || cmp_args+=("--total-cycles-rtl=${cycles[1]}")
    local f
    for f in ${ignore_fields[@]+"${ignore_fields[@]}"}; do
        cmp_args+=("--ignore-field=${f}")
    done
    local report="${work_dir}/${name}.diff.txt"
    local cmp_code=0
    python3 "$comparator" "${cmp_args[@]}" >"$report" 2>&1 || cmp_code=$?

    local offset="na" first="none"
    if [[ -f "${work_dir}/${name}.diff.json" ]]; then
        offset="$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["offset"])' "${work_dir}/${name}.diff.json")"
        first="$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); f=d["first_divergence"]; print("none" if f is None else "%s/%s@%s" % (f["category"], f["stream"], f["sim_cycle"] if f["sim_cycle"] is not None else f["rtl_cycle"]))' "${work_dir}/${name}.diff.json")"
    fi

    local status
    case "$cmp_code" in
        0) status="match"; matched=$((matched + 1)) ;;
        1) status="diverged"; diverged=$((diverged + 1)) ;;
        *) status="error"; errors=$((errors + 1)) ;;
    esac
    echo "RESULT name=${name} status=${status} backend_a=${backend_a} backend_b=${backend_b} offset=${offset} first=${first} cycles_a=${cycles[0]} cycles_b=${cycles[1]}"
    if [[ "$quiet" -eq 1 && "$status" != "error" ]]; then
        # The first-divergence block only: from the FIRST DIVERGENCE line to
        # the blank line that ends it.
        awk '/^FIRST DIVERGENCE/ { p=1 } p && /^$/ { exit } p { print "  " $0 }' "$report"
    else
        sed 's/^/  /' "$report"
    fi
}

selected() {
    local name="$1"
    if [[ "${#filters[@]}" -eq 0 ]]; then
        return 0
    fi
    local f
    for f in "${filters[@]}"; do
        if [[ "$f" == "$name" ]]; then
            return 0
        fi
    done
    return 1
}

declare -A seen_names=()

while IFS= read -r raw_line || [[ -n "$raw_line" ]]; do
    line="${raw_line%%#*}"
    [[ -n "${line//[[:space:]]/}" ]] || continue

    name=""; elf=""; warps=""; lookup=""; max_cycles="200000"
    declare -a args=() datas=()

    for field in $line; do
        key="${field%%=*}"
        value="$(expand "${field#*=}")"
        case "$key" in
            name)       name="$value" ;;
            elf)        elf="$value" ;;
            warps)      warps="$value" ;;
            args)       IFS=',' read -r -a args <<< "$value" ;;
            data)       datas+=("$value") ;;
            lookup)     lookup="$value" ;;
            max_cycles) max_cycles="$value" ;;
            dump|allow_zero) ;;   # the byte-differential's keys; not used here
            *) echo "Error: unknown manifest key '${key}' in: ${raw_line}" >&2; exit 2 ;;
        esac
    done

    if [[ -z "$name" || -z "$elf" || -z "$warps" ]]; then
        echo "Error: manifest entry needs name, elf and warps: ${raw_line}" >&2
        exit 2
    fi
    if [[ -n "${seen_names[$name]:-}" ]]; then
        echo "Error: duplicate manifest entry name: ${name}" >&2
        exit 2
    fi
    seen_names["$name"]=1

    selected "$name" || continue
    run_entry "$name" "$elf" "$warps" "$max_cycles" args datas "$lookup"
done < "$manifest"

echo "SUMMARY total=${total} matched=${matched} diverged=${diverged} errors=${errors}"
[[ "$diverged" -eq 0 && "$errors" -eq 0 ]]
