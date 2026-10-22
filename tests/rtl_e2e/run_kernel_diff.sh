#!/usr/bin/env bash
#
# RTL end-to-end differential driver.
#
# Runs every manifest entry once per backend with byte-identical command lines
# -- apart from --backend, the dump destinations and any per-side --extra-a /
# --extra-b arguments -- and compares the named external-memory regions byte
# for byte. The regions, not the cycle counts, are the verdict: cycles are
# reported as context only.
#
# Usage:
#   run_kernel_diff.sh --build-dir <dir> [--manifest <file>]
#                      [--backend-a <name>] [--backend-b <name>]
#                      [--extra-a <arg>]... [--extra-b <arg>]...
#                      [--test <name>]... [--compare-output] [--keep-temp]
#
# Defaults: --backend-a perf_sim, --backend-b rtl, the manifest beside this
# script. Passing --backend-b perf_sim is SELF-CHECK mode: the same backend on
# both sides, which validates the harness (and the programs) with no RTL
# backend present. --extra-a / --extra-b append one runner argument to that
# side's command line only (repeatable), which is how one backend is diffed
# against itself under different flags -- e.g. perf_sim --functional-only, the
# multi-SM epoch-rotation golden, against perf_sim's lockstep timing machine.
#
# --compare-output additionally requires each entry's whole runner output to
# be byte-identical between the two sides: stdout apart from its `Wall time:`
# line, and stderr. Meaningful only where both sides should print the same
# thing -- one backend diffed against itself under a flag that must not
# change any simulated quantity (e.g. --sim-threads=1 against
# --sim-threads=4, where the cycle counts and every Stats line must agree
# too, and under --trace every per-cycle trace line on stderr). With it, each
# side's stdout and stderr are captured apart and the RESULT line carries
# `output=<match|mismatch>`; a mismatch fails the entry.
#
# Output is machine-readable:
#   RESULT name=<n> status=<pass|fail|missing> backend_a=<a> backend_b=<b> \
#          regions=<N> mismatched=<N> cycles_a=<N|na> cycles_b=<N|na> \
#          cycles_a_adj=<N|na> cycles_b_adj=<N|na> [output=<match|mismatch>]
#   SUMMARY total=<N> passed=<N> failed=<N>
# `cycles_*` is each backend's `Total cycles:`; `cycles_*_adj` is its
# `Kernel cycles (launch to quiet):` line where the backend prints one (the
# RTL backends: the count from the launch pulse with the harness's settle
# window taken off) and otherwise its `Total cycles:` again (perf_sim, whose
# count has no window). The `_adj` pair is the one to compare across
# machines.
# Failing entries additionally emit both backends' raw output between
# BEGIN_RAW/END_RAW markers. Exit status is nonzero if any entry failed.

set -euo pipefail

build_dir=""
manifest=""
backend_a="perf_sim"
backend_b="rtl"
keep_temp=0
compare_output=0
declare -a filters=()
declare -a extra_a=() extra_b=()

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
    sed -n '3,47p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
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
        --extra-a)    extra_a+=("$2"); shift 2 ;;
        --extra-a=*)  extra_a+=("${1#*=}"); shift ;;
        --extra-b)    extra_b+=("$2"); shift 2 ;;
        --extra-b=*)  extra_b+=("${1#*=}"); shift ;;
        --test)       filters+=("$2"); shift 2 ;;
        --test=*)     filters+=("${1#*=}"); shift ;;
        --compare-output) compare_output=1; shift ;;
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

runner="${build_dir}/runner/gpu_sim"
if [[ ! -x "$runner" ]]; then
    echo "Error: runner binary not found: $runner" >&2
    exit 2
fi

tmp_dir="$(mktemp -d "${TMPDIR:-/tmp}/rtl_e2e.XXXXXX")"
cleanup() {
    if [[ "$keep_temp" -eq 0 ]]; then
        rm -rf "$tmp_dir"
    else
        echo "Kept temporary directory: $tmp_dir"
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

# Normalize a numeric manifest field to base ten. The runner's --num-warps,
# --max-cycles and --argN parse base TEN only, so a `0x`-prefixed manifest
# value passed through verbatim would silently become 0.
to_decimal() {
    printf '%d' "$(( $1 ))"
}

# True when the file holds only NUL bytes.
region_is_all_zero() {
    local file="$1"
    local nonzero
    nonzero="$(tr -d '\0' < "$file" | wc -c)"
    [[ "$nonzero" -eq 0 ]]
}

total=0
passed=0
failed=0

run_entry() {
    local name="$1" elf="$2" warps="$3" max_cycles="$4" allow_zero="$5"
    local -n _args="$6"
    local -n _datas="$7"
    local lookup="$8"
    local -n _dumps="$9"
    local sms="${10}"

    total=$((total + 1))

    # A missing program image or input file is a SKIP, not a failure: the ELFs
    # exist only when a RISC-V cross-compiler was available at configure time.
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
        echo "RESULT name=${name} status=missing backend_a=${backend_a} backend_b=${backend_b} regions=${#_dumps[@]} mismatched=0 cycles_a=na cycles_b=na cycles_a_adj=na cycles_b_adj=na"
        echo "  missing input: ${missing}"
        return 0
    fi

    # The command line both backends share, built once so the only difference
    # between the two invocations is --backend, the dump destinations and any
    # --extra-a / --extra-b arguments.
    local -a common=("$elf" "--num-warps=$(to_decimal "$warps")"
                     "--max-cycles=$(to_decimal "$max_cycles")")
    # Multi-SM entries only: both backends take the same --num-sms. The cycle
    # fields are context, not compared: each side's first "Total cycles:"
    # line, or na on a --functional-only side, which prints none.
    [[ -z "$sms" ]] || common+=("--num-sms=$(to_decimal "$sms")")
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

    local -a codes=() outs=() cycles=() cycles_adj=()
    local side backend
    for side in a b; do
        local -a cmd=("$runner" "${common[@]}")
        if [[ "$side" == "a" ]]; then
            backend="$backend_a"
            cmd+=(${extra_a[@]+"${extra_a[@]}"})
        else
            backend="$backend_b"
            cmd+=(${extra_b[@]+"${extra_b[@]}"})
        fi
        cmd+=("--backend=${backend}")
        local k=0
        local region
        for region in "${_dumps[@]}"; do
            cmd+=("--dump-mem=${tmp_dir}/${name}.${side}.${k}.bin@${region}")
            k=$((k + 1))
        done
        local out_file="${tmp_dir}/${name}.${side}.out"
        local err_file="${tmp_dir}/${name}.${side}.err"
        local code=0
        if [[ "$compare_output" -eq 1 ]]; then
            "${cmd[@]}" >"$out_file" 2>"$err_file" || code=$?
        else
            "${cmd[@]}" >"$out_file" 2>&1 || code=$?
        fi
        codes+=("$code")
        outs+=("$out_file")
        local cyc adj
        cyc="$(awk '/^Total cycles:/ { print $3; exit }' "$out_file")"
        cycles+=("${cyc:-na}")
        adj="$(awk '/^Kernel cycles \(launch to quiet\):/ { print $6; exit }' "$out_file")"
        cycles_adj+=("${adj:-${cyc:-na}}")
    done

    local regions="${#_dumps[@]}"
    local mismatched=0
    local -a notes=()

    if [[ "${codes[0]}" -ne 0 || "${codes[1]}" -ne 0 ]]; then
        notes+=("non-clean run: ${backend_a} exit=${codes[0]}, ${backend_b} exit=${codes[1]}")
        mismatched="$regions"
    else
        local k
        for ((k = 0; k < regions; ++k)); do
            local fa="${tmp_dir}/${name}.a.${k}.bin"
            local fb="${tmp_dir}/${name}.b.${k}.bin"
            if [[ ! -f "$fa" || ! -f "$fb" ]]; then
                notes+=("region ${k} (${_dumps[$k]}): dump file not produced")
                mismatched=$((mismatched + 1))
            elif ! cmp -s "$fa" "$fb"; then
                # cmp's nonzero exit must not kill the driver under `set -e` on
                # the very mismatch it exists to report, so the diagnostic run
                # is wrapped and forced to succeed.
                local first_difference
                first_difference="$( { cmp "$fa" "$fb" 2>&1 || true; } | head -1)"
                notes+=("region ${k} (${_dumps[$k]}) MISMATCH: ${first_difference}")
                mismatched=$((mismatched + 1))
            elif [[ "$allow_zero" != "1" ]] && region_is_all_zero "$fa"; then
                # Two backends agreeing on a region neither wrote proves
                # nothing; that is a failure of the entry, not a pass.
                notes+=("region ${k} (${_dumps[$k]}) is entirely zero: the program wrote nothing there")
                mismatched=$((mismatched + 1))
            fi
        done
    fi

    # The whole-output identity: stdout less its wall-clock line, then
    # stderr, each the first differing line reported.
    local output_field=""
    if [[ "$compare_output" -eq 1 ]]; then
        local output="match"
        local pa="${tmp_dir}/${name}.a.cmp" pb="${tmp_dir}/${name}.b.cmp"
        grep -v '^Wall time:' "${outs[0]}" >"$pa" || true
        grep -v '^Wall time:' "${outs[1]}" >"$pb" || true
        local stream fa fb
        for stream in stdout stderr; do
            if [[ "$stream" == "stdout" ]]; then
                fa="$pa"; fb="$pb"
            else
                fa="${tmp_dir}/${name}.a.err"; fb="${tmp_dir}/${name}.b.err"
            fi
            if ! cmp -s "$fa" "$fb"; then
                output="mismatch"
                local first_line
                first_line="$( { diff "$fa" "$fb" 2>&1 || true; } | sed -n '1,3p' | tr '\n' ' ')"
                notes+=("${stream} differs: ${first_line}")
            fi
        done
        output_field=" output=${output}"
    fi

    local status="pass"
    if [[ "$mismatched" -ne 0 || "$output_field" == " output=mismatch" ]]; then status="fail"; fi

    echo "RESULT name=${name} status=${status} backend_a=${backend_a} backend_b=${backend_b} regions=${regions} mismatched=${mismatched} cycles_a=${cycles[0]} cycles_b=${cycles[1]} cycles_a_adj=${cycles_adj[0]} cycles_b_adj=${cycles_adj[1]}${output_field}"

    if [[ "$status" == "fail" ]]; then
        failed=$((failed + 1))
        local n
        for n in "${notes[@]}"; do echo "  ${n}"; done
        echo "BEGIN_RAW name=${name} backend=${backend_a}"
        cat "${outs[0]}"
        if [[ "$compare_output" -eq 1 ]]; then tail -n 40 "${tmp_dir}/${name}.a.err"; fi
        echo "END_RAW name=${name} backend=${backend_a}"
        echo "BEGIN_RAW name=${name} backend=${backend_b}"
        cat "${outs[1]}"
        if [[ "$compare_output" -eq 1 ]]; then tail -n 40 "${tmp_dir}/${name}.b.err"; fi
        echo "END_RAW name=${name} backend=${backend_b}"
    else
        passed=$((passed + 1))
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

    name=""; elf=""; warps=""; lookup=""; max_cycles="200000"; allow_zero="0"; sms=""
    declare -a args=() datas=() dumps=()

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
            dump)       dumps+=("$value") ;;
            allow_zero) allow_zero="$value" ;;
            sms)        sms="$value" ;;
            *) echo "Error: unknown manifest key '${key}' in: ${raw_line}" >&2; exit 2 ;;
        esac
    done

    if [[ -z "$name" || -z "$elf" || -z "$warps" || "${#dumps[@]}" -eq 0 ]]; then
        echo "Error: manifest entry needs name, elf, warps and at least one dump: ${raw_line}" >&2
        exit 2
    fi
    if [[ -n "${seen_names[$name]:-}" ]]; then
        echo "Error: duplicate manifest entry name: ${name}" >&2
        exit 2
    fi
    seen_names["$name"]=1
    if [[ "${#args[@]}" -gt 6 ]]; then
        echo "Error: entry ${name} passes ${#args[@]} args; the ABI has 6 (--arg0..--arg5)" >&2
        exit 2
    fi

    selected "$name" || continue
    run_entry "$name" "$elf" "$warps" "$max_cycles" "$allow_zero" args datas "$lookup" dumps "$sms"
done < "$manifest"

echo "SUMMARY total=${total} passed=${passed} failed=${failed}"
[[ "$failed" -eq 0 ]]
