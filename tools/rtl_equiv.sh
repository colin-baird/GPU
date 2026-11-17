#!/usr/bin/env bash
# rtl_equiv.sh: prove one RTL unit logically equivalent to the same unit at a
# git ref (or in another directory), with Yosys's equiv_* flow.
#
# USAGE
#   tools/rtl_equiv.sh [options] <filelist> <top> <git-ref>
#   tools/rtl_equiv.sh [options] --self-check <filelist> <top>
#   tools/rtl_equiv.sh [options] --gold-dir <dir> <filelist> <top>
#
#   <filelist>  a canonical unit list: rtl/<name>.f, <name>.f or <name>. Each
#               side reads its own copy of the list, so a list that gained or
#               lost a file is compared as written on each side.
#   <top>       the module to compare (usually the list's name).
#   <git-ref>   the "gold" side: the listed files at this ref, extracted with
#               `git show` into the work directory. The working tree is never
#               touched and no git state changes. The "gate" side is the
#               working tree's rtl/.
#
# OPTIONS
#   -seq <n>        time steps for equiv_simple and equiv_induct (default 4).
#                   See EQUIVALENCE for what a step buys.
#   -D <name[=v]>   a preprocessor define for both sides (repeatable). With no
#                   -D the files are read as the tier-1 yosys smoke reads
#                   them: `read_verilog -sv`, no defines, no include paths.
#   -G <name=v>     a top-level parameter override for both sides (repeatable).
#   --gate-dir <d>  take the gate side from <d>, a directory laid out like rtl/
#                   (the .f lists beside core/, common/, prim/).
#   --gold-dir <d>  take the gold side from <d> (same layout) instead of a ref.
#   --self-check    gold and gate are both the gate directory: exercises the
#                   flow on a unit and measures its proof time.
#   --match <m>     which same-named signals become obligations:
#                   all   (default) every public wire: ports, registers and
#                         internal combinational wires (they cut SAT cones).
#                   state ports and register outputs only. Use it when a
#                         change gives an internal wire a name that another
#                         value had before.
#   --rename <old>=<new>
#                   rename a flattened gold-side wire before matching
#                   (repeatable): `--rename u_q.cnt_q=u_q.count_q`. Names are
#                   the flattened hierarchical ones the unproven list prints.
#   --mem <m>       inferred memories:
#                   map   (default) `memory` maps each memory to one register
#                         per word, matched as <mem>[<word>]. Exact; costs one
#                         flip-flop per memory bit on each side.
#                   bbox  every prim_ram_* instance is cut out (memories
#                         outside the wrappers are still mapped): its input
#                         pins become outputs, so they are obligations, and
#                         its output pins become inputs shared by the two
#                         sides. Equal RAM inputs at all times give equal read
#                         data, so the cut is sound for an unchanged wrapper;
#                         the instances must match by name, wrapper and
#                         parameters. The wrapper's own logic and power-up
#                         contents are not compared.
#   --struct <s>    equiv_struct strategy, see FLOW (default both).
#   --timeout <s>   give up any one yosys run after <s> seconds (exit 3).
#   --serial        elaborate the two sides one after the other instead of in
#                   parallel: half the peak memory, twice the elaboration time.
#   -keep           keep the work directory and print its path.
#   -q              print only the verdict line.
#   -h, --help      this text.
#
#   YOSYS overrides the yosys binary (default /opt/oss-cad-suite/bin/yosys,
#   then the one on PATH). TMPDIR sets where the work directory is made.
#
# EXIT STATUS
#   0  equivalent: every $equiv obligation proven.
#   1  not proven: the unproven obligations are listed by signal, or the
#      port lists differ.
#   2  usage, file, ref or elaboration error, or a yosys run killed before
#      any --timeout expired (out of memory).
#   3  --timeout expired; nothing is proven.
#
# FLOW
#   Each side (in parallel unless --serial): read_verilog -sv; hierarchy
#   -check -top <top>; [blackbox prim_ram_* (bbox)]; proc; flatten; memory;
#   opt_clean; opt -fast; opt_clean; [expose -evert on the RAM instances
#   (bbox)]; simplemap of every flip-flop to single bits. The two port lists
#   (name, direction, width) must be identical. Then: equiv_make gold gate
#   equiv; equiv_struct; equiv_simple -seq <n>; equiv_induct -seq <n>;
#   equiv_status -assert.
#
#   equiv_struct merges a gold and a gate cell of the same type so identical
#   logic (a multiplier above all) never reaches SAT. Each merge leaves the
#   obligations it relied on behind, so it can make a true equivalence
#   unprovable but never a false one provable. Strategies:
#     fwd   merge cells whose inputs are already the same signals;
#           combinational cells never merge backward, so an operand swap
#           (a && b to b && a) stays provable.
#     full  also merge backward: cells whose outputs are paired get their
#           inputs paired. This lines up a renamed register with its old name
#           through the logic it feeds, but turns an operand swap into an
#           unprovable a == b.
#     both  fwd, then full if fwd leaves obligations; the first strategy that
#           proves everything decides. The listing on failure is fwd's.
#     none  no merging; units with multipliers do not finish.
#
# EQUIVALENCE
#   equiv_make pairs each gold wire with the gate wire of the same flattened
#   name (u_fifo.rd_ptr_q, u_ram.mem_q[3]) and makes each pair an obligation;
#   inputs of the same name are shared. A register is matched through the wire
#   it drives. An unpaired register (renamed, added, retimed) is free state on
#   its side, constrained only by the merges above and by the steps below.
#
#   The result is Yosys's weak equivalence: from any state in which every
#   paired signal has agreed for <n> consecutive cycles, every input sequence
#   keeps them agreeing. Reset is an ordinary input, so a changed reset value
#   of a paired register fails. Not compared: power-up values (`initial`,
#   init attributes) and anything visible only before the first reset. X is
#   not modelled; an x constant is an arbitrary value on each side.
#
#   The state space is every state, not the reachable ones: a change that is
#   equal only under an invariant of the design (a == that becomes >= because
#   a counter never passes its bound) fails: it cannot be proved here as a
#   behaviour-preserving source change.
#
#   -seq <n>: k unpaired register stages between paired signals need n >= k
#   (a two-stage retimed pipeline needs 2). A hold register under an enable
#   needs 1 when its output is paired. Proof time grows with n only where SAT
#   runs, i.e. on what the merges leave.
#
# LIMITS
#   - A register that keeps its name but now holds a different value (a
#     retime across logic) fails: the name pairs two different values. Rename
#     the retimed register; then -seq covers the stage count.
#   - A renamed feedback register (counter, FSM state, pointer) passes only
#     through a full-strategy backward merge, which needs a paired cell of the
#     same type downstream. If it does not, pass --rename, or rename in a
#     commit of its own.
#   - An instance rename renames every signal under it. The merges recover
#     plain registers and FIFOs; a renamed memory instance under --mem map is
#     slow (one merge per word bit) and under --mem bbox is reported as a RAM
#     instance mismatch. Rename memory instances in a commit of their own.
#   - Moving logic across a module boundary is a rename of every wire and
#     register it touches, with the same remedies.
#   - --mem map costs one flip-flop per memory bit on each side. Use --mem
#     bbox for units that hold large memories (TMEM, the GPRF, the SMEM
#     banks, and every cluster above them up to sm_top). bbox trusts the RAM
#     wrappers and warns when a listed prim_ram_* file differs between the
#     sides; prove a changed wrapper on its own list with --mem map.
#   - The yosys SystemVerilog frontend applies: a construct it does not parse
#     (a `return` statement in a function, for one) is an elaboration error,
#     not a verdict.
#   - A run that times out or does not finish proves nothing.

set -euo pipefail

usage() { sed -n '2,/^set -euo/{/^set -euo/d;s/^# \{0,1\}//;p}' "$0"; }
die() { echo "rtl_equiv: $*" >&2; exit 2; }
short_usage() {
    sed -n '/^# USAGE/,/^#$/{/^# USAGE/d;/^#$/d;s/^#  //;p}' "$0" >&2
    echo "  (--help for the options)" >&2
    exit 2
}

seq_n=4
defines=()
params=()
renames=()
gate_dir=""
gold_dir=""
self_check=0
match=all
mem=map
struct=both
time_limit=""
keep=0
quiet=0
serial=0
pos=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        -seq) [[ $# -ge 2 ]] || die "-seq needs a value"; seq_n=$2; shift 2 ;;
        -D) [[ $# -ge 2 ]] || die "-D needs a value"; defines+=("$2"); shift 2 ;;
        -D*) defines+=("${1#-D}"); shift ;;
        -G) [[ $# -ge 2 ]] || die "-G needs a value"; params+=("$2"); shift 2 ;;
        -G*) params+=("${1#-G}"); shift ;;
        --gate-dir) [[ $# -ge 2 ]] || die "--gate-dir needs a value"; gate_dir=$2; shift 2 ;;
        --gold-dir) [[ $# -ge 2 ]] || die "--gold-dir needs a value"; gold_dir=$2; shift 2 ;;
        --self-check) self_check=1; shift ;;
        --match) [[ $# -ge 2 ]] || die "--match needs a value"; match=$2; shift 2 ;;
        --rename) [[ $# -ge 2 ]] || die "--rename needs a value"; renames+=("$2"); shift 2 ;;
        --mem) [[ $# -ge 2 ]] || die "--mem needs a value"; mem=$2; shift 2 ;;
        --struct) [[ $# -ge 2 ]] || die "--struct needs a value"; struct=$2; shift 2 ;;
        --timeout) [[ $# -ge 2 ]] || die "--timeout needs a value"; time_limit=$2; shift 2 ;;
        -keep|--keep) keep=1; shift ;;
        -q) quiet=1; shift ;;
        --serial) serial=1; shift ;;
        -h|--help) usage; exit 0 ;;
        --) shift; pos+=("$@"); break ;;
        -*) die "unknown option $1 (see --help)" ;;
        *) pos+=("$1"); shift ;;
    esac
done

[[ "$seq_n" =~ ^[1-9][0-9]*$ ]] || die "-seq must be a positive integer"
[[ "$match" == all || "$match" == state ]] || die "--match must be all or state"
[[ "$mem" == map || "$mem" == bbox ]] || die "--mem must be map or bbox"
[[ "$struct" =~ ^(both|fwd|full|none)$ ]] || die "--struct must be both, fwd, full or none"
[[ -z "$time_limit" || "$time_limit" =~ ^[1-9][0-9]*$ ]] || die "--timeout takes whole seconds"
for r in "${renames[@]+"${renames[@]}"}"; do
    [[ "$r" == *=* && "${r%%=*}" != "" && "${r#*=}" != "" ]] \
        || die "--rename takes <old>=<new>, got '$r'"
done
for p in "${params[@]+"${params[@]}"}"; do
    [[ "$p" == *=* ]] || die "-G takes <name>=<value>, got '$p'"
done

ref=""
if [[ $self_check -eq 1 || -n "$gold_dir" ]]; then
    [[ ${#pos[@]} -eq 2 ]] || short_usage
    [[ $self_check -eq 0 || -z "$gold_dir" ]] || die "--self-check and --gold-dir exclude each other"
else
    [[ ${#pos[@]} -eq 3 ]] || short_usage
    ref=${pos[2]}
fi
flist_arg=${pos[0]}
top=${pos[1]}

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(git -C "$script_dir" rev-parse --show-toplevel 2>/dev/null) \
    || die "cannot find the repository from $script_dir"

if [[ -n "${YOSYS:-}" ]]; then
    yosys_bin=$YOSYS
elif [[ -x /opt/oss-cad-suite/bin/yosys ]]; then
    yosys_bin=/opt/oss-cad-suite/bin/yosys
else
    yosys_bin=$(command -v yosys) || die "yosys not found (set YOSYS)"
fi

# The list's name relative to rtl/: rtl/x.f, x.f and x all name rtl/x.f.
flist=$(basename "$flist_arg")
[[ "$flist" == *.f ]] || flist="$flist.f"

gate_root=${gate_dir:-$repo/rtl}
[[ -d "$gate_root" ]] || die "gate directory $gate_root does not exist"
gate_root=$(cd "$gate_root" && pwd)

work=$(mktemp -d "${TMPDIR:-/tmp}/rtl_equiv.XXXXXX")
cleanup() {
    if [[ $keep -eq 1 ]]; then
        echo "rtl_equiv: work directory kept at $work" >&2
    else
        rm -rf "$work"
    fi
}
trap cleanup EXIT

# read_list <file.f>: the list's entries, one per line, with the CMake
# reader's rule (rtl/cmake/RtlFilelist.cmake): trim, skip blank and '#' lines.
read_list() {
    local line
    while IFS= read -r line || [[ -n "$line" ]]; do
        line="${line#"${line%%[![:space:]]*}"}"
        line="${line%"${line##*[![:space:]]}"}"
        [[ -z "$line" || "$line" == \#* ]] && continue
        printf '%s\n' "$line"
    done < "$1"
}

if [[ $self_check -eq 1 ]]; then
    gold_root=$gate_root
elif [[ -n "$gold_dir" ]]; then
    [[ -d "$gold_dir" ]] || die "gold directory $gold_dir does not exist"
    gold_root=$(cd "$gold_dir" && pwd)
else
    git -C "$repo" rev-parse --verify --quiet "$ref^{commit}" >/dev/null \
        || die "'$ref' is not a commit"
    gold_root=$work/gold/rtl
    mkdir -p "$gold_root"
    git -C "$repo" show "$ref:rtl/$flist" > "$gold_root/$flist" 2>/dev/null \
        || die "rtl/$flist does not exist at $ref"
    while IFS= read -r f; do
        mkdir -p "$gold_root/$(dirname "$f")"
        git -C "$repo" show "$ref:rtl/$f" > "$gold_root/$f" 2>/dev/null \
            || die "rtl/$f (listed in $flist at $ref) does not exist at $ref"
    done < <(read_list "$gold_root/$flist")
fi

# side_files <root>: the absolute, yosys-quoted file arguments for one side.
side_files() {
    local root=$1 f out=""
    [[ -f "$root/$flist" ]] || die "$root/$flist does not exist"
    while IFS= read -r f; do
        [[ -f "$root/$f" ]] || die "$root/$f (listed in $flist) does not exist"
        out+=" \"$root/$f\""
    done < <(read_list "$root/$flist")
    [[ -n "$out" ]] || die "$root/$flist lists no files"
    printf '%s' "$out"
}
gold_files=$(side_files "$gold_root")
gate_files=$(side_files "$gate_root")

# --mem bbox trusts the RAM wrappers, so a textual change to one is named.
if [[ "$mem" == bbox ]]; then
    while IFS= read -r f; do
        [[ "$f" == prim/prim_ram_* && -f "$gold_root/$f" ]] || continue
        cmp -s "$gold_root/$f" "$gate_root/$f" || echo "rtl_equiv: warning: $f" \
            "differs between the sides and --mem bbox does not compare it;" \
            "prove it on its own list with --mem map" >&2
    done < <(read_list "$gate_root/$flist")
fi

def_args=""
for d in "${defines[@]+"${defines[@]}"}"; do def_args+=" -D$d"; done
chparam=""
for p in "${params[@]+"${params[@]}"}"; do chparam+=" -chparam ${p%%=*} ${p#*=}"; done

# The register-output selection: the Q side of every flip-flop cell.
reg_q='t:$*dff* %co:+[Q] t:* %d'

# side_script <name> <files>: one side's read and preparation, written to
# <name>.il as a single flattened module named <name>.
side_script() {
    local name=$1 files=$2 r
    echo "read_verilog -sv$def_args$files"
    echo "hierarchy -check -top $top$chparam"
    if [[ "$mem" == bbox ]]; then
        echo "blackbox *prim_ram_*"
    fi
    echo "proc"
    echo "flatten"
    echo "memory"
    echo "opt_clean"
    echo "opt -fast"
    echo "opt_clean"
    if [[ "$name" == gold ]]; then
        for r in "${renames[@]+"${renames[@]}"}"; do
            echo "cd $top"
            echo "rename ${r%%=*} ${r#*=}"
            echo "cd .."
        done
    fi
    if [[ "$mem" == bbox ]]; then
        # Each RAM wrapper instance becomes a cut: its inputs are new outputs
        # (obligations) and its outputs new inputs (shared by name).
        echo "tee -q -o $work/rams_$name.txt dump $top/t:*prim_ram_*"
        echo "expose -evert $top/t:*prim_ram_*"
    fi
    if [[ "$match" == state ]]; then
        echo "cd $top"
        echo "select -set keep_names $reg_q"
        echo "rename -hide w:* @keep_names %d"
        echo "cd .."
    fi
    # Single-bit flip-flops, so equiv_struct can merge a register bit by bit:
    # a renamed shift register, or registers regrouped into a packed struct,
    # then line up with the old ones.
    echo "simplemap t:\$*dff* t:\$*dlatch* %u"
    echo "opt_clean"
    echo "tee -q -o $work/ports_$name.txt portlist $top"
    echo "rename $top $name"
    echo "write_rtlil -selected $work/$name.il"
}

for r in "${renames[@]+"${renames[@]}"}"; do
    [[ "$r" != *[[:space:]]* ]] || die "--rename names cannot contain whitespace"
done
side_script gold "$gold_files" > "$work/gold.ys"
side_script gate "$gate_files" > "$work/gate.ys"

now() { date +%s.%N; }
elapsed() { awk -v a="$1" -v b="$(now)" 'BEGIN { printf "%.1f", b - a }'; }

# Every yosys run is a tracked background child, so an interrupted or timed-out
# script stops its yosys processes instead of leaving them running.
children=()
stop_children() {
    local pid
    for pid in "${children[@]+"${children[@]}"}"; do kill "$pid" 2>/dev/null || true; done
}
trap 'stop_children; exit 130' INT TERM

# start_yosys <log> <script>: launch one run; its pid is in $!.
start_yosys() {
    if [[ -n "$time_limit" ]]; then
        # yosys can sit on SIGTERM inside a SAT call; KILL follows after 10 s.
        timeout -k 10 "$time_limit" "$yosys_bin" -q -l "$1" "$2" > /dev/null 2>&1 &
    else
        "$yosys_bin" -q -l "$1" "$2" > /dev/null 2>&1 &
    fi
    children+=("$!")
}

# check_killed <rc> <start> <what>: exit 3 for a --timeout expiry, exit 2 for
# a run killed for any other reason (the kernel's OOM killer, above all).
check_killed() {
    local rc=$1 start=$2 what=$3 ran
    [[ $rc -eq 124 || $rc -eq 137 ]] || return 0
    ran=$(elapsed "$start")
    if [[ -n "$time_limit" ]] && awk -v r="$ran" -v l="$time_limit" 'BEGIN { exit !(r >= l) }'; then
        echo "rtl_equiv: TIMEOUT - $what of $top exceeded ${time_limit}s; nothing is proven" >&2
        exit 3
    fi
    echo "rtl_equiv: ERROR - $what of $top was killed after ${ran}s (out of memory?" \
         "--serial halves the elaboration peak; --mem bbox removes mapped RAMs)" >&2
    exit 2
}

# The two sides elaborate in parallel unless --serial.
t0=$(now)
gold_rc=0
gate_rc=0
start_yosys "$work/gold.log" "$work/gold.ys"
gold_pid=$!
[[ $serial -eq 0 ]] || { wait "$gold_pid" || gold_rc=$?; }
t_gate=$(now)
start_yosys "$work/gate.log" "$work/gate.ys"
gate_pid=$!
[[ $serial -eq 1 ]] || { wait "$gold_pid" || gold_rc=$?; }
wait "$gate_pid" || gate_rc=$?
check_killed "$gold_rc" "$t0" "the gold elaboration"
check_killed "$gate_rc" "$t_gate" "the gate elaboration"
for side in gold gate; do
    rc_var=${side}_rc
    if [[ ${!rc_var} -ne 0 ]]; then
        echo "rtl_equiv: the $side side failed to elaborate:" >&2
        grep -E 'ERROR' "$work/$side.log" >&2 || tail -20 "$work/$side.log" >&2
        exit 2
    fi
done
t_prep=$(elapsed "$t0")

# The interfaces must agree exactly: an output present on one side only would
# carry no $equiv obligation and pass unchecked. In --mem bbox the RAM cuts are
# ports too, and each instance must also be the same wrapper with the same
# parameters (its type name encodes them).
if [[ "$mem" == bbox ]] && ! diff <(grep -E '^ *cell ' "$work/rams_gold.txt" | sort) \
                                  <(grep -E '^ *cell ' "$work/rams_gate.txt" | sort) \
                                  > "$work/rams.diff"; then
    echo "rtl_equiv: NOT EQUIVALENT - the RAM wrapper instances of $top differ (< gold, > gate):"
    grep -E '^[<>]' "$work/rams.diff" | sed 's/^/  /'
    exit 1
fi
if ! diff <(tail -n +2 "$work/ports_gold.txt" | sort) \
          <(tail -n +2 "$work/ports_gate.txt" | sort) > "$work/ports.diff"; then
    echo "rtl_equiv: NOT EQUIVALENT - the port lists of $top differ (< gold, > gate):"
    grep -E '^[<>]' "$work/ports.diff" | sed 's/^/  /'
    exit 1
fi

# proof_script <strategy>: the equivalence run for one equiv_struct strategy
# (header, FLOW). fwd keeps every combinational cell type forward-only.
comb_types="not pos neg and or xor xnor reduce_and reduce_or reduce_xor"
comb_types+=" reduce_xnor reduce_bool shl shr sshl sshr shift shiftx lt le eq ne"
comb_types+=" eqx nex ge gt add sub mul div mod divfloor modfloor pow logic_not"
comb_types+=" logic_and logic_or mux pmux bmux demux bwmux alu macc lcu fa"
comb_types+=" _NOT_ _AND_ _NAND_ _OR_ _NOR_ _XOR_ _XNOR_ _ANDNOT_ _ORNOT_ _MUX_"
comb_types+=" _NMUX_ _AOI3_ _OAI3_ _AOI4_ _OAI4_"
proof_script() {
    local strategy=$1 t struct_cmd=""
    case "$strategy" in
        fwd)
            struct_cmd="equiv_struct -icells -fwd"
            for t in $comb_types; do struct_cmd+=" -fwonly \$$t"; done ;;
        full) struct_cmd="equiv_struct -icells" ;;
        none) struct_cmd="" ;;
    esac
    cat <<EOF
read_rtlil $work/gold.il
read_rtlil $work/gate.il
equiv_make gold gate equiv
hierarchy -top equiv
$struct_cmd
equiv_simple -seq $seq_n
equiv_induct -seq $seq_n
tee -q -o $work/status_$strategy.txt equiv_status
equiv_status -assert
EOF
}

case "$struct" in
    both) strategies="fwd full" ;;
    *) strategies=$struct ;;
esac

# run_proof <strategy>: 0 proven, 1 unproven, 2 the run stopped early.
run_proof() {
    local strategy=$1 rc=0 start
    proof_script "$strategy" > "$work/equiv_$strategy.ys"
    start=$(now)
    start_yosys "$work/equiv_$strategy.log" "$work/equiv_$strategy.ys"
    wait "$!" || rc=$?
    check_killed "$rc" "$start" "the $strategy proof"
    [[ -s "$work/status_$strategy.txt" ]] || return 2
    [[ $rc -eq 0 ]] || return 1
    return 0
}

gold_label=${ref:-$gold_root}
[[ $self_check -eq 1 ]] && gold_label="self"

t1=$(now)
verdict=1
proved_by=""
first_failed=""
tried=""
for strategy in $strategies; do
    tried+="${tried:+,}$strategy"
    rc=0
    run_proof "$strategy" || rc=$?
    case $rc in
        0) verdict=0; proved_by=$strategy; break ;;
        1) [[ -n "$first_failed" ]] || first_failed=$strategy ;;
        2)
            echo "rtl_equiv: ERROR - the $strategy proof stopped before equiv_status" >&2
            grep -E 'ERROR' "$work/equiv_$strategy.log" >&2 \
                || tail -20 "$work/equiv_$strategy.log" >&2
            exit 2 ;;
    esac
done
t_proof=$(elapsed "$t1")
t_total=$(elapsed "$t0")

summary="$top gold=$gold_label gate=$gate_root seq=$seq_n match=$match mem=$mem"
summary+=" struct=${proved_by:-$tried} prep=${t_prep}s proof=${t_proof}s total=${t_total}s"

# summarize_unproven <status.txt>: one line per unproven signal with its bit
# count. A named signal prints as its flattened name, an unnamed net as the
# source line or the Yosys-internal name it came from, a constant as itself.
summarize_unproven() {
    awk '
    function sig(s) {
        if (match(s, /^[^ ]+( \[[0-9]+\])?/)) return substr(s, 1, RLENGTH)
        return s
    }
    function rank(k) {
        if (k ~ /^net from/) return 2
        if (k ~ /^unnamed/) return 3
        if (k == "") return 4
        return 1
    }
    function name(x, side,    k) {
        k = x; sub(/ \[[0-9]+\]$/, "", k)
        if (k ~ /^\\/) { sub(/^\\/, "", k); sub(/_(gold|gate)$/, "", k); return k }
        if (match(k, /rtl\/[^:$ ]*\.sv:[0-9]+/))
            return "net from " substr(k, RSTART + 4, RLENGTH - 4) " (" side ")"
        if (k ~ /^\$/) { sub(/_(gold|gate)$/, "", k); return "unnamed " k }
        return ""
    }
    /Unproven/ {
        rest = $0; sub(/^.*Unproven \$equiv [^ ]*: /, "", rest)
        a = sig(rest); b = sig(substr(rest, length(a) + 2))
        na = name(a, "gold"); nb = name(b, "gate")
        key = (rank(nb) < rank(na)) ? nb : na
        if (key == "") key = "constant: gold " a ", gate " b
        if (!(key in n)) order[++k] = key
        n[key]++
    }
    END { for (i = 1; i <= k; i++) printf "    %s (%d)\n", order[i], n[order[i]] }
    ' "$1"
}

if [[ $verdict -eq 0 ]]; then
    echo "rtl_equiv: EQUIVALENT - $summary"
    [[ $quiet -eq 1 ]] || echo "  $(grep -E 'Of those cells' "$work/status_$proved_by.txt" | head -1 | sed 's/^ *//')"
    exit 0
fi
status=$work/status_$first_failed.txt
echo "rtl_equiv: NOT EQUIVALENT - $summary"
if [[ $quiet -eq 0 ]]; then
    echo "  $(grep -E 'Of those cells' "$status" | head -1 | sed 's/^ *//') ($first_failed)"
    echo "  unproven obligations, by signal (bits), from the $first_failed run:"
    summarize_unproven "$status" | head -n 40
    n_groups=$(summarize_unproven "$status" | wc -l)
    [[ $n_groups -le 40 ]] || echo "    ... $((n_groups - 40)) more; -keep keeps $(basename "$status")"
fi
exit 1
