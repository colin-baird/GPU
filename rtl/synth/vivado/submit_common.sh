#!/usr/bin/env bash
# Launch helpers for submit.sh, the Vivado probe launcher. Source, don't
# execute:
#   . "${here}/submit_common.sh"
#   vv_check_worker
#   vv_refuse_if_locked <job>
#   vv_stage <job> <files...>
#   vv_launch <job> <rev> <top> <timeout-secs>
#
# THIS IS THE QUARTUS LAUNCH DISCIPLINE, UNCHANGED, ON A DIFFERENT TOOL. The
# rules in synth/probes/submit_common.sh were bought with destroyed rounds and
# orphaned flows, and none of them are Quartus-specific: they are properties of
# driving a long job on a laptop VM over ssh.
#
#   - The holder ssh allocates a pty (-tt), so a dead local holder hangs up the
#     remote session instead of ORPHANING the flow.
#   - The flow runs under a per-job-dir flock (builds/<job>/.flow.lock), so a
#     second submission against an in-flight job dir is REFUSED (exit 3)
#     rather than corrupting it. Distinct job dirs run concurrently by design.
#   - The launcher owns every destructive step in the job dir and takes it
#     inside the lock, before the flow; the harvest is read-only on the worker.
#   - The flow's last act inside the lock writes .flow.done; the harvest
#     requires it with status=0.
#
# WHAT IS DIFFERENT FROM THE QUARTUS LAUNCHER, and why (worker doc rule V1):
#
#   - THE FLOW BODY IS A SCRIPT, common/flow.sh, staged into the job dir.
#     Vivado's body needs admission control and a conditional exit inside the
#     lock; the Quartus launcher's own header names this as the escape hatch
#     for exactly that case, and taking it means none of the quoting rules
#     about backticks and dollar signs apply here.
#   - PARALLELISM IS NOT A LADDER, IT IS ADMISSION CONTROL. Quartus's
#     choose_parallel.sh always launches, just with fewer threads. Vivado's
#     common/admit.sh can REFUSE (exit 9): one invocation costs ~5 GB on a
#     16 GB VM shared with Quartus fits, so an over-committed launch does not
#     run slower, it OOM-kills a neighbour. At most two Vivado flows, and a
#     free-RAM floor besides.
#   - There is no quartus_map analogue to keep single-threaded: Vivado's
#     helper-process launch works under Rosetta unmodified, so every stage runs
#     at the chosen thread count.

# The VM is the SAME MACHINE as the Quartus worker and the same ssh alias
# reaches it; Vivado lives beside Quartus in ~/.local/bin, wrapped the same way
# (a shim `uname` plus rosetta-noaot). Only the tool differs, which is why
# there is no second host alias to configure.
VV_HOST=${VV_HOST:-quartus-vm}
# The one part with a verified end-to-end run on this install. Other xcku5p
# packages/speeds exist; query them with `get_parts xcku5p*` rather than
# guessing a part string.
VV_PART=${VV_PART:-xcku5p-ffvb676-2-e}
# out-of-context: no I/O buffers, the analogue of Quartus VIRTUAL_PIN. `top`
# is for a design with a real XDC and real pins.
VV_MODE=${VV_MODE:-ooc}
# The constraint file staged as the job dir's XDC. A probe that names none
# falls back to the shared 6.667 ns clocks.xdc, which is not the gate period
# (rtl/CLAUDE.md rule 7); a gate run names clocks_shell.xdc or clocks_f2.xdc.
VV_XDC=${VV_XDC:-}
# 1 adds phys_opt_design after place and after route (build.tcl). Default 0:
# a probe's numbers stay comparable with the rounds already harvested. The
# Fmax rounds set it; the knob rides the ssh environment because flow.sh's
# positional list ends in an optional (possibly empty) thread count.
VV_PHYSOPT=${VV_PHYSOPT:-0}

vv_check_worker() {
    # `vivado -version` costs ~10-15 s of JIT Rosetta start-up, so the liveness
    # check is the cheap one -- reachability plus the wrapper's presence. A
    # wrapper that is present but broken fails in the flow, with the log to
    # say so; what this must never do is make every submission pay a quarter
    # minute to learn the VM is up.
    ssh -o BatchMode=yes -o ConnectTimeout=10 "${VV_HOST}" \
        'test -x ~/.local/bin/vivado && test -x ~/.local/bin/rosetta-noaot' >/dev/null 2>&1 \
        || { echo "worker unavailable (or the Vivado wrappers are missing) - log SYNTH-PENDING and move on"; exit 2; }
}

# vv_refuse_if_locked <job>
# Call BEFORE staging: a refused submission must not overwrite the sources a
# running flow is reading either. The launch's own flock stays the
# authoritative guard; this only closes the rsync window.
vv_refuse_if_locked() {
    local job=$1
    # The name rule is checked FIRST, before anything reaches the worker: the
    # Quartus and Vivado job dirs live in one builds/ tree on one VM, and a
    # name collision would put two tools in one directory. A mistyped job name
    # must not so much as touch a Quartus job's lock on its way to being
    # rejected.
    case ${job} in vv-*) ;; *) echo "job name '${job}' must start with vv- (Vivado jobs share builds/ with the Quartus jobs)"; exit 4 ;; esac
    if ! ssh -o BatchMode=yes "${VV_HOST}" \
            "test ! -e builds/${job}/.flow.lock || flock -n builds/${job}/.flow.lock -c true"; then
        echo "job ${job} REFUSED: a flow already holds builds/${job}/.flow.lock (see ./worker_status.sh)"
        exit 3
    fi
}

# vv_sources_from_f <path-to-.f>
# Prints the .f list's entries as absolute paths, one per line, in the list's
# order (which is the compile order): blank lines and `#` comments dropped,
# leading/trailing whitespace trimmed, relative entries resolved against the
# .f file's own directory. Use it wherever a probe's file set IS a tree list.
vv_sources_from_f() {
    local f=$1 dir; dir=$(cd "$(dirname "$f")" && pwd)
    sed -e 's/[[:space:]]*#.*$//' -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' "$f" \
        | grep . | sed "s|^\([^/]\)|${dir}/\1|"
}

# vv_stage <job> <source files...>
# Ships the sources flat, writes sources.f from their basenames IN THE ORDER
# GIVEN (packages first), and stages the flow scripts and the XDC.
vv_stage() {
    local job=$1; shift
    local here; here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
    # Flat staging means two same-named files would silently clobber each
    # other on the worker; a whole-tree list is where that can first happen.
    local dups; dups=$(printf '%s\n' "$@" | xargs -n1 basename | sort | uniq -d)
    [ -z "${dups}" ] || { echo "refusing to stage ${job}: duplicate basenames in the source list:"; echo "${dups}"; exit 4; }
    ssh -o BatchMode=yes "${VV_HOST}" "mkdir -p builds/${job}"
    rsync -a "$@" "${VV_HOST}:builds/${job}/"
    printf '%s\n' "$@" | xargs -n1 basename \
        | ssh -o BatchMode=yes "${VV_HOST}" "cat > builds/${job}/sources.f"
    rsync -a "${here}/common/build.tcl" "${here}/common/flow.sh" \
             "${VV_XDC:-${here}/common/clocks.xdc}" \
             "${VV_HOST}:builds/${job}/"
    vv_provenance "$@" | ssh -o BatchMode=yes "${VV_HOST}" "cat > builds/${job}/provenance.txt"
}

# vv_provenance <source files...>
# Prints the job's provenance.txt: the commit of the sources' tree ($RTL_DIR),
# flow_commit when the flow scripts' checkout is at another, whether any staged
# file differs from its tree (dirty=1; unknown if git cannot say), a digest of
# the sources in staging order, the constraint file and its digest, the time.
vv_provenance() {
    local here; here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
    local src=${RTL_DIR:-${here}} xdc=${VV_XDC:-${here}/common/clocks.xdc}
    local commit flow_commit st_src st_flow dirty=unknown
    commit=$(git -C "${src}" rev-parse HEAD 2>/dev/null) || commit=unknown
    if st_src=$(git -C "${src}" status --porcelain -- "$@" 2>/dev/null) \
        && st_flow=$(git -C "${here}" status --porcelain -- "${here}/common/build.tcl" \
            "${here}/common/flow.sh" "${xdc}" 2>/dev/null); then
        dirty=$([ -z "${st_src}${st_flow}" ] && echo 0 || echo 1)
    fi
    echo "commit=${commit}"
    if flow_commit=$(git -C "${here}" rev-parse HEAD 2>/dev/null) && [ "${flow_commit}" != "${commit}" ]; then
        echo "flow_commit=${flow_commit}"
    fi
    echo "dirty=${dirty}"
    echo "sources_sha256=$(sha256sum "$@" | sed 's|  .*/|  |' | sha256sum | cut -c1-64)"
    echo "xdc=${xdc#"${here}"/}"
    echo "xdc_sha256=$(sha256sum < "${xdc}" | cut -c1-64)"
    echo "staged=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}

# vv_launch <job> <rev> <top> <timeout-secs>
# Blocks for the whole flow by design; run the submit script itself as a local
# background task to make the job asynchronous.
vv_launch() {
    local job=$1 rev=$2 top=$3 timeout_s=$4
    local here; here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
    case ${VIVADO_THREADS:-} in ''|*[!0-9]*)
        [ -z "${VIVADO_THREADS:-}" ] || { echo "VIVADO_THREADS must be a positive integer (got '${VIVADO_THREADS}')"; exit 4; } ;;
    esac
    # The admission policy lives in the repo and is refreshed on the worker at
    # every launch: one file beside the job dirs, replaced by an atomic rename
    # so a concurrent launch never reads a half-written copy.
    scp -q "${here}/common/admit.sh" "${VV_HOST}:builds/.vivado_admit.sh.$$" \
        && ssh -o BatchMode=yes "${VV_HOST}" "mv -f builds/.vivado_admit.sh.$$ builds/.vivado_admit.sh"
    echo "job ${job} started (rev ${rev}, top ${top}, part ${VV_PART}, mode ${VV_MODE}, timeout ${timeout_s}s, threads ${VIVADO_THREADS:-by occupancy}, physopt ${VV_PHYSOPT})"
    ssh -tt -o BatchMode=yes "${VV_HOST}" \
        "cd builds/${job} && VV_PHYSOPT=${VV_PHYSOPT} flock -n -E 73 .flow.lock sh flow.sh ${rev} ${top} ${VV_PART} ${VV_MODE} ${timeout_s} ${VIVADO_THREADS:-}" \
        || { rc=$?; case ${rc} in
                 73) echo "job ${job} REFUSED: a flow already holds builds/${job}/.flow.lock (see ./worker_status.sh)"; exit 3 ;;
                 9)  echo "job ${job} REFUSED by admission control: too many Vivado flows, or not enough free RAM (see the reason above, and ./worker_status.sh)"; exit 9 ;;
                 *)  echo "job ${job} FAILED (ssh/flow exit ${rc}) - inspect builds/${job}/run.log and builds/${job}/${rev}.vivado.log"; exit "${rc}" ;;
             esac; }
    echo "job ${job} finished (rev ${rev}) - harvest with harvest.sh"
}
