#!/usr/bin/env bash
# Shared launch helpers for the probe submit scripts. Source, don't execute:
#   . "$(dirname "$0")/submit_common.sh"
#   probe_check_worker
#   probe_launch <job> <rev> <timeout-secs>
#
# What this centralizes (resources/quartus_synthesis_worker.md rule 2 plus the
# two hardenings it gained after an observed collision):
#
#   - The holder ssh allocates a pty (-tt). Without one, sshd delivers no
#     SIGHUP on disconnect, so a dead local holder ORPHANS the remote flow
#     instead of reaping it -- the flow keeps running with no owner, and a
#     resubmission then runs a second flow against the same project db,
#     invalidating both. With the pty, holder death hangs up the remote
#     session and the timeout's process group dies with it.
#
#   - The flow runs under a per-job-dir flock (builds/<job>/.flow.lock), so a
#     second submission against an in-flight job dir is REFUSED (exit 3)
#     instead of silently corrupting it. The lock is kernel-held by the flow
#     process: it releases on any exit, crash, or timeout kill, and needs no
#     cleanup. Distinct job dirs run concurrently by design.
#
#   - Per-flow parallelism is chosen AT LAUNCH, inside the lock, from the
#     worker's occupancy (the ladder lives in common/choose_parallel.sh and
#     the worker doc's rule 1) and exported to the flow as QUARTUS_PARALLEL;
#     the flow bodies pass it as --parallel=N to quartus_fit and the gating
#     quartus_sta (in-process threads; the report_paths STA pass stays at the
#     baseline), overriding the NUM_PARALLEL_PROCESSORS 1 the project files
#     pin as the baseline (rule 1).
#     quartus_map stays single-threaded on purpose: its parallel mode forks
#     helper PROCESSES whose Rosetta start-up costs more than they save
#     (measured 47 s -> 3:13 on the ALU probe at 8, 4:48 -> 6:33 on sm_top at
#     4). The value lands as the first line of run.log. QUARTUS_PARALLEL=<n>
#     in the submitter's environment pins it -- fitter results vary with N,
#     so reproducing a prior round's number means re-running at that round's
#     N.
#
#   - run.log is truncated only AFTER the lock is acquired, so a refused
#     submission cannot clobber the in-flight flow's log.
#
#   - THE LAUNCHER OWNS EVERY DESTRUCTIVE STEP IN THE JOB DIR, and takes them
#     inside its own lock, before the flow starts: db/, incremental_db/, the
#     prior round's <rev>.*.rpt / <rev>.*.summary reports and the completion
#     marker are all cleared there. harvest.sh is read-only on the worker. A
#     harvest therefore cannot pull a database out from under a running STA
#     (it used to: the fit summary lands minutes before the STA starts, and a
#     harvest issued on seeing it deleted db/ under quartus_sta and destroyed
#     the round), and a stale prior-round sta.summary can never sit beside a
#     fresh fit.summary waiting to be misread as this round's.
#
#   - The flow's LAST act inside the lock is to write .flow.done
#     (`status=<exit> finished=<utc> rev=<rev>`). harvest.sh requires it with
#     status=0 (common/harvest_remote.sh), and takes the same lock non-blocking
#     to read it, so a flow that is still running (lock held), or that was
#     killed / timed out / lost its holder (no marker), or that failed
#     (status!=0) is refused rather than harvested.
#
# In-flight state is inspectable with ./worker_status.sh; finished flows
# show there with their marker.

probe_check_worker() {
    ssh -o BatchMode=yes -o ConnectTimeout=10 quartus-vm 'quartus_sh --version' >/dev/null \
        || { echo "worker unavailable - log SYNTH-PENDING and move on"; exit 2; }
}

# probe_refuse_if_locked <job>
# Call BEFORE the rsync: a refused submission must not overwrite the sources a
# running flow is reading either. (The launch's own flock remains the
# authoritative guard -- this pre-check only closes the rsync window; the race
# between the two is a refusal either way.)
probe_refuse_if_locked() {
    local job=$1
    if ! ssh -o BatchMode=yes quartus-vm \
            "test ! -e builds/${job}/.flow.lock || flock -n builds/${job}/.flow.lock -c true"; then
        echo "job ${job} REFUSED: a flow already holds builds/${job}/.flow.lock (see ./worker_status.sh)"
        exit 3
    fi
}

# probe_launch <job> <rev> <timeout-secs> [--no-paths] [setup-args...]
# Blocks for the whole flow by design; run the submit script itself as a
# local background task to make the job asynchronous.
#   --no-paths    skip the trailing report_paths.tcl pass (probes that neither
#                 ship nor need the path reports: ram_sdp, mult_pack)
#   setup-args    forwarded to `quartus_sh -t setup.tcl` (mult_pack's N/cap);
#                 must be shell-safe tokens (alphanumeric), they cross an ssh
#                 quoting boundary verbatim
probe_launch() {
    local job=$1 rev=$2 timeout_s=$3
    shift 3
    local paths=" && quartus_sta -t report_paths.tcl ${rev}"
    if [ "${1:-}" = "--no-paths" ]; then paths=""; shift; fi
    local setup_args=${*:+ $*}
    probe_launch_cmd "${job}" "${rev}" "${timeout_s}" \
        "quartus_sh -t setup.tcl${setup_args} && quartus_map ${rev} && quartus_fit ${rev} ${PROBE_PAR} && quartus_sta ${rev} ${PROBE_PAR}${paths}"
}

# probe_launch_cmd <job> <rev> <timeout-secs> <flow-body>
# The launcher proper: everything probe_launch does EXCEPT choosing the flow
# body. Use it when a probe's flow is not the standard
# setup/map/fit/sta chain -- P29 must author and generate a Platform Designer
# system first, and teaching probe_launch a qsys vocabulary would put one
# probe's shape in every probe's launcher. The launch DISCIPLINE is what is
# shared, and it is identical either way.
#
# <flow-body> crosses two quoting boundaries verbatim (see below): keep it free
# of backticks, quotes, newlines and dollar signs -- with ONE sanctioned
# exception, the ${PROBE_PAR} token (`--parallel=$QUARTUS_PARALLEL`), which the
# remote flock shell expands from the value it exported just before the flow.
# Anything more elaborate belongs in a flow script rsync'd into the job dir,
# passed here as `sh flow.sh` (which reads $QUARTUS_PARALLEL like any script).
PROBE_PAR='--parallel=$QUARTUS_PARALLEL'
probe_launch_cmd() {
    local job=$1 rev=$2 timeout_s=$3 body=$4
    local here; here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
    # A pinned value is interpolated into the remote command: digits only.
    case ${QUARTUS_PARALLEL:-} in ''|*[!0-9]*)
        [ -z "${QUARTUS_PARALLEL:-}" ] || { echo "QUARTUS_PARALLEL must be a positive integer (got '${QUARTUS_PARALLEL}')"; exit 4; } ;;
    esac
    # The occupancy -> N policy lives in the repo and is refreshed on the
    # worker at every launch: one file beside the job dirs, replaced by an
    # atomic rename so a concurrent launch never reads a half-written copy.
    scp -q "${here}/common/choose_parallel.sh" "quartus-vm:builds/.choose_parallel.sh.$$" \
        && ssh -o BatchMode=yes quartus-vm "mv -f builds/.choose_parallel.sh.$$ builds/.choose_parallel.sh"
    echo "job ${job} started (rev ${rev}, timeout ${timeout_s}s, parallel ${QUARTUS_PARALLEL:-by occupancy})"
    # Quoting layers: the outer double quotes are expanded locally (job,
    # timeout, body, the pinned override); flock -c gets one single-quoted
    # command whose embedded sh -c body is double-quoted. The only remote-side
    # expansions are the escaped ones: the QUARTUS_PARALLEL export computed
    # INSIDE the lock (so this job's own lock counts as held and is excluded;
    # a missing or failing policy script falls back to the baseline 1 rather
    # than emitting a bare --parallel=), and the ${PROBE_PAR} token in the
    # body.
    # Inside the lock, before the flow: the prior round's build state, reports
    # and completion marker are cleared (the launcher is the ONLY thing that
    # deletes in a job dir -- see the header), then run.log is created with
    # the N the flow ran at as its first line. After the flow: the marker is
    # written with the flow's exit status, and that status is the command's.
    # -E 73 makes lock-busy unambiguous: a failing flow exits with quartus's
    # own status (or timeout's 124), never 73.
    ssh -tt -o BatchMode=yes quartus-vm \
        "cd builds/${job} && flock -n -E 73 .flow.lock -c 'export QUARTUS_PARALLEL=\$(sh ../.choose_parallel.sh .. ${QUARTUS_PARALLEL:-} || echo 1); rm -rf .flow.done db incremental_db ${rev}.*.rpt ${rev}.*.summary; echo parallel=\$QUARTUS_PARALLEL > run.log; timeout -k 30 ${timeout_s} sh -c \"${body}\" >> run.log 2>&1; rc=\$?; echo status=\$rc finished=\$(date -u +%Y-%m-%dT%H:%M:%SZ) rev=${rev} > .flow.done; exit \$rc'" \
        || { rc=$?; if [ "${rc}" -eq 73 ]; then
                 echo "job ${job} REFUSED: a flow already holds builds/${job}/.flow.lock (see ./worker_status.sh)"; exit 3;
             else
                 echo "job ${job} FAILED (ssh/flow exit ${rc}) - inspect builds/${job}/run.log"; exit "${rc}";
             fi; }
    echo "job ${job} finished (rev ${rev}) - harvest with harvest.sh"
}
