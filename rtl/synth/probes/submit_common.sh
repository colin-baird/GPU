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
#     cleanup. Distinct job dirs run concurrently by design -- every flow is
#     single-core (rule 1's NUM_PARALLEL_PROCESSORS 1), so parallelism across
#     jobs is the intended way to use the worker.
#
#   - run.log is truncated only AFTER the lock is acquired, so a refused
#     submission cannot clobber the in-flight flow's log.
#
# In-flight state is inspectable with ./worker_status.sh.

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

# probe_launch <job> <rev> <timeout-secs>
# Blocks for the whole flow by design; run the submit script itself as a
# local background task to make the job asynchronous.
probe_launch() {
    local job=$1 rev=$2 timeout_s=$3
    echo "job ${job} started (rev ${rev}, timeout ${timeout_s}s)"
    # Quoting layers: the outer double quotes are expanded locally (job, rev,
    # timeout); flock -c gets one single-quoted command whose embedded sh -c
    # body is double-quoted. No local variable appears inside the remote body.
    # -E 73 makes lock-busy unambiguous: a failing flow exits with quartus's
    # own status (or timeout's 124), never 73.
    ssh -tt -o BatchMode=yes quartus-vm \
        "cd builds/${job} && flock -n -E 73 .flow.lock -c 'timeout -k 30 ${timeout_s} sh -c \"quartus_sh -t setup.tcl && quartus_map ${rev} && quartus_fit ${rev} && quartus_sta ${rev} && quartus_sta -t report_paths.tcl ${rev}\" > run.log 2>&1'" \
        || { rc=$?; if [ "${rc}" -eq 73 ]; then
                 echo "job ${job} REFUSED: a flow already holds builds/${job}/.flow.lock (see ./worker_status.sh)"; exit 3;
             else
                 echo "job ${job} FAILED (ssh/flow exit ${rc}) - inspect builds/${job}/run.log"; exit "${rc}";
             fi; }
    echo "job ${job} finished (rev ${rev}) - harvest with harvest.sh"
}
