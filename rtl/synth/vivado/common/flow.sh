#!/bin/sh
# The Vivado flow's worker-side body. Runs ON THE WORKER, in the job dir,
# UNDER THE JOB'S FLOW LOCK -- the launcher invokes it as
#   flock -n -E 73 .flow.lock sh flow.sh <rev> <top> <part> <mode> <timeout> [threads]
# so a second submission against an in-flight job dir is refused by flock (73)
# before this script runs at all.
#
# WHY THE BODY IS A SCRIPT AND NOT AN SSH COMMAND STRING. The Quartus launcher
# spells its flow body into the ssh command line, which is why that body has to
# stay free of quotes, newlines and dollar signs. This flow needs admission
# control, a marker file and a conditional exit inside the lock, so it takes
# the escape hatch the Quartus launcher's own header names: ship the body as a
# script in the job dir and run `sh flow.sh`. Everything below therefore runs
# in one shell, inside one lock, with ordinary quoting.
#
# THE ORDER OF OPERATIONS IS THE SAFETY PROPERTY, and it is the Quartus one:
#   1. claim the tool marker (admission counts it, worker_status.sh reads it);
#   2. admission control -- refuse rather than OOM the VM (exit 9);
#   3. clear the PRIOR round's artifacts, here, inside the lock. The launcher
#      owns every destructive step in the job dir; the harvest is read-only on
#      the worker, so a harvest can never pull state out from under a running
#      stage, and a stale report can never sit beside a fresh one waiting to be
#      misread as this round's;
#   4. truncate run.log only now, so a refused submission cannot clobber a live
#      flow's log;
#   5. run the flow under `timeout -k 30`, which signals the whole process
#      group so a wedged Vivado tree cleans itself up rather than eating the
#      VM's RAM;
#   6. write .flow.done as the LAST act inside the lock. The harvest requires
#      it with status=0.
set -eu
rev=${1:?usage: flow.sh <rev> <top> <part> <mode> <timeout> [threads]}
top=${2:?}
part=${3:?}
mode=${4:?}
timeout_s=${5:?}
threads_override=${6:-}
# Physical-optimisation knob, carried in the environment by the launcher
# (an empty positional would shift the argument list).
physopt=${VV_PHYSOPT:-0}

echo vivado > .flow.tool

threads=$(sh ../.vivado_admit.sh .. "${threads_override}") || exit 9

rm -rf .flow.done .Xil "${rev}".*.rpt "${rev}".metrics.txt "${rev}".vivado.log

{
    echo "threads=${threads} rev=${rev} top=${top} part=${part} mode=${mode} physopt=${physopt}"
    echo "started=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > run.log

# -nojournal suppresses vivado.jou; the log is kept under the rev's name so a
# job dir never accumulates vivado_<pid>.log files that no harvest can name.
# `set -e` is lifted for exactly this command: a failing flow must still reach
# the marker below, and its status must be the marker's, not an early abort.
set +e
timeout -k 30 "${timeout_s}" \
    vivado -mode batch -source build.tcl -nojournal -log "${rev}.vivado.log" \
           -tclargs "${rev}" "${top}" "${part}" "${mode}" "${threads}" "${physopt}" \
    >> run.log 2>&1
rc=$?
set -e

echo "status=${rc} finished=$(date -u +%Y-%m-%dT%H:%M:%SZ) rev=${rev}" > .flow.done
exit "${rc}"
