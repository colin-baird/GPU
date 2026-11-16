# Quartus Synthesis Worker

> **Status: the machine is live; the Quartus flow on it is shelved.** The
> project's only target is the AWS F2, and the RTL tree's fit gate is Vivado
> on this same VM (`/resources/vivado_synthesis_worker.md`, which relies on
> this document for the machine: provisioning, access, availability, the
> job-directory convention and the launch discipline). Everything below that
> is specific to Quartus or the Cyclone V describes the flow as it stood when
> a single SM on the DE-10 Nano was the target. It is kept in case that
> target returns, is not maintained, and is run only when the user asks.

The remote machine the RTL effort's fit and static-timing jobs run on. It carries a Quartus
installation reachable over SSH from the devcontainer; this document is the
operator reference for what it is, how access is provisioned, and how to drive
it. The submit-and-poll launchers are the per-probe scripts in
`rtl/synth/probes/` (`submit_<unit>.sh` over `submit_common.sh`, with
`harvest.sh` and `worker_status.sh`), and the fit-report comparator is
`tools/quartus_compare.py`; both are clients of the transport described here.
The operator procedure is the `quartus-fit` skill; this doc stays the
reference for the machine itself.

## What the worker is

- A **Parallels VM on the project owner's laptop**: Ubuntu 24.04, **aarch64**,
  8 vCPUs, 15 GiB RAM. Hostname `ubuntu-linux-2404.local` (mDNS), user
  `parallels`.
- **Quartus Prime Lite 24.1std** (Build 1077, 03/2025) installed at
  `~/altera_lite/24.1std/quartus/`, with **Cyclone V device support** — the
  project part `5CSEBA6U23I7` (DE-10 Nano) fits successfully (smoke build in
  `~/builds/ssh-test/`).
- Quartus ships x86-64 binaries only; on this aarch64 VM every `quartus_*`
  executable is fronted by a wrapper script in `~/.local/bin` (on the default
  PATH) that runs the real binary through **Rosetta**
  (`~/.local/bin/rosetta-noaot`). Call `quartus_sh`, `quartus_map`,
  `quartus_fit`, `quartus_sta` etc. by bare name and the emulation is
  transparent. Measured overhead is modest: `quartus_sh --version` ≈ 0.9 s,
  Analysis & Elaboration of a one-register module ≈ 12 s wall.
- **Multicore compiles are safe on the VM.** Quartus's parallel `quartus_map`
  helpers used to deadlock under Rosetta — a Quartus helper-watchdog bug (an
  unretried `select()` `EINTR` read as a dead helper), amplified by Rosetta's
  JIT start-up latency. A select-EINTR-retry shim is permanently installed on
  the worker and applied automatically through `quartus/adm/qtb.sh`
  (details in the VM's `~/.local/lib/quartus-rosetta/README.md`); no flow
  change is needed to get it. `quartus_fit` and `quartus_sta` parallelise with
  in-process threads and were never affected. Safe is not the same as faster,
  though: the map helpers are separate processes, and their Rosetta start-up
  dominates — see rule 1 for why `quartus_map` still runs single-threaded.
- `rsync` is installed on both ends; it is the intended file transport.

## Access from the devcontainer

`ssh quartus-vm` — the alias is preconfigured; no password, no interactive
prompt. Provisioning chain (all automatic on container create):

1. `devcontainer.json` `initializeCommand` (runs on the host) generates a
   dedicated ed25519 keypair under `~/.claude-state/gpu-sim/ssh/` if absent,
   and refreshes `known_hosts` via `ssh-keyscan` of the VM.
2. That directory is bind-mounted read-only into the container at
   `~/.ssh-host`.
3. `.devcontainer/post-create.sh` copies the key to `~/.ssh/quartus_vm` with
   mode 0600 and writes the `Host quartus-vm` stanza into `~/.ssh/config`.

The one manual step (already done) was installing the public key in the VM's
`~/.ssh/authorized_keys`. If key auth ever breaks, that is the first thing to
re-check — print the public key with `ssh-keygen -y -f ~/.ssh/quartus_vm`.

**Liveness check** (fast, non-interactive):

```sh
ssh -o BatchMode=yes -o ConnectTimeout=10 quartus-vm 'quartus_sh --version'
```

## Availability caveats

The worker is a VM on a laptop, not a server. It is reachable only when the
laptop is awake, on the same network as the devcontainer host, and the VM is
running; `ubuntu-linux-2404.local` resolves via mDNS. **If the liveness check
fails, report the worker as unavailable and move on** — log the pending run as
`SYNTH-PENDING` in `/UNTESTED.md` per the tier-2 rules in `/rtl/CLAUDE.md`.
Never block a session waiting for the VM to appear.

**Session-consistency anomaly (observed 2026-08-17):** concurrent ssh sessions
to the VM have been observed serving time-shifted filesystem views — a poll
from a second session reported a flow complete while the fit was still
writing its `db/`, and a harvest issued on that phantom reading destroyed the
run (`Can't find database file db/*.wrk`). Directory listings are therefore
not evidence of completion; neither is `<rev>.fit.summary` (the fitter is done,
the STA has not started) or a `<rev>.sta.summary` (the job dir kept the prior
round's). `harvest.sh` no longer relies on either: it takes the job's flow lock
(kernel-held on the VM, so immune to a stale view) and reads the flow's own
completion marker in that same locked session — see rule 2's third hardening.

## Driving a synthesis job

Convention: one directory per job under `~/builds/<job-name>/` on the VM.
The shape of a run:

```sh
# 1. Ship sources + a project .tcl (or .qpf/.qsf) to the VM
rsync -a <files> quartus-vm:builds/<job>/

# 2. Run the flow remotely, in the FOREGROUND under a remote timeout
ssh quartus-vm 'cd builds/<job> && timeout -k 30 3600 sh -c "\
  quartus_sh -t setup.tcl && \
  quartus_map <rev> && quartus_fit <rev> --parallel=N && quartus_sta <rev> --parallel=N"'
# N per rule 1 (the submit scripts choose it; by hand, pick it from worker_status.sh);
# quartus_map stays single-threaded (rule 1)
# L0-only checks stop at: quartus_map <rev> --analysis_and_elab

# 3. Pull reports back (never parse over the wire; keep local copies) -- ONLY
#    once the flow has returned. The probes' harvest.sh does this under the
#    job's flow lock with the completion marker checked (rule 2); by hand,
#    do the same, never on the strength of a report's presence:
ssh quartus-vm 'cd builds/<job> && flock -n .flow.lock cat .flow.done'   # status=0 or do not pull
rsync -a quartus-vm:builds/<job>/<rev>.{fit.summary,fit.rpt,sta.rpt,map.rpt} <local-dir>/
# ... plus the per-corner setup-path reports, when the flow ran report_paths.tcl
rsync -a 'quartus-vm:builds/<job>/<rev>.paths_*.rpt' <local-dir>/
```

**The artifact set is: the four summary/full reports above, `run.log`, and the
path reports** — `<rev>.paths_full_{m40c,100c}.rpt` and
`<rev>.paths_pairs_{m40c,100c}.rpt`, one pair per slow corner (see
`rtl/synth/probes/common/report_paths.tcl`; a probe launched `--no-paths` ships
none). The path reports are what a RED gate is diagnosed from, so they are part
of the harvest rather than an afterthought: `rtl/synth/probes/harvest.sh` pulls
all of it, and sets the previous round aside under
`results/<job>/prev-<stamp>/` before writing — a re-fit reuses every file name,
and the round being compared against is exactly the one an in-place harvest
would destroy. Exactly one prior round is kept. The harvest is read-only on
the worker and refused while the flow runs (rule 2); build state is cleared by
the next submission, or by `probes/worker_gc.sh` for idle jobs.

Full fits take minutes to tens of minutes under emulation, so they still run
**asynchronously** per the tier-2 submit-and-poll discipline — but the asynchrony
belongs on the *local* side (a background Bash task holding the `ssh`), never on
the remote side. The two rules below are mandatory: rule 2 comes from real hangs on this
worker, rule 1 from measured wall-clock and result reproducibility.

### Rule 1 — parallelism is chosen at launch; the project files pin the baseline

Every `setup.tcl` sets

```tcl
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
```

as the **baseline**, which is what `quartus_map` runs at, and the launcher
overrides it for **`quartus_fit` and `quartus_sta`** on the command line:
`--parallel=N` takes precedence over the assignment with no project-file edit
(a hand-edited `.qsf` would be discarded anyway — `setup.tcl` does
`project_new -overwrite`). `quartus_map` also accepts the flag but is left
single-threaded on purpose: its parallel mode forks helper *processes*, and
under Rosetta their start-up costs more than they save — measured 47 s → 3:13
on the ALU-unit probe at `--parallel=8`, 26 s → 2:53 on `wb_arbiter` at 4, and
4:48 → 6:33 on the whole-SM map at 4. The fitter and STA parallelise with
in-process threads, and the gain is **size-dependent under Rosetta**: the
whole-SM fit runs ≈ 1.66× faster at 4, but the ~12K-ALM ALU-unit probe's fit
took 9:41 at 8 threads (16 min CPU) against 7:55 single-threaded, and the
2.3K-ALM `wb_arbiter` fit was flat (2:31 vs 2:23) — thread overhead exceeds
the parallel work on unit-scale fits. Pin `QUARTUS_PARALLEL=1` on a unit probe
when its wall time matters; let the occupancy policy run on cluster and
whole-SM fits. `N` is picked **by occupancy**, at launch, inside the job's own lock, by
`rtl/synth/probes/common/choose_parallel.sh` (refreshed onto the worker as
`builds/.choose_parallel.sh` at every launch):

| other flows holding a lock at launch | `--parallel` |
|---|---|
| 0 | **8** — the flow has the VM's 8 vCPUs to itself |
| 1 | **4** — two flows share them |
| 2 or more | **2** — RAM is the binding constraint (15 GB: the whole-SM fit peaks at ~5.5 GB single-threaded and more with threads). Keep concurrent flows ≤ 3. |

The launcher exports the value as `QUARTUS_PARALLEL`, writes it as the first
line of the job's `run.log` (`parallel=N`; `worker_status.sh` shows it per
in-flight job), and the flow bodies pass `--parallel=$QUARTUS_PARALLEL` to
`quartus_fit` and the gating `quartus_sta`; the trailing `report_paths` STA
pass runs at the baseline. The
value is fixed for the whole flow — a later launch does not re-balance a flow
already running. `QUARTUS_PARALLEL=<n> ./submit_<probe>.sh` **pins** it.

**Fitter results are not invariant under `N`.** The same netlist at
`--parallel=1` and `--parallel=8` places differently (measured on the ALU-unit
probe: 12,336 ALM / +0.202 ns at 1 vs 12,244 ALM / −0.059 ns multi-threaded;
on the whole-SM A9 fit 72,988 vs 73,324 ALM with identical register, RAM and
failure signatures). Two launches of one probe are therefore comparable only at
the same `N`: read the `parallel=` line before comparing rounds, and pin
`QUARTUS_PARALLEL` to a prior round's value when a gate is being re-checked
against it. Timing gates near zero slack are where this bites — and so does
routability at the margin: the whole-SM shape that routed single-threaded
(P48 round 7, fit 1:43) **failed to route at `--parallel=8`** on an identical
netlist (placement 7:52 instead of 45:46, then routing congestion at 2:33;
35:50 to the failure). A "fits / routes" verdict is therefore an `N`-specific
statement until the design has margin.

### Rule 2 — pty-holding `ssh` + remote `timeout` under a per-job lock, never `nohup … &`

```sh
# GOOD: the pattern probes/submit_common.sh::probe_launch implements
ssh -tt quartus-vm "cd builds/${JOB} && flock -n -E 73 .flow.lock -c \
    'timeout -k 30 3600 sh -c \"…\" > run.log 2>&1'"

# BAD: orphans the flow on the VM if it wedges, and the poller can never kill it
ssh quartus-vm "cd builds/${JOB} && nohup sh -c '…' > run.log 2>&1 &"
```

`nohup … &` followed by reconnect-and-poll leaves a wedged Quartus running with
no owner: the polling session sees a log that never advances and has no handle
to reap, and the leftover process keeps burning CPU and holding build state. With
the foreground form, `timeout -k 30 <secs>` signals the command's whole process
group, so a timed-out attempt cleans itself up. Pick the timeout from the
expected fit: 3600 s for probes, longer for full-design fits. To keep the
session non-blocking, run that single `ssh` as a **local** background task and
poll via `probes/worker_status.sh` (or `tail` the job's `run.log` over a second
short-lived `ssh`) — the local task, not the VM, is what makes the job
asynchronous.

Two hardenings, both from an observed collision (2026-08-01):

- **The holder `ssh` must allocate a pty (`-tt`).** Without one, sshd delivers
  no hangup on disconnect, so a dead local holder does NOT reap the remote
  flow — it orphans it (reparented to init, still running), which is exactly
  the state this rule exists to prevent. A subsequent "retry" then launches a
  second flow into the same project directory; two flows interleaving writes
  in one `db/` invalidate both results.
- **A killed local holder does NOT reap a running `quartus_fit` either (observed 2026-08-27).**
  The hangup reaches the `flock` shell, which exits — RELEASING the lock and never
  writing the marker — but not the fitter, because `timeout` runs its child in its
  own process group. The P48 seed-2 retry ran 2:23 h to completion orphaned with
  the lock free the whole time, so a re-submission into that job dir would have
  cleared `db/` under it. Treat a stopped submit task as an in-flight flow:
  `pgrep -af quartus_` on the worker before any re-submission to the same job, and
  read such a flow's result from `run.log` (a finished-but-unmarked flow harvests
  only with `HARVEST_ALLOW_UNMARKED=1`, and only once `pgrep` shows nothing).
- **The flow runs under `flock` on `builds/<job>/.flow.lock`** (with
  `-E 73` so lock-busy is distinguishable from a failing flow), which turns
  that same-dir double launch into an immediate refusal. The lock is held by
  the flow's process and releases on any exit — no cleanup, no stale-lock
  state. `run.log` is truncated only after acquisition, so a refused attempt
  cannot clobber a live flow's log.

A third hardening, from repeated destroyed rounds (the last on 2026-08-26): a
harvest issued between the fitter finishing and the STA finishing deleted
`db/` under the running `quartus_sta` — `fit.summary` appears minutes before
the STA starts, the job dir kept the prior round's `sta.summary`, and the
harvest deleted the database as a matter of course. Three mechanisms now make
that impossible rather than merely forbidden:

- **The launcher owns every destructive step, inside its lock, before the
  flow starts:** `db/`, `incremental_db/`, the prior round's
  `<rev>.*.rpt` / `<rev>.*.summary` and the completion marker are cleared
  there. `harvest.sh` deletes nothing on the worker. A stale STA summary can
  no longer sit beside a fresh fit summary.
- **The harvest takes the same lock, non-blocking**, for its one remote
  command (`probes/common/harvest_remote.sh`, refreshed onto the worker at
  each harvest like `choose_parallel.sh`): a held lock is a refusal (exit 3),
  kernel-enforced on the VM, so a time-shifted second-session view cannot
  fool it either.
- **The flow's last act inside the lock writes `builds/<job>/.flow.done`**
  (`status=<flow exit> finished=<utc> rev=<rev>`), and the harvest requires
  it with `status=0` in that same locked session, plus a complete report set
  whose STA summary is not older than its fit summary and nothing written
  after the marker. No marker (the flow was killed, timed out, or lost its
  holder) is exit 74, a failed flow 75, an inconsistent set 76 — each with
  the reason on stderr and the local results untouched.
  `HARVEST_ALLOW_UNMARKED=1` waives only the marker's presence (a round
  launched before the marker existed); the lock is never waived.
  `probes/worker_status.sh` lists every idle job's marker beside the in-flight
  flows.

**Parallel jobs are supported across *distinct* job dirs**, and rule 1's
occupancy policy sizes each flow's threads so the set fits the VM. Memory is
what limits stacking: the unit probes peak at ~1–2 GB, the full-cluster and
whole-SM fits at 3–7 GB (more with threads) — keep it to three flows at most. The thing that is never allowed is
two flows in ONE job dir, and the lock enforces it. `probes/worker_status.sh`
lists every lock-held job with its current stage and its `parallel=N`.

A minimal project `.tcl` is just:

```tcl
project_new <rev> -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1   ;# baseline; --parallel=N overrides (rule 1)
set_global_assignment -name TOP_LEVEL_ENTITY <top>
set_global_assignment -name SYSTEMVERILOG_FILE <top>.sv
project_close
```

The staged `quartus_map && quartus_fit && quartus_sta` chain above is preferred
over the compact `quartus_sh --flow compile <rev>`: the two are equivalent for
our purposes except that `--flow compile` also runs `quartus_asm` to produce a
bitstream, which no fit/STA probe needs and which costs extra emulated wall
time. Either form is fine as long as it is wrapped exactly as in Rule 2.

## Housekeeping

The root disk was grown and is **no longer the constraint it was**: 125 GB
total, ~60 GB used, ~60 GB free (51 %) as of 2026-07-30 — check with
`ssh quartus-vm 'df -h /'` before assuming. Quartus `db/` and `incremental_db/`
directories are still the only real space hogs (tens of MB to a few GB per job).
`harvest.sh` does not delete them (it is read-only on the worker — rule 2); a
job's build state is cleared by its next submission, and
`probes/worker_gc.sh [days] [--dry-run]` reclaims it from idle jobs whose flow
finished more than `days` ago (default 7), each deletion under the job's lock
so an in-flight flow is skipped. Run it when `df -h /` says so. Keep
`~/builds/ssh-test/` (the provisioning smoke build) as the known-good
reference.

A lone flow now runs at `--parallel=8` (rule 1), so a single big fit uses the
VM's 8 vCPUs in the fitter and STA; concurrent jobs in separate
`~/builds/<job>/` directories divide them (measured on the whole-SM A9 fit:
74 min single-threaded → ~38 min at six threads on native x86, almost all of it
in core placement; 1.66× at four threads on this VM).

## Relationship to the RTL validation tiers

This transport is what `/rtl/CLAUDE.md` tier 2 runs on. The tier-2 entry
points are the `rtl/synth/probes/submit_*.sh` launchers and `harvest.sh`,
driven per the `quartus-fit` skill; a new probe copies the closest launcher
and keeps the job-directory convention above, rather than invoking Quartus
over SSH by hand.
