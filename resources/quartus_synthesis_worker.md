# Quartus Synthesis Worker

The remote machine that serves as the **physical authority** for the RTL effort
(`/rtl/CLAUDE.md` — resource fit and static timing analysis). It is a Quartus
installation reachable over SSH from the devcontainer; this document is the
operator reference for what it is, how access is provisioned, and how to drive
it. The submit-and-poll wrapper `tools/quartus_remote.py` and the fit-report
comparator `tools/quartus_compare.py` remain **(planned)** — when they land they
will be thin clients of the transport described here, and this doc stays the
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
run (`Can't find database file db/*.wrk`). Poll, verify stage completion, and
harvest **from within a single ssh session**, or verify completion by reading
the flow's own final log lines rather than by directory listing.

## Driving a synthesis job

Convention: one directory per job under `~/builds/<job-name>/` on the VM.
The shape of a run:

```sh
# 1. Ship sources + a project .tcl (or .qpf/.qsf) to the VM
rsync -a <files> quartus-vm:builds/<job>/

# 2. Run the flow remotely, in the FOREGROUND under a remote timeout
ssh quartus-vm 'cd builds/<job> && timeout -k 30 3600 sh -c "\
  quartus_sh -t setup.tcl && \
  quartus_map <rev> && quartus_fit <rev> && quartus_sta <rev>"'
# L0-only checks stop at: quartus_map <rev> --analysis_and_elab

# 3. Pull reports back (never parse over the wire; keep local copies)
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
would destroy. Exactly one prior round is kept.

Full fits take minutes to tens of minutes under emulation, so they still run
**asynchronously** per the tier-2 submit-and-poll discipline — but the asynchrony
belongs on the *local* side (a background Bash task holding the `ssh`), never on
the remote side. The two rules below are mandatory; both come from real hangs on
this worker.

### Rule 1 — every generated `.qsf` sets `NUM_PARALLEL_PROCESSORS 1`

```tcl
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
```

Quartus's default parallel compile spawns `--ipc_mode` helper processes, and
that IPC path **deadlocks under Rosetta** on this VM — `quartus_map` hangs
indefinitely with no progress and no error. Single-processor mode removes the
helpers entirely; a run that hung twice in a row completed once the assignment
was in place, at the cost of wall-clock time on large designs (a 256-PE array
single-threaded under emulation takes a while).

Put the assignment in the **`setup.tcl`**, not in a hand-patched `.qsf`.
`setup.tcl` does `project_new -overwrite` and regenerates the project files, so
a hand-edit is silently discarded on the next sweep. All three probe setups
(`rtl/synth/probes/{tensor_array,mult_pack,pe_pack}/setup.tcl`) carry it.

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
- **The flow runs under `flock` on `builds/<job>/.flow.lock`** (with
  `-E 73` so lock-busy is distinguishable from a failing flow), which turns
  that same-dir double launch into an immediate refusal. The lock is held by
  the flow's process and releases on any exit — no cleanup, no stale-lock
  state. `run.log` is truncated only after acquisition, so a refused attempt
  cannot clobber a live flow's log.

**Parallel jobs are supported and encouraged across *distinct* job dirs**:
every flow is single-core (rule 1), so concurrent probes each take one of the
VM's cores plus their memory footprint. The unit probes are small (~1–2 GB
peak); run several at once freely. The full-cluster fits peak higher — check
free memory before stacking more than one of those. The thing that is never
allowed is two flows in ONE job dir, and the lock now enforces it.
`probes/worker_status.sh` lists every lock-held job with its current stage.

A minimal project `.tcl` is just:

```tcl
project_new <rev> -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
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
directories are still the only real space hogs (tens of MB to a few GB per job),
and `harvest.sh` still deletes them after pulling reports; keeping a couple of
in-flight jobs' build state around for a re-fit is now fine rather than
reckless. Keep `~/builds/ssh-test/` (the provisioning smoke build) as the
known-good reference.

Note that `NUM_PARALLEL_PROCESSORS 1` (rule 1) leaves the VM's 8 vCPUs mostly
idle during a fit, so **concurrent jobs in separate `~/builds/<job>/` directories
are the way to use the machine** — not parallelism inside one compile.

## Relationship to the RTL validation tiers

This transport is what `/rtl/CLAUDE.md` tier 2 runs on. The standing rule there
still applies: the canonical tier-2 entry point is `tools/quartus_remote.py`
**(planned)**; until it exists, remote Quartus runs are ad-hoc and should follow
the job-directory convention above so the wrapper can adopt them unchanged.
