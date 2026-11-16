---
name: quartus-fit
description: SHELVED FLOW — use only when the user explicitly asks for a Quartus or Cyclone V run. Runs an RTL unit or the whole SM through Quartus on the synthesis worker VM (the shelved single-SM DE-10 Nano target) — submit a probe's fit + STA job, poll it, harvest the reports under the flow lock, check them against the probe's expected.json, and read them with tools/quartus_compare.py. Not the RTL gate: L4 fit assertions, SYNTH-PENDING re-fits and campaign rounds go through the vivado-fit skill.
---

# Quartus fit on the synthesis worker

> **This flow is shelved.** The F2 is the project's only target and Vivado is
> the physical gate (`rtl/CLAUDE.md`; the `vivado-fit` skill). Nothing
> requires a Quartus run, no Quartus result clears or creates a
> `SYNTH-PENDING` entry, and the recorded Cyclone V results are a frozen
> record. Follow this procedure only when the user asks for a Quartus or
> Cyclone V run. The text below is the procedure as it stood when the flow
> was the gate, and is not kept current.

The Cyclone V fit flow. Everything lives in
`rtl/synth/probes/`; the machine and its rules are
[`resources/quartus_synthesis_worker.md`](../../../resources/quartus_synthesis_worker.md),
and a multi-round campaign follows
[`resources/rtl_timing_closure_playbook.md`](../../../resources/rtl_timing_closure_playbook.md)
(§3 round loop, §4.1 census, §6 verdicts, §9 failure modes, §11 area).
This file is the operator procedure; those two are the authority behind it.

## Know this before you start

- **A result here is a Cyclone V datapoint, not a gate.** It clears no
  `SYNTH-PENDING` entry and says nothing about the F2; record it where the
  user asks for it, and do not carry ALM counts or slack across to Vivado
  numbers.
- **Tier 2 is submit-and-poll.** The worker is a laptop VM with no
  availability guarantee. Every submit script runs `probe_check_worker`
  first; if it prints `worker unavailable` (exit 2), log the run as
  `SYNTH-PENDING` and move on. Never block a session waiting for the VM.
- **Nothing submits red.** Tier 1 for the unit (lint on every `.f` that
  instantiates it, its TBs in both X modes, the `rtl_` ctest subset) passes
  before a fit is spent on it — playbook §3 step 5.
- **The fitter is not invariant under thread count.** Parallelism is chosen
  at launch from worker occupancy (8 / 4 / 2 by how many other flows hold a
  lock, `common/choose_parallel.sh`) and written as `parallel=N` on the
  first line of `run.log`. Any number that will be compared against another
  is pinned: `QUARTUS_PARALLEL=1` (or the prior round's N to reproduce a
  ledger number). Compare same tree, same N, same device — refit the
  baseline when the mainline has moved (playbook §3 step 2).
- **Quartus Lite strips LogicLock regions** (critical warning, then a plain
  fit) and rejects `OPTIMIZATION_MODE` presets; effort knobs and M10K/DSP
  location pins do work. A "floorplanned" round that ran on Lite was a
  plain fit — read the warnings before trusting the lever.
- **Memory limits stacking**, not CPU: unit probes peak ~1–2 GB, cluster and
  whole-SM fits 3–7 GB, on a 15 GB VM shared with Vivado. Three flows at most;
  never two in one job dir (the lock refuses it).

## Running an existing probe

1. **Preflight.** `rtl/synth/probes/worker_status.sh` — in-flight flows (job,
   tool, stage, `parallel=N`, last log line), finished flows with their
   `.flow.done` marker, and free memory. If a submit task of yours was
   stopped earlier, also run `ssh quartus-vm 'pgrep -af quartus_'`: a killed
   local holder releases the lock but leaves the fitter running (see
   failures, below).

2. **Submit as a LOCAL background task.** The submit script blocks for the
   whole flow by design — it holds the pty whose hangup reaps the remote
   flow — so the asynchrony belongs on this side:

   ```
   cd rtl/synth/probes && QUARTUS_PARALLEL=1 ./submit_alu_unit.sh      # run_in_background
   ```

   The Bash tool kills a call at ten minutes, and a killed holder orphans
   the fitter. Unit probes are fine as an ordinary background task; a
   whole-SM fit (`submit_sm_top.sh`, default timeout 8 h) runs detached:

   ```
   QUARTUS_PARALLEL=1 setsid nohup ./submit_sm_top.sh > <scratchpad>/sm-top.log 2>&1 < /dev/null &
   ```

   Optional first argument: the flow timeout in seconds (each script's
   default suits its size). **Variants go in their own job dir** so the
   baseline stays harvestable: a script's job override is the
   `<X>_JOB=${<X>_JOB:-rtl-<unit>}` line near its top (`ALU_JOB`, `SMEM_JOB`,
   `JOB` on `submit_sm_top.sh`, …); if the script has none, add it before
   running a variant. `submit_sm_top.sh` also takes `RTL_DIR` (fit another worktree),
   `SETUP_TCL` and `EXTRA_FILES`; elsewhere, run the worktree's own copy of
   the script, which ships that tree's sources.

3. **Poll.** `./worker_status.sh`, or `ssh quartus-vm 'tail -2 builds/<job>/run.log'`.
   The flow is setup → `quartus_map` (single-threaded by design) →
   `quartus_fit` → `quartus_sta` → a second STA pass for the path reports.
   `<rev>.fit.summary` appears long before the flow is done and is **not**
   evidence of completion; neither is a directory listing from a second ssh
   session. Completion is the submit task's `finished` line or a
   `.flow.done` on `worker_status.sh`.

4. **Harvest only after the flow returns.**

   ```
   ./harvest.sh rtl-alu-unit alu_unit alu_unit/expected.json
   ```

   It runs under the job's flow lock and is read-only on the worker. Refusals
   are the mechanism working — do not route around them: **3** flow still
   running, **74** no completion marker (killed, timed out, or lost its
   holder), **75** the flow failed, **76** report set incomplete or
   inconsistent. Reports land in `results/<job>/` (gitignored), the previous
   round moves to `prev-<stamp>/` (exactly one kept — copy an older one away
   if it still matters), and `common/parse_fit.py` checks the numbers against
   `expected.json`.

5. **Read, then report.** `fitter_status` is the hard gate; the rest is
   whatever the probe's `expected.json` pre-registered (`eq`/`le`/`ge`
   gates, `expect` prose). Then:

   ```
   python3 tools/quartus_compare.py summary results/<job>          # totals, worst slack, routing, A6 gap
   python3 tools/quartus_compare.py census  results/<job>          # timing: endpoint families (playbook §4.1)
   python3 tools/quartus_compare.py entity  results/<job> --sort alm --depth 3
   python3 tools/quartus_compare.py diff    results/<base> results/<job>
   ```

   Report the census before the headline: which families moved and by how
   much, not just the WNS. Name what the number means for the gate in
   `UNTESTED.md` and, for a wrapper, the `fpga_resource_budget.md` row
   (estimate → fit-confirmed). A campaign round also rewrites the
   `expected.json` paragraph in place with the harvested reading and adds a
   Test-Yield Log row (playbook §3 step 8).

## Adding a probe for another unit

Reuse, do not fork. Copy the closest `submit_<unit>.sh`:

1. Point the `rsync` list at the unit's sources **in compile order**
   (packages first), plus `<unit>/setup.tcl`, `common/clocks.sdc` and
   `common/report_paths.tcl`. Keep it identical to `rtl/synth_probe_<unit>.f`
   and lint that `.f` — a missing source kills the fit at synthesis.
2. Set `JOB` (prefix `rtl-`, with a `<X>_JOB` override), `REV` and a timeout
   sized to the unit. Source `submit_common.sh`, then call
   `probe_check_worker`, `probe_refuse_if_locked "$JOB"`, and
   `probe_launch "$JOB" "$REV" "$TIMEOUT"` (`--no-paths` only for probes that
   need no path reports). A non-standard flow body goes through
   `probe_launch_cmd`; keep it free of quotes, backticks and `$` except the
   `${PROBE_PAR}` token.
3. Write the probe top under `rtl/synth/probes/<unit>/` with the harness
   idiom the other probes use (parallel input re-rank, direct output capture
   rank), so the unit's I/O does not become the critical path.
4. Write `<unit>/expected.json` **before the run**: `fitter_status eq
   Successful`, the exact storage the design implies (`m10k`, `mlab`, `dsp` —
   a mismatch is behind-the-back inference, `rtl/CLAUDE.md` rule 2), the
   slack gate, and `expect` prose saying what a red result would mean.
5. Register it in `/resources/rtl_arch.md` like any added file.

## When a run fails

Read `results/<job>/run.log` (or `builds/<job>/run.log` on the worker) from
the bottom, then the stage's report. The worker doc's caveats and playbook
§9 cover the known traps. The ones that destroy rounds:

- **A stopped submit task is an in-flight flow.** `timeout` runs its child
  in its own process group, so killing the local holder releases the lock
  without reaping `quartus_fit` — and the next submission to that job dir
  would clear `db/` under it. `pgrep -af quartus_` on the worker before any
  re-submission; a flow that finished orphaned harvests only with
  `HARVEST_ALLOW_UNMARKED=1`, and only once `pgrep` shows nothing.
- **Never `pkill -f <job-name>`** — it matches your own shell. Kill by PID,
  and find an orphan's job with `readlink /proc/<pid>/cwd`.
- A fit killed by its own timeout during STA leaves a zero-length
  `sta.summary`; the harvest refuses it (74/76). Resubmit with a longer
  timeout.
- **Escalate rather than loop.** Two failed fix attempts, or a root cause
  still ambiguous, goes to the user with the evidence.

## Do not

- Harvest by hand (`rsync` of reports, deleting `db/` over ssh) to get
  around a refusal.
- Launch a flow with `ssh … nohup … &` on the worker — the pty-holding
  foreground form in `submit_common.sh` is what makes a dead holder reap it.
- Run `quartus_map` with parallel helpers, or `quartus_sh --flow compile`
  (it adds a bitstream nothing needs).
- Compare two harvests taken at different `parallel=N`, on different trees,
  or on different devices (`sm_top` fits the A9, not the A6), as if the
  delta were the lever's.
- Spend a fit on a bundle of levers — one lever per fit (playbook §3 step 3).
