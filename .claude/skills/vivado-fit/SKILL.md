---
name: vivado-fit
description: Run an RTL unit, the whole SM, soc_top or cl_core through Vivado on the synthesis worker VM (xcku5p, the RTL tree's per-change physical gate) — submit a fit/place/route job, poll it, harvest the reports, and check the numbers against the probe's expected.json. Also covers adding a Vivado probe for a unit that lacks one. Invoke for a Vivado or UltraScale fit, an L4 fit assertion, a static-timing run at the F2 clocks, a timing- or area-campaign round, a SYNTH-PENDING re-fit, or harvesting a fit that has finished.
---

# Vivado fit on the synthesis worker

The tier-2 physical gate of the RTL tree. Everything lives in
`rtl/synth/vivado/`; the machine and the tool are documented in
[`resources/vivado_synthesis_worker.md`](../../../resources/vivado_synthesis_worker.md),
which is the authority for anything this file does not answer.

## Know this before you start

- **This is the per-change physical gate** (`rtl/CLAUDE.md` rules 6–7). A
  harvested Vivado result clears or escalates a `SYNTH-PENDING` entry in
  `/UNTESTED.md`; nothing is physically true until a fit says so. The part is
  a stand-in for the F2's VU47P (same fabric generation and speed grade): it
  answers unit and composition questions. Placement across SLRs, the shell's
  floorplan slice and slice occupancy at the deployed SM count belong to the
  HDK build on the F2 host (the `f2-build` skill), which runs only when the
  user asks.
- **Gate runs are constrained at the F2 clocks:** 4.000 ns on `clk`
  (`common/clocks_shell.xdc`), plus 2.222 ns on `axi_clk` for a unit that
  spans the HBM-side domain (`common/clocks_f2.xdc`). The flow's default
  `common/clocks.xdc` is a 6.667 ns file; pass `VV_XDC` when the probe's
  submit script does not already select an F2 constraint (`soc_top` defaults
  to a 3.2 ns over-constraint), and say which period a quoted slack was
  measured at.
- **Nothing submits red.** Tier 1 for the unit (lint on every `.f` that
  instantiates it, its TBs in both X modes, the `rtl_` ctest subset) passes
  before a fit is spent on it.
- **Cyclone V numbers do not convert.** The shelved Quartus flow's results
  are a frozen record on a different fabric; never state or imply an ALM↔LUT
  ratio or carry its routing and timing verdicts over. Registers are the one
  row that should agree across tools.
- **The worker is a laptop VM with no availability guarantee.** If it is
  unreachable, say so, log the run as `SYNTH-PENDING` in `/UNTESTED.md` per
  `rtl/CLAUDE.md` tier 2, and move on. Never block a session waiting for it.
- **RAM, not CPU, is the constraint** — one Vivado invocation costs ~5 GB on a
  16 GB VM shared with Quartus fits. Admission control enforces it; a refusal
  (exit 9) is the system working, not a bug to route around.

## Running an existing probe

1. **Preflight.** `rtl/synth/vivado/worker_status.sh` — it shows both tools'
   in-flight flows, the completion markers, and free memory. If another
   large fit is running and memory is tight, wait rather than stacking.

2. **Submit as a LOCAL background task.** The submit script blocks for the whole
   flow by design (it holds the pty that owns the remote flow); the asynchrony
   belongs on this side, never on the worker's.

   ```
   cd rtl/synth/vivado && ./submit.sh alu_unit          # run_in_background
   ```

   **A job longer than ten minutes must be launched DETACHED.** The harness
   caps a Bash call at 10 min and kills it -- and a killed pty holder hangs up
   the remote session. Unit probes finish inside that; the whole SM does not:

   ```
   setsid nohup ./submit.sh sm_top > <scratchpad>/vv-sm-top.log 2>&1 < /dev/null &
   ```

   then watch `run.log` on the worker (a Monitor on
   `ssh quartus-vm 'tail -F builds/<job>/run.log'` filtered to `ERROR|Killed|
   completed|Number of Unrouted Nets|^status=`). **Pin threads low on a big
   job**: each synthesis thread is a ~4 GB helper process under Rosetta (2
   threads = three processes = 12 GB), and 8 threads on the SM OOM-killed the
   VM (worker doc rule V1). `VIVADO_THREADS=1` is the safe whole-SM setting,
   and `probes.tsv` sets it for `sm_top`, `soc_top` and `cl_core`.

   Useful environment overrides: `VV_PART` (default `xcku5p-ffvb676-2-e`),
   `VV_MODE` (`ooc` default / `top`), `VV_XDC` (a different constraint file —
   the whole-SM Fmax rounds use `sm_top/fmax.xdc`, 3.2 ns), `VV_PHYSOPT=1`
   (`phys_opt_design` post-place and post-route; off by default so earlier
   rounds stay comparable), `VIVADO_THREADS` (pins the thread count),
   `VV_JOB=vv-<name>` (one override for every probe) so a variant fits beside
   its baseline in a distinct job dir.

3. **Poll.** `./worker_status.sh`, or
   `ssh quartus-vm 'tail -3 builds/<job>/run.log'`. A Vivado job is ONE process
   running every stage, so its progress reads from the log, not from the process
   name. Expect ~10–15 s of Rosetta start-up before anything appears — that is
   not a hang.

4. **Harvest once the submit task reports the flow finished.**

   ```
   ./harvest.sh vv-alu-unit alu_unit alu_unit/expected.json
   ```

   The harvest is read-only on the worker and refuses a flow that is still
   running (exit 3), unmarked (74), failed (75) or incomplete (76). Do not
   work around a refusal — it is the mechanism that stops a harvest from
   destroying a round. Reports land in `results/<job>/` with the job's
   `provenance.txt` (commit, dirty flag, source hashes, constraint file) and a
   `summary.json`, with exactly one prior round kept under `prev-<stamp>/`. The
   harvest also upserts the job's row in the tracked `results_index.tsv`; it
   leaves the index alone for a dirty or missing provenance unless
   `VV_INDEX_ALLOW_DIRTY=1`. Commit that file with the result.

5. **Report what the numbers mean, not just what they are.** `impl_status` is
   the one hard gate. Quote `lut` / `ff` / `bram_tile` / `dsp` / `lut_mem`
   against the probe's row in `rtl/synth/vivado/README.md` (the reasons behind
   each number) and the previous harvested round of the same probe. If slack looks
   impossibly good, check that the XDC was actually read (`WNS 1e+30` and
   "Timing had been disabled during Placer" mean no clock was defined).

## Adding a probe for another unit

Reuse, do not fork. A Vivado probe is a source list, a top and one assertion
file; where a probe top already exists under `rtl/synth/probes/<unit>/` (the
shelved Quartus flow's directory, still the home of the shared probe tops),
read it from there.

1. Add a row to `rtl/synth/vivado/probes.tsv`: the probe name (also the rev
   and the probe directory), the top, the timeout, the thread count (`-` for
   by-occupancy), the constraint file (`-` for the 6.667 ns fallback), and the
   sources relative to `rtl/` **in compile order** (the unit's `.f`, or
   explicit files, packages first — `vv_stage` writes `sources.f` from that
   order). The job directory is `vv-<probe>` unless `VV_JOB` names another.
2. **Read an existing probe top from `rtl/synth/probes/<unit>/` — do not copy
   it.** The harness idiom (parallel input re-rank, direct output capture
   rank, shift-chain stimulus) is a physical-measurement idiom, not a vendor
   one. A unit with no probe top there either is the top itself (when its
   boundary is already functional faces only) or gets a new top written to
   the same idiom.
3. Write `<unit>/expected.json` **before the run**, pre-registering the gates
   as `{"checks": {<key>: {<op>: <value>}}, "note": "<at most 200 characters>"}`
   (`eq`/`le`/`ge`; `{}` for a key the reports must carry without a gate), and
   put the reasons in the probe's README row. At minimum: `impl_status eq Successful`, and the
   inference rules the unit's design implies (`bram_tile`, `uram`, `dsp`,
   `lut_mem`).
4. Pick the timeout from the unit's size. The ALU probe (~12K LUTs) uses
   7200 s.

**Every `rtl/prim/` wrapper carries its Xilinx steering attribute**
(`ram_style` / `use_dsp`), so units with wrappers map by intent -- the
whole SM does (`./submit.sh sm_top`, probe V2). Read the synthesis log's
`Block RAM: Final Mapping Report` / `Distributed RAM` / `DSP` tables for the
census, and grep it for `Synth 8-7186` ("attribute ... ignored, not inferred
as ram due to incorrect usage"): that is the signature of a storage shape
Vivado will silently build from flops.

## When a run fails

Read `results/<job>/<rev>.vivado.log` and `run.log` — in that order. The
failure-mode table in `resources/vivado_synthesis_worker.md` covers the ones
specific to this VM (rosettad AOT segfaults, the `~`-in-Tcl path rule, the
missing-XDC timing result, admission refusals). Two rules always hold:

- **Escalate rather than loop.** Two failed fix attempts, or a root cause still
  ambiguous, goes to the user with the evidence.
- **A stopped submit task is an in-flight flow.** `timeout` runs its child in
  its own process group, so killing the local holder releases the lock without
  reaping the tool. `pgrep -af vivado` on the worker before re-submitting to
  the same job dir.

## Do not

- Source `settings64.sh` or call the AMD binaries directly (rosettad AOT
  segfaults them) — always the `~/.local/bin` wrappers.
- Upgrade Vivado. 2025.2.1 is the last Linux-free release; 2026.1+ is
  Windows-only for the free tier and the upgrade is irreversible.
- Add a device family without the user. It needs an auth token only they can
  generate, and 10+ GB of download.
- Write a bitstream from a probe. Nothing here needs one and it costs emulated
  wall time.
