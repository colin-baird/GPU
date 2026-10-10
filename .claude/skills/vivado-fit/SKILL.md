---
name: vivado-fit
description: Run an RTL unit through the Vivado/Xilinx flow on the synthesis worker VM — submit a fit/place/route job, poll it, harvest the reports, and report the numbers against the probe's assertions. Also covers adding a new Vivado probe for a unit that does not have one. Invoke when the user asks for a Vivado run, a Xilinx/UltraScale fit, a second-toolchain check on some RTL, or a portability check of the tree against a non-Altera synthesizer.
---

# Vivado fit on the synthesis worker

The Xilinx-target peer of the Quartus probe flow. Everything lives in
`rtl/synth/vivado/`; the machine and the tool are documented in
[`resources/vivado_synthesis_worker.md`](../../../resources/vivado_synthesis_worker.md),
which is the authority for anything this file does not answer.

## Know this before you start

- **This is tier 2 and it is not a gate.** Quartus on the Cyclone V A6 is the
  RTL tree's single-SM physical authority (`rtl/CLAUDE.md` rule 7; the
  `quartus-fit` skill). F2 builds of the multi-SM package on the VU47P are a
  different flow on a different host (the `f2-build` skill). A Vivado result
  closes nothing, unblocks nothing, and never supersedes a Quartus number. What
  it answers is portability and mapping: does this RTL read and route under a
  second synthesizer, and did anything land in a BRAM/DSP/SRL that should not
  have.
- **Resource counts do not convert.** Never state or imply an ALM↔LUT ratio.
  Registers are the one row that should agree across tools.
- **The worker is a laptop VM with no availability guarantee.** If it is
  unreachable, say so, log the run as `SYNTH-PENDING` in `/UNTESTED.md` per
  `rtl/CLAUDE.md` tier 2, and move on. Never block a session waiting for it.
- **RAM, not CPU, is the constraint** — one Vivado invocation costs ~5 GB on a
  16 GB VM shared with Quartus fits. Admission control enforces it; a refusal
  (exit 9) is the system working, not a bug to route around.

## Running an existing probe

1. **Preflight.** `rtl/synth/vivado/worker_status.sh` — it shows both tools'
   in-flight flows, the completion markers, and free memory. If a Quartus
   whole-SM fit is running and memory is tight, wait rather than stacking.

2. **Submit as a LOCAL background task.** The submit script blocks for the whole
   flow by design (it holds the pty that owns the remote flow); the asynchrony
   belongs on this side, never on the worker's.

   ```
   cd rtl/synth/vivado && ./submit_alu_unit.sh          # run_in_background
   ```

   **A job longer than ten minutes must be launched DETACHED.** The harness
   caps a Bash call at 10 min and kills it -- and a killed pty holder hangs up
   the remote session. Unit probes finish inside that; the whole SM does not:

   ```
   VIVADO_THREADS=1 setsid nohup ./submit_sm_top.sh > <scratchpad>/vv-sm-top.log 2>&1 < /dev/null &
   ```

   then watch `run.log` on the worker (a Monitor on
   `ssh quartus-vm 'tail -F builds/<job>/run.log'` filtered to `ERROR|Killed|
   completed|Number of Unrouted Nets|^status=`). **Pin threads low on a big
   job**: each synthesis thread is a ~4 GB helper process under Rosetta (2
   threads = three processes = 12 GB), and 8 threads on the SM OOM-killed the
   VM (worker doc rule V1). `VIVADO_THREADS=1` is the safe whole-SM setting.

   Useful environment overrides: `VV_PART` (default `xcku5p-ffvb676-2-e`),
   `VV_MODE` (`ooc` default / `top`), `VV_XDC` (a different constraint file —
   the whole-SM Fmax rounds use `sm_top/fmax.xdc`, 3.2 ns), `VV_PHYSOPT=1`
   (`phys_opt_design` post-place and post-route; off by default so earlier
   rounds stay comparable), `VIVADO_THREADS` (pins the thread count),
   `ALU_JOB`-style job overrides so a variant fits beside its baseline in a
   distinct job dir.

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
   destroying a round. Reports land in `results/<job>/`, with exactly one prior
   round kept under `prev-<stamp>/`.

5. **Report what the numbers mean, not just what they are.** `impl_status` is
   the one hard gate. Quote `lut` / `ff` / `bram_tile` / `dsp` / `lut_mem`
   against the probe's `expected.json` prose, and name the Quartus reference
   numbers alongside without converting between them. If slack looks
   impossibly good, check that the XDC was actually read (`WNS 1e+30` and
   "Timing had been disabled during Placer" mean no clock was defined).

## Adding a probe for another unit

Reuse, do not fork. A Vivado probe is the Quartus probe's source list plus one
assertion file.

1. Copy `submit_alu_unit.sh`; point `RTL_DIR`-relative paths at the unit's
   sources **in compile order** (packages first — `vv_stage` writes `sources.f`
   from that order), set `JOB` (must start with `vv-`), `REV` and `TOP`.
2. **Read the probe top from `rtl/synth/probes/<unit>/` — do not copy it.** The
   harness idiom (parallel input re-rank, direct output capture rank,
   shift-chain stimulus) is a physical-measurement idiom, not a Quartus one; a
   forked copy will drift from the Quartus probe it is supposed to be
   comparable to.
3. Write `<unit>/expected.json` **before the run**, pre-registering what you
   expect and why, in the Quartus flow's vocabulary (`eq`/`le`/`ge` gates,
   `expect` prose). At minimum: `impl_status eq Successful`, and the
   inference rules the unit's design implies (`bram_tile`, `uram`, `dsp`,
   `lut_mem`).
4. Pick the timeout from the unit's size. The ALU probe (~11K ALM under
   Quartus) uses 7200 s.

**Every `rtl/prim/` wrapper carries its Xilinx attribute beside the Quartus
one** (`ram_style` / `use_dsp`), so units with wrappers map by intent -- the
whole SM does (`submit_sm_top.sh`, probe V2). Read the synthesis log's
`Block RAM: Final Mapping Report` / `Distributed RAM` / `DSP` tables for the
census, and grep it for `Synth 8-7186` ("attribute ... ignored, not inferred
as ram due to incorrect usage"): that is the signature of a storage shape
Vivado will silently build from flops.

## When a run fails

Read `results/<job>/<rev>.vivado.log` and `run.log` — in that order. The
failure-mode table in `resources/vivado_synthesis_worker.md` covers the ones
specific to this VM (rosettad AOT segfaults, the `~`-in-Tcl path rule, the
missing-XDC timing result, admission refusals). Two rules from the Quartus
flow carry over unchanged:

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
