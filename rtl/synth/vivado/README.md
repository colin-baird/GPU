# Vivado probes (tier 2, Xilinx target, NOT a gate)

The Xilinx-target peer of `../probes/`. Same worker VM, same ssh alias, same
launch discipline; a different tool, a different device, and a different
standing.

**Read first:** [/resources/vivado_synthesis_worker.md](/resources/vivado_synthesis_worker.md)
(the machine, the tool, rules V1/V2) and `rtl/CLAUDE.md` rule 7 (what a result
here is worth). The operator procedure is the `vivado-fit` skill.

## What a job here answers

Quartus on the DE-10 Nano's Cyclone V A6 is the project's physical authority. A
Vivado run closes nothing and supersedes nothing. It answers two other
questions:

1. **Portability.** RTL that only one vendor's front end accepts has a vendor
   assumption in it. A second synthesizer reading the same sources finds that
   mechanically.
2. **Inference, second opinion.** "Did storage or arithmetic appear that the
   design never asked for" is the question rule 2 exists to police, and
   UltraRAM and SRL inference are classes Quartus cannot show us at all.

**Resource counts do not convert.** No ALM↔LUT ratio is stated anywhere in this
flow and none should be inferred. Register counts are the one row that should
agree across tools.

## Probes

| Probe | Top | Job dir | Assertion | Question |
|-------|-----|---------|-----------|----------|
| V1 (**ROUND 1 HARVESTED 2026-08-30 — every assertion passes; one finding, below**) | `synth_probe_alu_unit` (read from `../probes/alu_unit/`, unforked) | `vv-alu-unit` | `alu_unit/expected.json`: `impl_status == Successful` (the one hard gate), `bram_tile == 0`, `uram == 0`, `lut_mem == 0`, `dsp == 0`, `worst_setup_slack_ns >= 0`. **Measured: Successful, 0/0/0/0, +0.801 ns setup / +0.040 hold, 12,374 LUTs (all logic, 334 CARRY8) / 13,422 FFs, 4.5 min wall at 8 threads.** | THE FLOW'S REFERENCE JOB, chosen for what the unit does NOT contain: no `rtl/prim/` wrapper, no inferred RAM, no multiply, so it exercises the whole Vivado path without depending on the Xilinx primitive-mapping work a real port still owes. Then: what does the 32-lane datapath cost in CLB LUTs and registers, and does anything land in a BRAM, a DSP or an SRL that has no business there? `lut_mem` is the row to watch — the harness IS a shift chain and Vivado infers SRLs far more readily than Quartus infers MLABs. |

## Standing finding — vendor attributes do not carry

**`(* dont_merge *)` is a Quartus attribute and Vivado ignores it silently** —
no warning anywhere in the log. Round 1 measured the consequence: 13,422 FFs
against Quartus's 17,440 for the same sources, with `lut_mem == 0` ruling out
SRL absorption. Every rank whose flops share D inputs collapses — the probe
harness's parallel input re-rank (~3.5 K flops) and the ALU's own `LANE_REPL=4`
control bands (~400).

Two things follow, and they generalize past this probe:

- **Read a Vivado LUT number against the netlist it actually measured.** The
  fan-out banding the Quartus timing campaign adopted as levers is physically
  absent here, so the two mappings are not of quite the same design.
- **The remedy is RTL work, and it is unspent.** `(* dont_touch = "yes" *)`
  beside the existing attribute is honoured by Vivado and ignored by Quartus.
  Applying it touches sources shared with the Quartus flow and belongs to a
  port, not to this flow.

Expect the same class for every other vendor-specific attribute and pragma in
the tree — `keep`, `preserve`, `dont_replicate`, and the `rtl/prim/` wrappers'
inference templates most of all.

## Flow

```
./submit_alu_unit.sh                                  # run as a LOCAL background task
./worker_status.sh                                    # both tools, plus free RAM
ssh quartus-vm 'tail -3 builds/vv-alu-unit/run.log'   # poll
./harvest.sh vv-alu-unit alu_unit alu_unit/expected.json
```

Environment overrides: `VV_PART` (default `xcku5p-ffvb676-2-e`), `VV_MODE`
(`ooc` default — the `VIRTUAL_PIN` analogue — or `top`), `VV_XDC`,
`VIVADO_THREADS` (pins the thread count), `VV_HOST`, and a per-probe `*_JOB`
so a variant fits beside its baseline in a distinct job dir.

## Files

| File | Purpose |
|------|---------|
| `submit_common.sh` | the launcher: pty-holding ssh, per-job `flock`, staging (`sources.f` written from the given compile order), the `vv-` job-name rule. The Quartus launch discipline unchanged — see its header for what differs and why |
| `submit_<probe>.sh` | one per probe: the source list, the top, the job dir, the timeout |
| `harvest.sh` | pulls the artifact set under the job's lock with the completion marker checked, rotates one prior round aside, runs the assertion. Read-only on the worker |
| `common/build.tcl` | the flow itself — `setup.tcl` plus map/fit/sta plus the path reports collapsed into one Tcl script, because Vivado has no per-stage executables |
| `common/flow.sh` | the worker-side body: tool marker, admission, clear the prior round, run under `timeout`, write `.flow.done`. Runs inside the job's lock |
| `common/admit.sh` | rule V1: **admission control**, not a thread ladder — at most 2 Vivado flows and a free-RAM floor, then a thread count from occupancy. Can refuse (exit 9) |
| `common/harvest_remote.sh` | the harvest's worker-side half: verifies the flow completed, streams the artifact set as a tar |
| `common/parse_vivado.py` | reports → JSON → assertions, in `parse_fit.py`'s constraint vocabulary (`eq`/`le`/`ge`/`expect`) with Xilinx keys |
| `common/clocks.xdc` | the same 150 MHz constraint the Quartus flow's `clocks.sdc` carries, so both tools answer the same question |
| `worker_status.sh` | symlink to `../probes/worker_status.sh`, which shows both tools' flows and free memory |
| `results/` | harvested reports (gitignored), one dir per job, one prior round kept |

## Adding a probe

The `vivado-fit` skill has the procedure. The short version: copy a submit
script, list the unit's sources in compile order (packages first), **read the
probe top from `../probes/<unit>/` rather than copying it** (a fork drifts from
the Quartus probe it is meant to be comparable to), and pre-register an
`expected.json` before the run.

**Units containing an `rtl/prim/` wrapper need the Xilinx mapping first.** Every
wrapper's artifact 2 is a Quartus mapping today; a probe containing one measures
the absent port rather than the unit. Pure-logic units are what runs now.
