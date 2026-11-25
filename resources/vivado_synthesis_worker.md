# Vivado Synthesis Worker (the RTL tree's fit gate)

AMD Vivado on the remote worker VM, targeting Kintex UltraScale/UltraScale+
and driven from the devcontainer over the `quartus-vm` SSH alias. It is the
**per-change physical gate** for the RTL tree (`/rtl/CLAUDE.md` rule 7). This
document is the operator reference for it. Its body explains many rules by
comparison with the Quartus flow on the same machine, as a **delta from
[/resources/quartus_synthesis_worker.md](/resources/quartus_synthesis_worker.md)**.
That document is the reference for the machine itself: provisioning, mDNS availability and the
submit-and-poll posture apply unchanged. The Quartus flow it also describes is
shelved.

**Verified against the live install 2026-08-30.**

## What this is for, and what it is not

The project's target is the AWS F2's VU47P (`/resources/aws_f2_target.md`).
**A Vivado fit on this worker is the gate a change under `/rtl/` answers to**:
a probe's harvested result clears or escalates a `SYNTH-PENDING` entry, and
resource and timing verdicts are Vivado numbers at the F2 clocks (4.000 ns on
`clk`, 2.222 ns on `axi_clk`).

- **The part is a stand-in.** `xcku5p-ffvb676-2-e` is the same fabric
  generation and speed grade as the VU47P, on one die and without the shell.
  It answers "does this unit, SM or composition map, route and close". It
  cannot answer SLR placement, the shell's floorplan slice or slice occupancy
  at the deployed SM count: those are questions for the HDK build on the F2
  host (the `f2-build` skill), which runs only when the user asks.
- **Inference is the highest-value question a probe asks.** "Did anything
  land in a block RAM, a DSP, an UltraRAM or an SRL that has no business
  there" is what the wrapper discipline exists to police; each probe's
  `expected.json` gates the storage rows its design implies.
- **`impl_status == Successful` is the one hard assertion of every probe.**

**Cyclone V resource counts do not convert.** The shelved Quartus flow's
results are in ALMs: an ALM is a fractured 8-input adaptive cell; a CLB LUT is
a 6-input one. There is no honest ALM↔LUT ratio, and none is implied anywhere
in this flow. Registers are the one row that should agree, because flop count
is design-determined — a Vivado FF count well below the design's register
count means flops were absorbed (into SRLs) or trimmed, and the netlist being
measured is not the one intended.

**Vendor attributes do not carry, and the tool does not say so.** The first
run of the ALU probe (2026-08-30) measured 13,422 FFs against Quartus's 17,440
for the same sources, with zero LUTRAM/SRL: `(* dont_merge *)` is a Quartus
attribute, **Vivado ignores it silently — no warning anywhere in the log** — so
every rank whose flops share D inputs collapses. Here that was the probe
harness's parallel input re-rank (~3.5 K flops) and the ALU's own `LANE_REPL=4`
control bands (~400). The tree's answer (the whole-SM Fmax campaign,
`rtl/synth/vivado/README.md`) is `(* dont_touch = "yes" *)` beside every
`dont_merge` / `keep` — Vivado honours it, Quartus ignores it — with one rule
the campaign measured: **on a register it keeps the replica; on a net it keeps
only the net**, so an equivalent combinational replica still merges at
synthesis and is re-derived through a LUT1 chain (worse than no attribute),
and a band that must survive both tools is a band of flops. A `dont_touch`
register is also one `phys_opt_design` will not replicate on its own, which is
the intent on a designed replica bank. Expect the silent-ignore class for
every other vendor attribute — `preserve`, `dont_replicate`, `maxfan`, and
most of all the `rtl/prim/` wrappers' inference templates, which is why each
wrapper carries its Xilinx attribute beside the Quartus one.

## What is installed

- **Vivado ML Standard 2025.2.1** at `~/Xilinx/2025.2.1/Vivado`. No license
  file is needed.
- Device families installed: **Kintex UltraScale** and **Kintex UltraScale+**.
  104 parts across four devices: `xcku025`, `xcku035` (UltraScale),
  `xcku3p`, `xcku5p` (UltraScale+). All free-tier.
- **Default part: `xcku5p-ffvb676-2-e`** — the one with a verified end-to-end
  synth → opt → place → route → bitstream run (`~/builds/ku5p-smoke/`, kept as
  the known-good reference the way `~/builds/ssh-test/` is kept for Quartus).
  Other `xcku5p` packages and speed grades exist; query them with
  `get_parts xcku5p*` rather than guessing a part string. Override per job with
  `VV_PART=<part>`.
- **NOT installed:** Zynq UltraScale+ MPSoC, Artix, Spartan-7, Versal,
  Zynq-7000. Adding a family is expensive and needs the user — see
  § Adding a device family.

### Version constraint — do not upgrade

**Stay on 2025.2.1.** From 2026.1 AMD's tiered licensing makes the free BASIC
tier Windows-only; 2025.2.1 is the last release that is free on Linux with no
license file. Upgrading breaks the toolchain permanently. If a task implies a
newer Vivado, stop and raise it with the user.

## Launching the tools — the same wrapper rule, a different reason to obey it

Identical principle to Quartus: **never invoke the AMD binaries directly, and
never source the vendor environment script.** Parallels' `rosettad` AOT cache
segfaults on these x86-64 binaries; the wrappers force pure-JIT Rosetta.

Wrappers live in `~/.local/bin`, on the default PATH, beside the `quartus_*`
ones:

```
vivado  xsdb  hw_server  cs_server  updatemem  bootgen  program_ftdi
xvlog  xvhdl  xelab  xsim  xsc
```

Each wrapper does two things before exec'ing through `~/.local/bin/rosetta-noaot`:

1. Prepends `~/vivado_install/shim` to PATH — a fake `uname` that rewrites
   `aarch64` → `x86_64`, because AMD's shell scripts hard-fail on the real
   value.
2. Runs the binary via `rosetta-noaot`, which hides
   `/var/cache/prlrosettad/uds` in a private mount namespace so Rosetta falls
   back to JIT.

**Do not `source ~/Xilinx/2025.2.1/Vivado/settings64.sh`.** That puts the raw
binaries on PATH; direct binfmt execution goes through rosettad AOT and
segfaults. `~/.bashrc` exports `~/.local/bin` before the interactive-shell early
return, so `ssh quartus-vm vivado ...` works exactly as `ssh quartus-vm
quartus_sh ...` does.

**Start-up is slow under JIT Rosetta** — `vivado -version` costs ~10–15 s. That
is why `submit_common.sh`'s liveness check tests for the wrapper's presence
rather than running the tool: a broken wrapper fails in the flow with a log to
say so, and no submission should pay a quarter minute to learn the VM is up.
Do not read slow start-up as a hang.

## The build flow — one Tcl script, not per-stage executables

Vivado has no `quartus_map` / `quartus_fit` / `quartus_sta` equivalents. One
binary runs a Tcl script that calls every stage **in-process**, so the stage
split lives in the log rather than in the process list. Use **non-project
mode** (no `.xpr`): it is the analogue of the scripted Quartus flow and avoids
GUI project state.

`rtl/synth/vivado/common/build.tcl` is that script, and it is the flow —
`setup.tcl` plus `quartus_map && quartus_fit && quartus_sta && report_paths`
collapsed into one file:

```tcl
read_verilog -sv <sources.f, absolute paths>
read_xdc <job dir>/*.xdc
synth_design -top $top -part $part -mode out_of_context -flatten_hierarchy rebuilt
opt_design
place_design
[phys_opt_design]                                                     ;# VV_PHYSOPT=1 only
route_design
[phys_opt_design]                                                     ;# VV_PHYSOPT=1 only
write_checkpoint <rev>.routed.dcp                                     ;# stays on the worker
report_utilization / report_utilization -hierarchical / report_route_status
report_timing_summary -delay_type min_max
report_timing -setup -max_paths 300  -path_type full_clock_expanded   ;# where it fails
report_timing -setup -max_paths 5000 -nworst 1 -path_type summary     ;# the endpoint census
<rev>.metrics.txt from get_property SLACK                             ;# the gate numbers
```

`VV_PHYSOPT=1` on the submit adds `phys_opt_design` after placement and again
after routing — Vivado's placement-aware fan-out replication, register
re-placement and net re-routing on the failing paths. It is off by default so a
probe's numbers stay comparable with the rounds harvested before the knob
existed; the whole-SM Fmax rounds run with it on (`rtl/synth/vivado/README.md`
records what it bought). It is cycle-neutral by construction — nothing it does
changes the netlist's behaviour — and the knob rides the ssh environment into
`flow.sh` rather than the positional list, whose last argument (the thread
count) may legitimately be empty. The routed checkpoint is written on every
run so a later session can open the design and query a path family the fixed
report set does not carry (`open_checkpoint`, then `report_timing -from …`)
without re-running the flow; it is not harvested.

Five things about it are load-bearing:

- **`-mode out_of_context` is the analogue of Quartus `VIRTUAL_PIN`.** No I/O
  buffers are inserted, so a probe top's ports cost no pins, impose no
  `IOSTANDARD`/`PACKAGE_PIN` obligation, and leave their paths unconstrained
  and therefore out of WNS. It also removes the `NSTD-1` / `UCIO-1` DRC pair
  entirely, which is the failure a pinless design hits at `write_bitstream`.
  (For a real design with a real XDC, use `VV_MODE=top` and let those DRCs
  fail — that is what they are for. Downgrading them with
  `set_property SEVERITY {Warning}` is a smoke-test-only move.)
- **Nothing writes a bitstream.** No fit/STA probe needs one, and it costs
  emulated wall time — the same reason the Quartus flow prefers the staged
  chain over `quartus_sh --flow compile`.
- **There is no corner sweep.** Quartus's `report_paths.tcl` loops slow −40 °C
  and slow 100 °C because neither is reliably the worse. Vivado's timing engine
  analyses the slow and fast process corners together off the speed file, so
  `report_timing_summary -delay_type min_max` already spans both and one set of
  path reports is the whole picture.
- **Slack comes from the timing engine, not from a report.** `build.tcl` writes
  `<rev>.metrics.txt` from `get_property SLACK [get_timing_paths …]`. A gate
  turns on that number, and a report-layout change must not be able to move it
  silently. Resource counts have no Tcl-property form and are parsed from
  `report_utilization` by `common/parse_vivado.py`.
- **`metrics.txt` is written by the script's last statement**, so its presence
  is the proof that every stage ran — which is what the harvest checks in place
  of the Quartus set's fit-summary/STA-summary ordering rule (one process
  writes all of these, so that rule has no counterpart).

### Constraints

Vivado has no `.sdc`-by-convention pickup: constraints go in an **`.xdc`** that
must be read explicitly. The gate periods are the F2's: `common/clocks_shell.xdc`
and `common/clocks_f2.xdc`, below. `common/clocks.xdc`, the file a probe
falls back to when its `probes.tsv` row selects none, carries a 6.667 ns (150 MHz)
`create_clock` from the shelved Cyclone V target; a gate run on such a probe
passes `VV_XDC` explicitly.

**A two-clock probe needs no flow change — only a different XDC.** The F2
memory path crosses the SM/shell domain into the HBM ports' AXI domain, so its
units have two clock ports, and `build.tcl` already reads whatever `VV_XDC`
stages. `common/clocks_f2.xdc` is that file: two `create_clock`s at the
**deployment periods** — `clk` 4.000 ns (250 MHz, the shell's `clk_main_a0`)
and `axi_clk` 2.222 ns (450 MHz, the HBM pseudo-channel AXI3 ports) — plus one
`set_clock_groups -asynchronous` between them. Three things about it are worth
knowing before reading a result:

- **The asynchronous group is load-bearing, not tidying.** The two domains meet
  only through `common/fifo_async` Gray pointers and `common/sync_2ff` levels.
  Timed as synchronous, every pointer bit and synchronizer input becomes a
  cross-domain path with no defined phase relationship, and WNS fills with
  paths that are false by construction while the real intra-domain families
  sink out of sight.
- **`create_clock` matches ports by literal name, and a miss is silent.** The
  file assumes ports named `clk` and `axi_clk`; a top that names them anything
  else (`prim_ram_sdp_dc`'s `wr_clk`/`rd_clk`) needs its own XDC beside its
  probe directory, because an unclocked domain does not fail — it simply
  vanishes from WNS, the same trap as running with no XDC at all.
- **`metrics.txt` carries ONE clock and one slack.** `build.tcl` writes
  `clock=` from `get_clocks`' first entry and `worst_setup_slack_ns` from the
  worst path across *both* domains. Per-domain numbers come from the clock
  summary and intra-clock tables in `<rev>.timing.rpt`, and a report must name
  which constraint produced the number it quotes.

`common/clocks_shell.xdc` is the single-clock companion — `clk` at 4.000 ns
alone — for units that live entirely in the SM/shell domain.

**With no XDC there are no clocks**, and the reports come back meaningless —
WNS `1e+30`, and the placer prints `Timing had been disabled during Placer`.
That is a red flag, never a pass. If a run's slack looks impossibly good, check
that the XDC was read before quoting it.

### The path rule (bites every time)

**Vivado's Tcl does not expand `~`.** `write_bitstream ~/out/top.bit` fails with
"output directory does not exist". Use absolute paths everywhere in `.tcl`
files — sources, XDC and every output. `build.tcl` takes `[pwd]` (the job dir,
absolute) at load time and routes every read and every `-file` through it.

Outputs land wherever the script writes them: unlike Quartus there is no
`output_files/` convention and no surprise about where the artifact appears.

## Rule V1 — parallelism is ADMISSION CONTROL, not a thread ladder

**This is the biggest operational difference from Quartus, and it is a RAM
rule, not a CPU rule.**

Vivado's multithreading is safe on this VM. There is **no** analogue of the
`quartus_map` IPC/EINTR deadlock: `synth_design`'s helper-process launch works
under Rosetta unmodified, with no shim and no interposer, so unlike the Quartus
flow — where map stays single-threaded because Rosetta start-up costs more than
the helpers save — **every Vivado stage runs at the chosen thread count.** The
verified run used 7–8 processes/threads throughout, clean.

RAM is the constraint, and it is tighter than Quartus's:

| | Quartus | Vivado |
|---|---|---|
| scarce resource | CPU | **RAM** |
| a flow that cannot get resources | runs with fewer threads | **must not start** |
| per-invocation floor | ~1–2 GB unit probe, 3–7 GB whole-SM | **~5 GB minimum, before the design contributes anything** |
| concurrency limit | ≤ 3 flows | **≤ 2 Vivado flows, and never beside a multi-core `quartus_map`** |

A *trivial* 4-stage 8-bit pipeline on `xcku5p` peaked at **4.96 GB RSS**: that
is Vivado's baseline footprint for an UltraScale+ device, not the design's
cost. On a 16 GB VM that is also hosting Quartus fits, an over-committed launch
does not degrade — it OOM-kills something, and the something is as likely to be
a whole-SM Quartus fit four hours in as it is to be the new flow.

**And the ~5 GB is a PER-PROCESS figure, not a per-flow one.** `synth_design`
at N threads forks helper processes, and under Rosetta every helper is a full
x86 image with its own JIT state. The first whole-SM run (2026-08-30, 8
threads by occupancy) ran as **five `vivado` processes of 2.7–3.1 GB each —
15 GB of RSS on a 16 GB VM** — and the kernel OOM-killed it from inside
technology mapping (and, nine seconds earlier, a bystander desktop process on
the VM), while the flow's own `Memory (MB): peak` line still read 5.7 GB: that
line reports one process. The re-run at `VIVADO_THREADS=2` ran as **three**
processes of 3.7–4.5 GB (12 GB, 3.9 GB left at technology mapping) and
survived: the helper count is about min(threads, 4) and each costs ~4 GB. So
the thread count is a RAM decision: `admit.sh` caps its occupancy ladder at
**1 + (MemAvailable − floor) / 4 GB** threads (`VIVADO_MB_PER_THREAD`
overrides the estimate), which at 13.5 GB available is 2, not 8. A whole-SM
job should pin `VIVADO_THREADS=1` rather than trust an estimate on a VM it
shares; the wall-time cost of fewer threads is bounded, the OOM's is not.

So `rtl/synth/vivado/common/admit.sh`, which the launcher runs on the worker
from **inside the flow's own lock**, can **REFUSE** (exit 9) where Quartus's
`choose_parallel.sh` only ever chooses a smaller N:

- at most **2** Vivado flows at once, counted by the `.flow.tool` marker
  `flow.sh` writes into each job dir;
- a **free-memory floor** (`MemAvailable`, default 6144 MB, override with
  `VIVADO_RAM_FLOOR_MB`) — which is what catches the case the count cannot see:
  a big `quartus_fit` already holding several GB.

Only if both admit does it pick a thread count, from total flows in flight
across **both** tools (they share 8 vCPUs): 0 others → 8, 1 → 4, 2+ → 2,
then capped by free RAM at ~4 GB per thread beyond the first (above).
`VIVADO_THREADS=<n>` on the submit pins it. The value lands as the first line
of the job's `run.log` (`threads=N …`) and shows in `worker_status.sh`.

Check `free -g` (or run `worker_status.sh`, which prints it) before launching a
second build.

## Rule V2 — the launch discipline is Quartus rule 2, unchanged

pty-holding `ssh` + remote `timeout` under a per-job `flock`, never
`nohup … &`. Every hardening the Quartus launcher carries was bought with real
orphaned flows and destroyed rounds, and **none of them is Quartus-specific** —
they are properties of driving a long job on a laptop VM over ssh. The Vivado
launcher (`rtl/synth/vivado/submit.sh` over `submit_common.sh`) implements the same set:

- the holder `ssh` allocates a pty (`-tt`), so a dead local holder hangs up the
  remote session instead of orphaning the flow;
- the flow runs under `flock -n -E 73 builds/<job>/.flow.lock`, so a second
  submission against an in-flight job dir is refused (exit 3), never a silent
  same-dir collision; distinct job dirs run concurrently, subject to rule V1;
- the launcher owns **every** destructive step in the job dir and takes it
  inside the lock before the flow starts; the harvest is read-only on the
  worker;
- the flow's last act inside the lock writes `.flow.done`
  (`status=<exit> finished=<utc> rev=<rev>`), which the harvest requires with
  `status=0`;
- `run.log` is truncated only after the lock is acquired.

The one shape difference: **the Vivado flow body is a script**
(`common/flow.sh`, staged into the job dir and run as `sh flow.sh`) rather than
a command string interpolated into the `ssh` line. It needs admission control,
a marker file and a conditional exit inside the lock, and the Quartus
launcher's own header names shipping a script as the sanctioned escape hatch
for exactly that. A consequence worth knowing: none of the Quartus rules about
keeping backticks, quotes and dollar signs out of a flow body apply here.

The standing caveat carries over too: **a killed local holder does not reap a
running tool.** `timeout` runs its child in its own process group, so the
hangup reaches the `flock` shell — releasing the lock, writing no marker — and
not the tool. Treat a stopped submit task as an in-flight flow: check
`pgrep -af vivado` on the worker before re-submitting to the same job dir, and
read such a flow's result from `run.log`.

**Job names are `vv-*` by convention and the launcher enforces it.** Quartus and
Vivado jobs share one `~/builds/` tree on one VM; a name collision would put two
tools in one directory.

## Driving a job

```sh
cd rtl/synth/vivado
./submit.sh alu_unit            # run as a LOCAL background task; blocks by design
setsid nohup ./submit.sh sm_top > <scratchpad>/vv-sm-top.log 2>&1 < /dev/null &
                                # the whole SM: DETACHED (an hours-long holder outlives
                                # the harness's 10-min Bash cap only this way), 1 thread
./worker_status.sh              # or ../probes/worker_status.sh -- shows both tools
ssh quartus-vm 'tail -3 builds/vv-alu-unit/run.log'
./harvest.sh vv-alu-unit alu_unit alu_unit/expected.json
```

Each probe is a row of `rtl/synth/vivado/probes.tsv`: its top, default
timeout, thread count and XDC, and its sources. `VV_JOB=vv-<name>` gives a
variant its own job dir beside the baseline's.

The artifact set is `<rev>.metrics.txt`, `<rev>.util.rpt`,
`<rev>.util_hier.rpt`, `<rev>.route.rpt`, `<rev>.timing.rpt`,
`<rev>.paths_full.rpt`, `<rev>.paths_pairs.rpt`, `<rev>.vivado.log`, `run.log`,
`.flow.done` and `provenance.txt`, which the launcher writes at staging (the
commit of the sources' tree, `RTL_DIR`'s when it is set; `flow_commit` when
the checkout holding the flow scripts is at a different commit;
`dirty=0|1|unknown` for the staged files against their trees; the sources' and
the XDC's sha256; the staging time). Staging precedes the lock and admission,
so the harvest ships `provenance.txt` only when it is older than the round's
`run.log`: a newer one belongs to a later submission that was refused. It lands in
`rtl/synth/vivado/results/<job>/` (gitignored),
with the previous round set aside under `prev-<stamp>/` — exactly one prior
round is kept, because a re-fit reuses every file name and the round being
compared against is the one an in-place harvest would destroy.

`common/parse_vivado.py` then asserts the harvested numbers against the probe's
`expected.json`: `{"checks": {key: {op: value}}, "note": "..."}`, with the
Quartus flow's `eq` / `le` / `ge` operators, `{}` for a key the reports must
carry, and a note of at most 200 characters; the reasons behind the numbers
live in the probe registry of `rtl/synth/vivado/README.md`. The harvest also
writes `results/<job>/summary.json` (results, verdict, provenance) and upserts
the job's row in the tracked `rtl/synth/vivado/results_index.tsv`, which it
refuses for a dirty or missing provenance unless `VV_INDEX_ALLOW_DIRTY=1`;
the assertion's exit status is the same either way. The keys are Xilinx keys: `lut`, `lut_logic`, `lut_mem`, `ff`, `carry8`,
`bram_tile`, `bram36`, `bram18`, `uram`, `dsp`, `io`, plus
`worst_setup_slack_ns`, `worst_hold_slack_ns` and `impl_status`.

`impl_status` is the analogue of `fitter_status`: "Successful" only when the
router left zero unrouted nets and zero nets with routing errors. It is the one
hard gate — if it fails, no other number in the set means anything.

### Checking a build by hand

Exit code is meaningful (Vivado exits non-zero on Tcl errors) but is not
sufficient. On `run.log` / `<rev>.vivado.log`:

```sh
grep -nE "^ERROR|CRITICAL WARNING|Number of Failed Nets|Number of Unrouted Nets|write_bitstream completed" run.log
```

A good run shows `Number of Failed Nets = 0`, `Number of Unrouted Nets = 0`,
`Number of Node Overlaps = 0`, `DRC finished with 0 Errors`, and per-stage
summary lines of the form `N Infos, 0 Warnings, 0 Critical Warnings and
0 Errors`.

### Failure modes specific to this VM

| Symptom | Cause | Fix |
|---|---|---|
| Segfault immediately on launch | Binary run directly, not via the wrapper (rosettad AOT) | Use `~/.local/bin/vivado` |
| Flow dies in seconds, `.flow.done` `status=126`, `run.log` ends `.../unwrapped/lnx64.o/vivado: cannot execute binary file: Exec format error` (the liveness check still passes: it tests only for the wrappers) | The kernel has no x86-64 handler: `ls /proc/sys/fs/binfmt_misc/` shows no `RosettaLinux`. A restart of `systemd-binfmt.service` (an unattended upgrade of libc or systemd does one; measured 2026-11-24) clears the table and re-registers only the `binfmt.d` entries, and Parallels registers Rosetta through `binfmt-support` instead | `sudo update-binfmts --enable RosettaLinux` on the worker, then `vivado -version` to confirm. A VM reboot also restores it. The Quartus wrappers fail the same way for the same reason |
| `uname`-related "unsupported architecture" | Shim not on PATH | Use the wrapper; do not hand-roll the env |
| "output directory does not exist" | `~` in a Tcl path | Absolute paths |
| WNS `1e+30`; "Timing had been disabled during Placer" | No XDC read, so no clocks | Read an XDC; never quote that slack as a pass |
| `worst_setup_slack_ns` EMPTY in `metrics.txt`; the Intra Clock Table has pulse-width rows but no setup row | Usually NOT an error: the design contains no register-to-register path in any constrained domain. Measured on the `prim_ram_sdp_dc` probe (2026-08-31) — a bare storage wrapper whose write port drives LUTRAM with no capture flop, whose one read register's source edge crosses domains and is correctly excluded by the asynchronous group, and whose outputs end at unconstrained OOC ports | Check the clock summary before concluding anything. Clocks listed at their stated periods = the constraints were read and there is genuinely nothing to time; report the structural reason rather than a number. Absent clocks = the no-XDC row above |
| `NSTD-1` / `UCIO-1` errors at `write_bitstream` | No `IOSTANDARD`/`PACKAGE_PIN` | Add an XDC, or (smoke only) downgrade both to Warning |
| Build dies / VM unresponsive | RAM exhaustion from concurrency | Rule V1; serialize |
| `Killed` in `run.log`, `.flow.done` `status=137`, `journalctl -k` shows `Out of memory: Killed process … (vivado)` | Too many threads for the RAM: one ~3 GB helper process per thread under Rosetta | Re-run with `VIVADO_THREADS=1` or `2`; the 8-thread ladder is for unit probes |
| Local submit task exits 137 after exactly 10 min, flow keeps running or dies with it | The agent harness caps a foreground/background Bash call at 10 min and kills the pty-holding `ssh` | Launch hours-long jobs detached: `setsid nohup ./submit.sh <probe> > <log> 2>&1 < /dev/null &`, then watch the worker's `run.log` |
| Submission refused, exit 9 | Admission control: 2 Vivado flows already, or RAM below the floor | Wait, or `VIVADO_RAM_FLOOR_MB` if you know better |
| `run.log` frozen at a 4 KiB boundary mid-line, local submit ends with `flow.sh: echo: I/O error`, `.flow.done` exists but is EMPTY | The VM's root disk is full (measured 2026-08-30: 22 GB of `/var/log/syslog` from a desktop app's error loop, not from the flows) — every write in the flow fails, including the marker's | `df -h ~` before launching a long job; free space (`sudo truncate -s 0 /var/log/syslog`, `journalctl --vacuum-size=…`) and re-submit. An empty marker is NOT a completion: the harvest refuses it (`status=0` is required), and a poll must test the marker's content, not its existence |

## Simulation

`xvlog` / `xvhdl` (compile) → `xelab` (elaborate) → `xsim` (run) are wrapped in
`~/.local/bin` and work as the standalone Vivado simulator would on x86. There
is no Questa install here, so this is the vendor-simulator option if one is
ever wanted. **It is not part of the validation tiers**: Verilator remains the
correctness authority (`/rtl/CLAUDE.md`), and adding a vendor-simulator tier
would be a user decision, not a convenience.

## Adding a device family (only if asked — this is expensive)

Same shape as adding a Quartus device family; the pitfalls differ.

- **Use the INSTALLED xsetup, not the web installer:**
  `~/Xilinx/.xinstall/2025.2.1/xsetup -b Add -c <config>`. The webinst copy
  ignores the install registry in `Add` mode, plans a ~50 GB fresh install, and
  fails its disk check even when the add would fit. The installed copy diffs
  correctly (the Kintex US+ add was a 7.5 GB download, ~1 GB net).
- A ready-made config for Zynq UltraScale+ MPSoC sits at
  `~/.Xilinx/install_config_add_zynqmp.txt` (ZU7EV / ZCU104-106 are
  free-licensed; expect 10+ GB download). **The user deliberately deferred this
  install — confirm before running it.**
- Needs the same env as Vivado itself (shim PATH + `rosetta-noaot`) **plus**:
  ```
  JAVA_TOOL_OPTIONS="-XX:+UnlockDiagnosticVMOptions -XX:-UseAESIntrinsics -XX:-UseAES -XX:-UseGHASHIntrinsics -XX:-UseSHA"
  ```
  Without it the bundled x86 JVM downloads at 48 KB/s (Rosetta emulates x86 AES
  instructions pathologically slowly); with it, ~5 MB/s.
- Requires a fresh auth token, which **only the user can generate**
  (`xsetup -b AuthTokenGen`, AMD credentials, ~1 week validity, stored at
  `~/.Xilinx/wi_authentication_key`). Do not attempt to authenticate.
- xsetup prints "This is a fresh install." unconditionally — ignore it.
- Disk: the base install is 49 GB. Check `df -h ~` first — the root disk is
  125 GB and Quartus job state already occupies a large share of it.

## JTAG / hardware

`hw_server` and the FTDI tools are wrapped and `52-xilinx-*.rules` udev rules
are installed, but **there is no UltraScale+ board attached** to the worker:
the F2 is reached through AWS, not JTAG. Treat Vivado work here as fit and
timing only unless the user says a Xilinx board is connected.
