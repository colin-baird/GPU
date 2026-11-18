# Trace Generation and Performance Counters

This document is the single reference for the simulator's observability surface:
how to turn tracing on, what the traces contain, how the performance counters
are laid out, and how the two pieces fit together. The authoritative source of
truth is always the code; cross-references are given throughout. Architectural
motivation lives in [`gpu_architectural_spec.md`](./gpu_architectural_spec.md);
this document is the operator- and tooling-facing manual.

There are four distinct observability channels:

1. **Human-readable text trace** — a one-line-per-cycle summary of pipeline
   state on `stderr`. Enabled by `--trace` / `--trace-text`.
2. **Structured Chrome/Perfetto trace** — a JSON file of tracks, slices, instant
   events, and counters suitable for GUI inspection and SQL queries. Enabled by
   `--trace-file=<path>`.
3. **Boundary-capture traces** — machine-oriented record files of a unit's
   cross-stage boundary events, for RTL replay and lockstep harnesses. Three
   independent streams exist, each with its own destination flag, its own
   `CONFIG` header, and its own time base: the TENSOR capture
   (`--tensor-boundary-trace=<path>`, §4.1–§4.5), the MEMORY capture
   (`--memory-boundary-trace=<path>`, §4.6), and the COPY capture
   (`--copy-boundary-trace=<path>`, §4.7). Enabling one never perturbs the
   others' output. The normative schema for all three is §4.
4. **Performance counters** — an aggregate end-of-run summary emitted as text or
   JSON. The `Stats` struct is always populated; `--json` switches the format.

The four channels are orthogonal. Any combination can be enabled on a single
run; they do not interfere with one another or with normal `stdout` reporting.

---

## 1. Command-Line Surface

All tracing flags are parsed by the runner. Source of truth:
[`runner/src/main.cpp`](../runner/src/main.cpp) and
[`runner/src/backends/perf_sim_backend.cpp`](../runner/src/backends/perf_sim_backend.cpp).

| Flag | Channel | Effect |
|------|---------|--------|
| `--trace` | text trace | Enables the per-cycle pipeline text trace on `stderr`. Boolean alias that routes through `SimConfig::apply_cli_overrides` and sets `SimConfig::trace_enabled = true`. Honoured by `perf_sim` (§2.3) and by the `rtl` backend (§2.4, a different line off the Verilated SM's observability ports); `rtl_soc` ignores it. |
| `--trace-text` | text trace | Alias for `--trace`. |
| `--trace-file=<path>` | structured trace | Writes a Chrome-format JSON trace to `<path>`. Consumed by `PerfSimBackend::run` into `TimingTraceOptions::output_path`, which the `TimingModel` constructor uses to instantiate a `ChromeTraceWriter`. |
| `--tensor-boundary-trace=<path>` | boundary capture | Writes the TENSOR boundary-capture record file to `<path>` (schema: §4). Consumed by `PerfSimBackend::run` into `TimingTraceOptions::tensor_boundary_path`, which the `TimingModel` constructor uses to instantiate a `TensorBoundaryTraceWriter` and back-point it into `TensorUnit`. Absent the flag no writer is constructed and the unit's hooks are null checks — behavior, counters, and cycle counts are bit-identical to an unflagged run. |
| `--memory-boundary-trace=<path>` | boundary capture | Writes the MEMORY boundary-capture record file to `<path>` (schema: §4.6). Consumed by `PerfSimBackend::run` into `TimingTraceOptions::memory_boundary_path`, which the `TimingModel` constructor uses to instantiate a `MemoryBoundaryTraceWriter` and back-point it into the `ExternalMemoryInterface`. Absent the flag no writer is constructed and every hook is a null check — behavior, counters, and cycle counts are bit-identical to an unflagged run. Independent of `--tensor-boundary-trace`: either, both, or neither. |
| `--copy-boundary-trace=<path>` | boundary capture | Writes the COPY boundary-capture record file to `<path>` (schema: §4.7). Consumed by `PerfSimBackend::run` into `TimingTraceOptions::copy_boundary_path`, which the `TimingModel` constructor uses to instantiate a `CopyBoundaryTraceWriter` and back-point it into the `CopyEngine`. Absent the flag no writer is constructed and every hook is a null check — behavior, counters, and cycle counts are bit-identical to an unflagged run. Independent of the other two boundary flags: any subset. |
| `--issue-boundary-trace=<path>` | boundary capture | Writes the ISSUE/WRITEBACK boundary-capture record file to `<path>` (schema: §4.8). Consumed by `PerfSimBackend::run` into `TimingTraceOptions::issue_boundary_path`, which the `TimingModel` constructor uses to instantiate an `IssueBoundaryTraceWriter` and back-point it into BOTH producers — `OperandCollector` (ISSUE records) and `WritebackArbiter` (WB / WB_STALL records). Absent the flag no writer is constructed and every hook is a null check — behavior, counters, and cycle counts are bit-identical to an unflagged run. Independent of the other three boundary flags: any subset. |
| `--json` | perf counters | Switches end-of-run stats from the human-readable text format to machine-parseable JSON (written to `stdout`). |
| `--max-cycles=<N>` | (lifecycle) | Bounds simulation; any partially written trace file is still finalized on shutdown. |
| `--rtl-mem-delay=<N>` | (rtl / rtl_soc only) | Calibration experiment knob: the FIXED-mode Avalon slave's delay (command acceptance to the first returned beat; channel 0's on `rtl_soc`) in place of the value derived from `external_memory_latency_cycles` by the whole-SM rule in `rtl/tb/mem_common/avalon_slave.h` (`sm_fixed_delay_for_sim_latency`, delay = L − 6). Must be ≥ 1. Not a `SimConfig` field: `perf_sim` rejects nothing and ignores it. |
| `--functional-only` | (lifecycle) | Skips the timing model entirely. Disables both the text trace and structured trace (neither is produced without a `TimingModel`). |
| `--tmemrd-hazard-fatal=<true\|false>` | perf counters | Whether a detected same-warp `TMEMRD` hazard (`tmemrd_hazard_violations`, §6.3 Tensor core) aborts the run with an immediate `std::runtime_error`, or is merely counted. Sets `SimConfig::tmemrd_hazard_fatal`; also settable as `"tmemrd_hazard_fatal": false` in a JSON config. **Default ON** — hardware has no *ordering* gate on `TMEMRD` (spec §4.3: the outstanding-tensor counter gates `TWAIT` only; `TMEMRD`'s one gate is the structural row-parity read-port gate, which confers no ordering), so a pending-row read is a kernel bug that would corrupt silently on RTL, and a development simulator fails loudly. Pass `=false` (or `=0`) only to measure a violating kernel instead of stopping at the first read; the counter always counts either way. |

### 1.0.1 Capture environment variables (workload benches)

The workload benches under `tests/` build their own `TimingModel`s rather than
going through the runner, so the boundary capture reaches them through the
environment instead of a flag. Source of truth:
[`tests/common/tensor_boundary_capture.h`](../tests/common/tensor_boundary_capture.h).

| Variable | Effect |
|----------|--------|
| `GPU_SIM_TENSOR_BOUNDARY_TRACE=<prefix>` | Enables the boundary capture for every launch of the bench, writing `<prefix>.<n>.trace` with `n` counting launches within the process from `0`. Unset or empty means no capture and no behavioral change. The per-launch suffix is mandatory rather than cosmetic: each launch gets a fresh `TimingModel` and therefore a fresh writer, so a shared path would leave only the last launch's dump. |
| `GPU_SIM_MEM_BOUNDARY_TRACE=<prefix>` | The same, for the MEMORY capture (§4.6): writes `<prefix>.<n>.trace` per launch. An independent switch — a run with only the tensor variable set produces byte-identical output to one taken before this hook existed. Source of truth: [`tests/common/memory_boundary_capture.h`](../tests/common/memory_boundary_capture.h). |
| `GPU_SIM_MEM_BOUNDARY_TRACE_LAUNCH=<n>` | Narrows the MEMORY capture to launch index `n`, with the same numbering semantics as the tensor selector. |
| `GPU_SIM_TENSOR_BOUNDARY_TRACE_LAUNCH=<n>` | Narrows the capture to launch index `n`. Numbering is unaffected by the selector, so the index a full capture reports is the index to pin. A bench that sweeps a verification matrix runs hundreds of launches; the selector keeps a capture fixture's output to the single launch its replay consumes. |
| `GPU_SIM_COPY_BOUNDARY_TRACE=<prefix>` | The same, for the COPY capture (§4.7): writes `<prefix>.<n>.trace` per launch. An independent switch, on the same terms as the MEMORY one. Source of truth: [`tests/common/copy_boundary_capture.h`](../tests/common/copy_boundary_capture.h). |
| `GPU_SIM_COPY_BOUNDARY_TRACE_LAUNCH=<n>` | Narrows the COPY capture to launch index `n`, with the same numbering semantics as the tensor selector. |
| `GPU_SIM_ISSUE_BOUNDARY_TRACE=<prefix>` | The same, for the ISSUE/WRITEBACK capture (§4.8): writes `<prefix>.<n>.trace` per launch. An independent switch, on the same terms as the others. Source of truth: [`tests/common/issue_boundary_capture.h`](../tests/common/issue_boundary_capture.h). |
| `GPU_SIM_ISSUE_BOUNDARY_TRACE_LAUNCH=<n>` | Narrows the ISSUE/WRITEBACK capture to launch index `n`, with the same numbering semantics as the tensor selector. |

The hooks are `apply_tensor_boundary_capture(TimingTraceOptions&)`,
`apply_memory_boundary_capture(TimingTraceOptions&)`,
`apply_copy_boundary_capture(TimingTraceOptions&)`, and
`apply_issue_boundary_capture(TimingTraceOptions&)`, all called once
per launch by `run_launch()`
([`tests/common/launch_sequencer.h`](../tests/common/launch_sequencer.h)) —
which covers every launch-sequencer bench, including the multi-launch GPT-2
chains — and directly by `matmul_shared_cc_bench`, which constructs its
`TimingModel` itself. `copy_engine_smoke_bench` likewise constructs its own
`TimingModel` and calls the COPY and ISSUE hooks; it is the reference
workload for the §4.7 and §4.8 goldens.

The text and structured channels are independent: you can pass both, one, or
neither. Example invocation producing all three outputs at once:

```sh
./build/runner/gpu_sim program.elf \
    --trace \
    --trace-file=/tmp/gpu_trace.json \
    --json > stats.json 2> text_trace.log
```

### 1.1 Exit codes

The runner returns a distinct process exit code per outcome so automation can
tell a panic from a hang from a bad invocation (spec §4.8.4 point 7). Defined
once as shared named constants in
[`runner/include/runner/exit_codes.h`](../runner/include/runner/exit_codes.h)
and used by both `main.cpp` and the perf_sim backend's functional and timing
paths:

| Code | Constant | Meaning |
|------|----------|---------|
| `0` | `runner_exit::CLEAN` | All warps retired; `STATUS.DONE`, no panic. |
| `2` | `runner_exit::PANIC` | Whole-SM panic (EBREAK / hardware fault). A `PANIC: warp= pc=0x… cause=0x…` line is printed to stderr by both backends; a drain-timeout appends `drain_timeout=1`. |
| `3` | `runner_exit::TIMEOUT` | `--max-cycles` exhausted with work still resident, or a hang. |
| `4` | `runner_exit::LOAD_CONFIG` | Program-image / config / lookup-table / `--data` load error, or a bad invocation. |

Value `1` is deliberately unused, so a stray uncaught-exception path stays
distinguishable from every deliberate outcome. Downstream `!= 0` checks
(`bench_compare.py`, `run_workload_benchmarks.sh`, `matmul_shape_sweep.py`)
remain valid — any non-zero code still means "failed".

---

## 2. Text Trace (`--trace` / `--trace-text`)

### 2.1 What it is

A compact one-line-per-cycle pipeline snapshot printed to `stderr`. Intended
for eyeballing short runs or grepping for specific cycles; not intended to be
programmatically parsed.

### 2.2 Wiring

- **Source:** [`TimingModel::trace_cycle()`](../sim/src/timing/timing_model.cpp) at the
  end of `tick()`. It runs only when `trace_enabled_` is true (set from
  `SimConfig::trace_enabled`, which the CLI alias `--trace` / `--trace-text`
  populates).
- **Output stream:** `std::cerr`.
- **Emission cadence:** once per non-panic `tick()`. During panic drain, the
  text trace is not emitted (the structured trace continues — see §3.8).

### 2.3 Line format

```
cycle=NNNNNN fetch=Wx issue=Wy opcoll=free|busy alu=rdy|bsy mul=rdy|bsy div=rdy|bsy tlk=rdy|bsy ldst=rdy|bsy wb=Wz:xR
```

Field semantics:

| Token | Meaning |
|-------|---------|
| `cycle=NNNNNN` | Current cycle counter (6-digit right-aligned). Monotonic from 1. |
| `fetch=Wx` / `fetch=--` | Warp id currently holding the fetch-stage output, or `--` when fetch is idle (backpressure or all warps ineligible). |
| `issue=Wy` / `issue=--` | Warp id whose instruction was issued by the scheduler this cycle, or `--` when no warp issued. |
| `opcoll=free\|busy` | Operand-collector occupancy (committed slot). With the uniform single-cycle gather this reads `free` at every committed boundary — the busy state is an intra-cycle transient only. |
| `alu`, `mul`, `div`, `tlk`, `ldst` | Per-unit readiness: `rdy` means the unit can accept a new instruction, `bsy` means it cannot. |
| `wb=Wz:xR` / `wb=--` | If the writeback arbiter committed a result this cycle, the producing warp id and destination register. `--` otherwise. |

The text trace is deliberately minimal. Anything finer-grained (stall reasons,
individual MSHR activity, leader-election lane drain, pipeline contents
per stage) belongs in the structured trace.

### 2.4 The `rtl` backend's line

`--backend=rtl --trace` prints the Verilated SM's peer of the line above,
from [`runner/src/backends/rtl_backend.cpp`](../runner/src/backends/rtl_backend.cpp)
(`trace_cycle()`), one line per cycle on `stderr` from the launch pulse
(cycle 1 is the pulse cycle; the host load sequence before it is not traced):

```
cycle=NNNNNN issue=Wx[,Wy] dispatch=Wz:<unit>[:xR]:pc=0xPPPP wb=Ww:xR avl=R|W|-
```

| Token | Meaning |
|-------|---------|
| `issue=Wx` / `issue=--` | The warps whose instruction-buffer head popped this cycle (`sm_top.hd_pop`) — the RTL's issue event. |
| `dispatch=Wz:<unit>[:xR]:pc=0x…` / `dispatch=--` | The dispatch face (`dp_valid_q` / `dp_bundle_q`): warp, execution unit (`alu`, `mul`, `div`, `ldst`, `sfu`, `sys`, `tensor`, `copy`), destination register when the bundle has one, and the instruction's PC. |
| `wb=Ww:xR` / `wb=--` | The writeback arbiter's committed entry this cycle (`cmt_valid_q` / `cmt_warp_q` / `cmt_dest_q`), the same event the perf_sim line's `wb=` reports. |
| `avl=R` / `avl=W` / `avl=-` | The Avalon port's command this cycle (spec §5.6.1): a read command (`avl_read`) or one beat of a write burst (`avl_write`) standing at the port, `-` when idle. Four consecutive `W` cycles are one write burst; the gaps between bursts are the transport's record cadence, which is how the RTL's store-path cadence is read against the perf_sim `MEM_WR_REQ` stream. |

The two lines are read together to compare one instruction's issue-to-writeback
latency across the machines — which is how the whole-SM memory calibration in
`avalon_slave.h` was measured. There is no fetch, operand-collector or unit-busy
column: `sm_top` publishes no such face, and the harness observes rather than
probes. A traced run ends on the same cycle as an untraced one.

---

## 3. Structured Chrome/Perfetto Trace (`--trace-file=<path>`)

### 3.1 What it is

A JSON trace in the [Chrome Trace Event Format](https://docs.google.com/document/d/1CvAClvFfyA5R-PhYUmn5OOQtYMH4h6I0nSsKchNAySU)
that opens in Perfetto and the legacy `chrome://tracing` viewer. It carries
three categories of events:

- **Complete events** (`ph:"X"`): coalesced duration slices for warp states and
  hardware-block occupancy.
- **Instant events** (`ph:"i"`): zero-duration markers for discrete pipeline
  actions (issue, writeback, cache miss allocation, etc.).
- **Counter events** (`ph:"C"`): per-cycle numeric samples for hardware
  occupancy and memory-system depth metrics.

Time is measured in **cycles**; there is no attempt to map to wall time. One
tick of the timing model produces one unit of trace time.

### 3.2 Wiring

- **Options struct:** `TimingTraceOptions { std::string output_path; }` in
  [`timing_trace.h`](../sim/include/gpu_sim/timing/timing_trace.h). Deliberately
  separate from `SimConfig` so trace-file emission remains a backend/CLI concern
  rather than a simulator-library concern.
- **Writer:** `ChromeTraceWriter` in the same header; a dependency-free JSON
  emitter supporting process/thread metadata, complete events, instant events,
  and counters.
- **Lifetime:** The `TimingModel` constructor instantiates the writer when
  `trace_options.output_path` is non-empty. `TimingModel::~TimingModel` calls
  `finalize_trace()`, which flushes every still-open slice at `cycle + 1` and
  closes the JSON array. The writer's destructor also finalizes defensively in
  case of exceptions.
- **Per-cycle path:** `TimingModel::tick()` calls `record_cycle_trace(...)`.
  **With a structured trace active** it builds a `CycleTraceSnapshot` via
  `build_cycle_snapshot()` and then calls `emit_cycle_events()` to update
  slices, emit instant events, and write counters.
- **Snapshot without a trace:** with no structured trace configured,
  `record_cycle_trace()` only arms a pending flag; the snapshot is built lazily
  on the first `TimingModel::current_cycle_snapshot()` query after a tick. No
  timing state changes between the end of a tick and the next tick's seed
  phase (and `cycle_` is bumped at the top of `tick()`), so the deferred
  payload is identical to the eagerly-recorded one — consumers (the benches'
  timeout dumps, the Catch2 warp-state assertions) see no difference, and
  before the first tick the optional is still empty. Building it
  unconditionally cost ~13% of simulator wall time on runs that never queried
  it. `sim/tests/test_cycle_snapshot.cpp` pins the eager/lazy equivalence
  field-by-field.

### 3.3 Track layout (processes, threads, and PIDs/TIDs)

The writer registers three synthetic processes. The numeric PIDs and TIDs are
internal identifiers; the names are what Perfetto displays.

| Process (PID) | Thread (TID) | Display name | Purpose |
|---------------|--------------|--------------|---------|
| Warp States (100) | `w + 1` for each resident warp | `Warp <n>` | One track per resident warp showing coalesced state slices. Sort index equals the warp id. |
| Hardware Blocks (200) | 1 | Operand Collector | Busy/idle slices of the operand collector. |
| Hardware Blocks (200) | 2 | ALU | ALU activity slices. |
| Hardware Blocks (200) | 3 | Multiply | Pipelined multiplier occupancy slices. |
| Hardware Blocks (200) | 4 | Divide | Iterative divider activity slices. |
| Hardware Blocks (200) | 5 | SFU | SFU activity slices (raw TLOOKUP + PWL functions). |
| Hardware Blocks (200) | 6 | LD/ST | Address-generation activity slices. |
| Hardware Blocks (200) | 7 | Coalescer | Leader-election lane drain; `lanes_remaining=<n>` slices. |
| Hardware Blocks (200) | 8 | Cache | MSHR / write-buffer / pending-fill aggregate slice. |
| Hardware Blocks (200) | 9 | Writeback | Writeback arbiter activity. |
| Hardware Blocks (200) | 10 | Panic | Panic drain state. |
| Hardware Blocks (200) | 11 | Shared Memory | `SharedMemoryUnit` activity slices (per-warp scratchpad access, bank-conflict drain). |
| Hardware Blocks (200) | 12 | Copy Engine | `CopyEngine` activity slices (command-FIFO depth, resident line buffers, pending rows, write-port ownership). |
| Counters (300) | 1 | Timing Counters | Host track for all per-cycle counter samples (§3.6). |

### 3.4 Warp state track

Each warp track shows coalesced slices labeled with a `WarpTraceState`. States
are exhaustively enumerated in
[`timing_trace.h`](../sim/include/gpu_sim/timing/timing_trace.h):

| `WarpTraceState` | Meaning |
|------------------|---------|
| `FETCH` | Warp owns the committed fetch output this cycle. |
| `DECODE_PENDING` | Decode is holding a staged instruction for this warp — in its rank (decoded, pushed at the end of this cycle) or in its pending slot (a push the full buffer refused, retried until it lands). |
| `OPERAND_COLLECT` | Warp is resident in the operand collector. |
| `EXECUTE_ALU` | An ALU instruction for this warp occupies one of the ALU pipeline's registered stages (EX1, EX2 or EX3 — spec §4.6's 4-stage ALU). |
| `EXECUTE_MUL` | This warp has one or more entries in the multiplier pipeline snapshot. |
| `EXECUTE_DIV` | Warp is the resident of the iterative divide unit. |
| `EXECUTE_SFU` | Warp is the resident of the SFU unit (raw TLOOKUP or PWL function). |
| `ADDR_GEN` | Warp is in the LD/ST address-generation stage. |
| `LDST_FIFO` | Warp has an entry in the LD/ST output FIFO. |
| `COALESCING` | Warp holds the coalescing unit's SENIOR entry slot — the one that owns the cache's client face and is issuing that entry's line requests (spec §5.2). A warp whose entry has been pulled into the junior slot and is waiting for the seat is not reported here. |
| `MEMORY_WAIT` | Warp has one or more live MSHR entries waiting on external memory. |
| `WRITEBACK_WAIT` | Warp has a result parked in an execution unit's result buffer, or a gather buffer is full and waiting on the arbiter. |
| `AT_REST` | Warp is active but not owning any pipeline resource — see `WarpRestReason`. |
| `AT_BARRIER` | Warp has issued a `BARRIER` and is parked awaiting release (every resident warp must arrive). Distinct from `AT_REST` so the barrier-wait span — whose width is the arrival skew — is visible directly on the timeline. |
| `AT_GBARRIER` | Warp has issued a `GBARRIER` and is parked awaiting the machine-level grid release (spec §4.9.1). Distinct from `AT_BARRIER` because the wait spans the whole launch: the SM becomes *ready* once every resident warp has arrived and its pipeline has drained, and stays parked until every SM in the grid is ready. The span's width is therefore the arrival skew **plus** the wait on the slowest SM. |
| `PANIC_DRAIN` | Simulation is draining after a panic. Every fault registers at **issue** inside the functional model (EBREAK's r31 cause, or a divergence fault 0x3–0x6 — a partial-mask uniform-only op, a non-uniform JALR, or an uninstrumented/overflowing divergent branch) and the timing run observes it via `FunctionalModel::is_panicked()` at the top of the next tick (spec §4.8). |
| `RETIRED` | Warp has deactivated (ECALL or explicit termination). |

When a warp is `AT_REST` its slice name is the `WarpRestReason` instead of the
literal string `at_rest`, so rest-cause is visible at a glance in the GUI:

| `WarpRestReason` | Set when |
|------------------|----------|
| `NONE` | Default; means "no explicit reason" (warp is resting but backend made no diagnosis). |
| `WAIT_FRONTEND` | Instruction buffer was empty, or the scheduler reported `BUFFER_EMPTY`. |
| `WAIT_BRANCH_SHADOW` | Scheduler reported `BRANCH_SHADOW` (a branch/JAL/JALR is in flight). |
| `WAIT_SCOREBOARD` | Scheduler reported `SCOREBOARD` (source register still pending writeback). |
| `WAIT_UNIT_ALU` / `WAIT_UNIT_MULTIPLY` / `WAIT_UNIT_DIVIDE` / `WAIT_UNIT_SFU` / `WAIT_UNIT_LDST` | Scheduler reported the corresponding `UNIT_BUSY_*`. |
| `WAIT_LSU_OUTSTANDING` | Scheduler reported `LSU_OUTSTANDING` — a **global** load or store held at issue because its warp already has `gather_entries` (default 4) memory entries outstanding in the LSU (spec §4.3's per-warp LSU-outstanding gate; §5.2.1's entry set is the budget). Distinct from `WAIT_UNIT_LDST`: nothing is busy, the *warp's own* memory parallelism budget is spent. The op waits in its warp's instruction buffer rather than at the shared addr-FIFO head, so it blocks only its own warp. Counted in `scheduler_lsu_outstanding_stall_cycles`. |
| `WAIT_TENSOR_FIFO_FULL` | Scheduler reported `UNIT_BUSY_TENSOR` — a `TMMA`/`TMEMLD`/`TMEMZ` could not issue because the tensor orchestrator's FIFO (default depth 128; `tensor_fifo_depth`) is full by the scheduler's in-flight occupancy accounting (`tensor_issued_total_` minus committed FIFO pushes; §4.3). Counted in `tensor_fifo_full_stall_cycles`. |
| `WAIT_COPY_FIFO_FULL` | Scheduler reported `UNIT_BUSY_COPY` — a `CPASYNC` could not issue because the copy engine's command FIFO (default depth 16; `copy_fifo_depth`) is full by the scheduler's in-flight occupancy accounting (`copy_issued_total_` minus committed FIFO pushes; §4.3). The exact clone of the tensor gate above. Counted in `copy_fifo_full_stall_cycles`. |
| `WAIT_TWAIT` | Scheduler reported `AT_TWAIT` — a `TWAIT imm` warp is held because its own outstanding-tensor counter is still `> imm` (`imm` is the unsigned 12-bit wait threshold; `imm = 0` is a full drain). Consumed at issue like `BARRIER` once the counter falls to `≤ imm`. Counted in `twait_stall_cycles`. |
| `WAIT_CPWAIT` | Scheduler reported `AT_CPWAIT` — a `CPWAIT imm` warp is held because its own outstanding-**copy** counter is still `> imm` (`imm` is the unsigned 12-bit wait threshold; `imm = 0` is a full drain, meaning "every descriptor this warp enqueued has landed in the scratchpad"). Consumed at issue like `TWAIT` once the counter falls to `<= imm`. Counted in `cpwait_stall_cycles`. |
| `WAIT_ROUND_ROBIN` | Scheduler reported `READY_NOT_SELECTED` — warp was eligible but lost the round-robin arbitration. |
| `WAIT_L1_MSHR` | The cache reported `CacheStallReason::MSHR_FULL` while this warp was in the coalescer. |
| `WAIT_L1_WRITE_BUFFER` | Cache reported `WRITE_BUFFER_FULL` — §5.3.2's record ledger had no free slot for a scatter, so the store (or the store-secondary drain) waits in place at its grant rather than being refused at the client face. **The read-ordering screen no longer contributes here:** it is not a command stall at all — it sits in the transport and holds a queued read, never the command that allocated it — so `CacheStallReason` has no `READ_SCREENED` member. Screened reads are quantified by `read_screen_hold_cycles` alone. |
| `WAIT_L1_LINE_PORT` | Cache reported `CacheStallReason::PORT_BUSY` — the client face will not take a command this cycle. **Two independent causes share this reason.** (1) The shared lane↔line network (spec §5.3.1 *Port model*) is still serving an earlier extraction or compose, holding it for that crossing's own `N ∈ [4, 16]` beats under the default phased quarter walk (4–7 under the `dynamic` scheme, a flat 4 under the unconditional anchor). (2) The controller's **one-command-in-flight client face** (spec §5.3.3) is still resolving an accepted attempt, or is inside its cadence hold — the 6-cycle client / 10-cycle store command cadence. Cause (2) is **width-independent**, so unlike the pre-realignment reading this state IS reachable at the degenerate one-beat `line_port_beat_lanes = 32` anchor: the network is never busy there at a cycle boundary, but the client face still is. Rendered as the slice name `wait_l1_line_port`; quantified by `line_port_wait_cmd_cycles`. |
| `WAIT_MEMORY_RESPONSE` | Warp is in `MEMORY_WAIT` (see above); set automatically on MSHR-populated slices. |
| `WAIT_WRITEBACK` | Warp is in `WRITEBACK_WAIT` (result parked, arbiter has not yet consumed). |
| `WAIT_BARRIER` | Scheduler reported `AT_BARRIER` — warp has arrived at a `BARRIER` and is parked until every resident warp arrives. Rendered as the slice name `wait_barrier`; the warp's timeline state is `AT_BARRIER`. |
| `WAIT_GBARRIER` | Scheduler reported `AT_GBARRIER` — warp has arrived at a `GBARRIER` and is parked until the machine releases every ready SM together (spec §4.9.1). The scheduler never clears this plane itself. Rendered as the slice name `wait_gbarrier`; the warp's timeline state is `AT_GBARRIER`. Counted in `warp_stall_gbarrier[w]`. |
| `WAIT_TMEM_PORT` | Scheduler reported `TMEM_PORT_PARITY` — a `TMEMRD` candidate was held out of issue for one cycle because the `TMMA` accumulate read active at its **execute** cycle (issue + 2) targets the same **row-parity** TMEM slice (spec §4.3, §7.1). A structural **port** gate, not a wait on a counter: nothing is busy, one memory read port is claimed for one cycle. Rendered as the slice name `wait_tmem_port`. Counted in `tmemrd_parity_gate_cycles`. **Read the counter, not the trace, to quantify this** — see the caveat below. |
| `WAIT_SMEM_STORE_DRAIN` | Scheduler reported `SMEM_STORE_DRAIN` — a `TMMA`/`TMEMLD` was held out of issue by the §5.7 shared-store RAW gate: a shared op this stage issued has not completed at the `SharedMemoryUnit`, or the unit's store path is not quiescent, so the candidate's staging `SHST`s may not have reached the banks yet (`TMEMZ`/`TMEMRD` are never gated). SM-global: it waits on every warp's shared traffic. Rendered as the slice name `wait_smem_store_drain`. Counted in `smem_store_drain_stall_cycles`; the same trace caveat as `WAIT_TMEM_PORT` applies. |

**Caveat — scheduler-diagnostic rest reasons are best-effort on the timeline;
the `Stats` counter is the reliable observable.** `build_cycle_snapshot()`
classifies a warp by *explicit pipeline ownership first* and only falls back to
the committed `SchedulerIssueOutcome` when the warp owns nothing later in the
pipe. A warp whose `TMEMRD` was parity-gated this cycle very often still has an
older instruction in operand collect, execute, or writeback-wait — and that
ownership **overwrites** the scheduler diagnostic, so the slice renders as
`EXECUTE_ALU`/`WRITEBACK_WAIT`/etc. rather than `AT_REST` + `wait_tmem_port`.
This is generic to every scheduler-diagnosed rest reason (`WAIT_TWAIT` and the
FIFO-full reasons share it), but it bites hardest here, because the parity gate
is a **single-cycle** hold on a warp that is by construction mid-epilog and
therefore busy elsewhere. Treat `tmemrd_parity_gate_cycles` (§6.3) as the
measurement and `wait_tmem_port` on the timeline as a secondary, lossy
illustration of *where* it happened.

**Warp divergence adds no new `WarpTraceState`/`WarpRestReason` (spec §2.6,
Phase 5 — evaluated and deliberately left unchanged).** A diverged warp is
never idle: at every cycle it is actively running one of its two paths
through the ordinary pipeline states above (`FETCH`/`EXECUTE_ALU`/etc, now
additionally decorated with `active_lane_count`/`div_outcome`, §3.4/3.7) —
the parked group is architectural state sitting on the reconvergence stack,
not a warp-level rest condition, so there is nothing analogous to
`WAIT_BARRIER` to add. The one point where a diverged warp genuinely blocks —
a `JOIN` whose outcome is unresolved — is already covered by the existing
`WAIT_BRANCH_SHADOW` machinery: the scheduler treats `JOIN` as
shadow-setting exactly like a branch (it may redirect via `JOIN_SWITCH`), so
the warp is ineligible to issue further until the ALU resolves it, and that
wait already renders as `WAIT_BRANCH_SHADOW` with no divergence-specific
reason needed. Divergence observability is therefore delivered entirely
through counters (§6.3) and per-instruction trace args (§3.4, §3.7), not
through new timeline states.

#### Slice args (warp tracks)

Every warp slice carries a JSON `args` object with:

- `cycle` (uint) — snapshot cycle.
- `state` (string) — `to_string(WarpTraceState)`.
- `rest_reason` (string, optional) — emitted iff `rest_reason != NONE`.
- `pc`, `raw_instruction`, `dest_reg` (uint) — instruction identifying fields.
- `target_unit` (string) — one of `alu`, `multiply`, `divide`, `sfu`,
  `ldst`, `system`, `tensor`, `copy`, `none`. (`copy` is the asynchronous
  global→SMEM copy engine, the `CPASYNC` target, spec §4.6.2. `CPSHAPE`
  reports `alu` and `CPWAIT` reports `system` — only `CPASYNC` is
  dispatched to the engine.)
- `branch_target` (uint, optional) — only when `branch_taken`.
- `first_memory_address`, `coalesced_memory` (optional pair) — only when the
  instruction has a memory address; `coalesced_memory` is true iff all ACTIVE
  lanes (spec §2.6) share a cache line — computed from `unique_line_count()`
  seeded with the instruction's `active_mask`, so a fully-converged instruction
  is the pre-divergence all-32-lanes check.
- `active_lane_count` (uint, optional), `div_outcome` (string, optional) —
  warp-divergence observability (spec §2.6). `active_lane_count` is a popcount
  of the instruction's `active_mask`, emitted only when
  `WarpTraceSnapshot::has_active_mask` is true — i.e. only at the specific
  pipeline states listed in the table below, which are exactly the ones with
  direct access to a `TraceEvent`/`WritebackEntry` active mask:
  `OPERAND_COLLECT`, `EXECUTE_ALU`, `ADDR_GEN`, `LDST_FIFO`, `COALESCING`, and
  `WRITEBACK_WAIT` (all four fixed-latency units plus the load gather buffer,
  whose mask is `expected_mask`). `EXECUTE_MUL` (the multiply pipeline
  snapshot is fully flattened, no mask field) and `MEMORY_WAIT` (the MSHR's
  `lane_mask` is a different fill-wait concept, not the architectural active
  mask) are NOT wired and never carry this arg, rather than reporting a
  misleadingly "full" mask. `div_outcome` (one of `uniform_branch`,
  `diverge_push`, `join_switch`, `join_merge`, `join_nop`, or omitted for
  `none`) is populated only at `OPERAND_COLLECT` and `EXECUTE_ALU` — the two
  states that carry a full `TraceEvent` for a control op — and only when it is
  not `none`. On a fully-uniform binary every emitted `active_lane_count` is
  32 and `div_outcome` never appears.

#### Slice coalescing

Adjacent cycles with the same `(state, rest_reason, pc, raw_instruction, target_unit, dest_reg, branch_taken, branch_target, has_memory_address, first_memory_address, coalesced_memory)` key collapse into one complete event. The key function is
`make_warp_key` in `timing_model.cpp`; it deliberately does NOT include
`active_lane_count`/`div_outcome` — `pc`/`raw_instruction` already change
whenever the underlying instruction changes, so no additional discriminator
is needed to split slices correctly. A change in any key field flushes the
prior slice and starts a new one at the current cycle. This keeps trace size
proportional to state transitions, not cycle count.

### 3.5 Hardware-block tracks

Slices on the hardware tracks describe per-block occupancy. Each has a track-specific
`key` schema (used for coalescing) and a small args payload:

| Track | Slice name | Args |
|-------|-----------|------|
| Operand Collector | `busy` while occupied, empty otherwise | `cycle`, `warp` |
| ALU | `busy` when an entry is pending or a result is parked | `cycle`, `warp`, `cycles_remaining`, `writeback_warp` (if result parked) |
| Multiply | `busy` when any pipeline slot is occupied | `cycle`, `occupancy`, `writeback_warp` (if result parked) |
| Divide | `busy` | `cycle`, `warp`, `cycles_remaining`, `writeback_warp` |
| SFU | `busy` | `cycle`, `warp`, `cycles_remaining`, `writeback_warp` |
| LD/ST | `busy` when address-gen has a pending entry | `cycle`, `warp`, `cycles_remaining` |
| Coalescer | `lanes_remaining=<n>` — lanes of the active warp not yet serviced | `cycle`, `warp`, `residual_mask` (uint, bitmask of unserviced lanes), `lanes_remaining` (uint, popcount of the mask), `stall_reason` (optional: `mshr_full`, `write_buffer_full`, or `line_port_busy`) |
| Cache | `active` whenever any MSHR or write-buffer entry exists or a fill is pending | `cycle`, `active_mshrs`, `secondary_mshrs`, `pinned_lines`, `write_buffer_depth`, `pending_fill_mshr` (optional) |
| Writeback | `commit` if arbiter committed, `pending` if ≥1 source ready but not committed, empty otherwise | `cycle`, `warp`, `dest_reg` (on commit) or `cycle`, `ready_sources` (on pending) |
| Panic | `panic_drain` while active | `cycle`, `panic_warp`, `step` |
| Shared Memory | `busy` while a SHLD/SHST access is in flight in the `SharedMemoryUnit` | `cycle`, `warp` (optional, active warp), `cycles_remaining` (BRAM-latency + service-count countdown, §5.7), `shared_fifo_depth` (current `shared_mem_fifo_` size) |
| Copy Engine | `busy` while the `CopyEngine`'s command FIFO holds work or a line buffer is held | `cycle`, `fifo_depth` (committed command-FIFO size), `inflight_lines` (**resident** line buffers — claimed at their read's issue, released when their row is written, ≤ `copy_engine_max_inflight`), `pending_rows` (started-but-unwritten descriptor rows), `write_port_owned` (bool — the engine holds the scratchpad write-port grant, §5.7) |

Empty hardware slices (key = `""`) flush the currently open slice and produce
no new one — this is how the tracks become dashed/empty in Perfetto.

### 3.6 Counter tracks

Every counter below is emitted **once per cycle** on the `Timing Counters`
thread of the `Counters` process. Values come directly from the
`CycleTraceSnapshot` built after commit. The counter keys map one-to-one with
Perfetto counter tracks named after the keys.

| Counter | Value | Source field |
|---------|-------|--------------|
| `active_warps` | count of warps with `active == true` | `CycleTraceSnapshot::active_warps` |
| `opcoll_busy` | 1 if operand collector busy, else 0. Reads the committed `busy_` slot; with the uniform single-cycle gather an accepted op drains the same cycle, so this is **0 at every committed boundary** (the busy transient is intra-cycle only). | `opcoll_busy` |
| `alu_busy` | 1/0 | `alu_busy` |
| `mul_occupancy` | 0..`multiply_pipeline_stages` | `mul_pipeline_occupancy` |
| `div_busy` | 1/0 | `div_busy` |
| `sfu_busy` | 1/0 | `sfu_busy` |
| `ldst_busy` | 1/0 | `ldst_busy` |
| `ldst_fifo_depth` | current FIFO size | `ldst_fifo_depth` |
| `active_mshrs` | live MSHR entries | `active_mshrs` |
| `secondary_mshrs` | secondary (merged) entries | `secondary_mshrs` |
| `pinned_lines` | number of cache lines pinned by dependent chains | `pinned_lines` |
| `write_buffer_depth` | write-buffer occupancy | `write_buffer_depth` |

No per-warp "active lanes" counter track exists (spec §2.6, Phase 5). It was
considered and deliberately not built: every counter above shares one thread
(`kCounterPid, tid=1`) on the `Timing Counters` track — `ChromeTraceWriter`
identifies a Perfetto counter track by `(pid, tid, name)`, so a genuinely
per-warp counter series would need a distinct `tid` per warp (its own
`write_thread_metadata` call, mirroring the warp-state-track pattern in §3.3)
— new infrastructure this phase intentionally did not add. Per-warp
active-lane fidelity is instead delivered without any new track: every warp
slice's `active_lane_count` arg (§3.4) and every `issue` instant event's
`active_lane_count` arg (§3.7) already carry it, visible on hover/click in
Perfetto and queryable from `slice.args`/`args` in the trace-event JSON.

### 3.7 Instant events

Instant events are `ph:"i"` markers with `s:"t"` (thread scope). They mark
discrete pipeline actions. All carry a base args payload of
`(cycle, warp, pc, raw_instruction, target_unit, dest_reg)` except where noted.

| Event | Track | When emitted | Extra args |
|-------|-------|--------------|------------|
| `issue` | Warp track of issuing warp | Every cycle the scheduler committed an issue output | `active_lane_count` (popcount of the issued instruction's active mask); `div_outcome` (omitted when `none`) — spec §2.6. `IssueOutput` always carries the functional model's `TraceEvent`, so unlike the warp-track slices (§3.4), this event carries both args for EVERY issued instruction regardless of target unit — the single universal per-instruction site for divergence observability. |
| `branch_redirect` | Warp track of branching warp | When the operand-collector output corresponds to a branch that mispredicted (a plain predicted-vs-actual-target check; this pre-existing firing condition is NOT divergence-aware, so it does not fire for every `DIVERGE_PUSH`/`JOIN_SWITCH` — see `branch_flushes` in §6.3 for the complete count) | `branch_target` |
| `writeback` | Warp track of writing warp | Every cycle the writeback arbiter committed a result | — |
| `panic_trigger` | Panic hardware track | Once, the cycle panic was triggered — `TimingModel::tick()` observing a functional-model fault via `is_panicked()` (EBREAK registered at issue with its r31 cause, or a divergence fault 0x3–0x6; spec §4.8) | `cycle`, `panic_warp`, `panic_pc` |
| `cache_miss_alloc` | Cache hardware track | When an access allocated an MSHR. It marks the ALLOCATION, not the tag verdict: a **resident** access that chains behind a live same-line chain (§5.4, counted in `resident_chained_accesses` and in `cache_hits`) fires this event too, with `merged_secondary` set | `line_addr`, `is_store`, `merged_secondary` |
| `memory_response_complete` | Cache hardware track | When an MSHR fill completed | `line_addr`, `is_store`, `chain_length_at_fill`, `deferred` — `deferred` marks **pin**-deferrals only (§3.7 `line_pin_stall`); a fill held because the lane↔line network was busy emits no event for the waiting cycles and is quantified by `line_port_wait_fill_cycles` (§6.3) instead |
| `secondary_drain` | Cache hardware track | When a secondary MSHR retired (one chain step) | `line_addr`, `is_store` |
| `line_pin_stall` | Cache hardware track | When a miss is deferred because the target set is pinned by a different line | `warp_id`, `requested_line_addr`, `pinned_line_addr`, `is_store` |

### 3.8 Lifecycle and panic behavior

- `record_cycle_trace()` runs on every `tick()` path, including the panic-drain
  path. The panic trigger cycle fires once; subsequent panic-drain cycles keep
  emitting warp and hardware slices (warps show `PANIC_DRAIN`).
- `finalize_trace()` runs from `run()` and from the destructor. It flushes each
  still-open warp and hardware slice at `cycle + 1` (so the final slice has
  non-zero duration) and then closes the JSON trace array.
- A run that aborts via `--max-cycles` still produces a valid, consumable
  trace file because `finalize_trace()` always runs.
- `--functional-only` bypasses the `TimingModel` entirely, so no trace file is
  produced regardless of `--trace-file`.

### 3.9 File format details

- Root JSON object: `{"traceEvents":[ ... ]}` with one event per element.
- Events are written in emission order; no sort step.
- Strings are JSON-escaped (`\\`, `\"`, `\n`, `\r`, `\t`).
- Booleans render as `true`/`false`; all other numerics render unquoted via
  `operator<<`.
- Trace emission is self-contained — no external JSON library, no schema file.

---

## 4. Boundary-Capture Traces

Three independent capture streams, one per instrumented cross-stage boundary.
§4.1–§4.5 specify the TENSOR capture (`--tensor-boundary-trace=<path>`);
§4.6 specifies the MEMORY capture (`--memory-boundary-trace=<path>`); §4.7
specifies the COPY capture (`--copy-boundary-trace=<path>`). They
share the file-format conventions of §4.3 (line-oriented text, positional
space-separated fields, no nondeterministic content) and nothing else: each
carries its own `CONFIG` geometry, its own record kinds, and its own time
base. A separate stream per boundary — rather than more record kinds in one
file — is deliberate: the tensor replay fixtures are pinned files read by a
strict parser, so a new record kind appearing in them would break every
existing replay.

### 4.1 What it is (TENSOR)

A deterministic, line-oriented text record of every cross-stage boundary event
at the tensor orchestrator (`TensorUnit`), written for machine consumption by
RTL replay and lockstep harnesses rather than for human reading. It is the
capture half of the "timing from trace, values from oracle" split: the timing
model moves no operand bytes, so every record below is a control/timing record
and a replay harness supplies data from the functional oracles.

The boundaries captured are exactly the `TensorUnit` rows of
[`timing_discipline.md`](./timing_discipline.md): row 7 (the opcoll→unit
dispatch pull, observed at the orchestrator's accept), row 21a (the SMEM
ownership handshake), row 22 (the backward completion decrement), row 16 (the
global writeback-stall freeze), and the array→TMEM write edge.

**The instrumentation is observation-only.** The writer holds no `Reg`/`Wire`,
sits on no modelled edge, and no timing decision reads it — the same standing
as `TmemHazardTracker`. Records are *staged* during `TensorUnit::evaluate()`
and flushed by `TensorUnit::commit()` only past the writeback-stall gate, which
makes the capture **stall-idempotent**: a frozen cycle drops its staged records
(its identical re-evaluation re-stages them) and contributes exactly one
`STALL` record instead.

### 4.2 Wiring

- **Flag → options.** `PerfSimBackend::run` parses `--tensor-boundary-trace=`
  into `TimingTraceOptions::tensor_boundary_path`
  (`sim/include/gpu_sim/timing/timing_trace.h`), the peer of `output_path`.
  Both live outside `SimConfig` because trace destinations are a backend/CLI
  concern, not a machine parameter.
- **Options → writer.** The `TimingModel` constructor instantiates a
  `TensorBoundaryTraceWriter`
  (`sim/include/gpu_sim/timing/tensor_boundary_trace.h`) when
  `TimingTraceOptions::tensor_boundary_enabled()` and back-points it into
  `TensorUnit` via `set_boundary_trace()`. With the flag absent the pointer
  stays null and every hook is a single null test.
- **Producer.** `TensorUnit` is the sole producer. Each record stream is hooked
  at the one point where its event is a wire-level fact over committed state;
  see the per-record table in §4.4.
- **Capture entry points.** `--tensor-boundary-trace=<path>` on the runner;
  `GPU_SIM_TENSOR_BOUNDARY_TRACE` / `..._LAUNCH` in the environment for the
  workload benches (§1.0.1).
- **Consumers.** The RTL workload trace replays in
  [`rtl/tb/replay/`](../rtl/tb/replay/) — ladder rung L2 of `rtl/CLAUDE.md`.
  See §4.5 for what a replay derives from these records and what it does not.

### 4.3 File format

UTF-8 text, one record per line, LF-terminated. Fields are space-separated and
positional; numeric fields are decimal integers, enum fields are symbolic
lowercase/uppercase tokens as listed below, and boolean fields are `0`/`1`.
The file contains no timestamps, hostnames, paths, or any other nondeterministic
content — two runs of the same program produce byte-identical files, and the
parallelism of the surrounding test/benchmark harness cannot perturb them.

Two header lines precede all records:

```
# tensor-boundary-trace v1
CONFIG array_dim=<n> mac_pipeline_depth=<n> rmw_pipeline_depth=<n> tensor_fifo_depth=<n> shared_mem_banks=<n> num_warps=<n>
ANCHOR real=<r> logical=<l>
```

`CONFIG` echoes the machine geometry a replay harness needs to size its DUT.
The replay parser additionally accepts an **optional trailing token**
`array_in_stage=<n>` (default 1 when absent — the array's beat-bus input-stage
depth); a trailing token with any other key is a parse error, so the field can
be added to the emitter without a schema version bump.
`ANCHOR` pins the logical↔real correspondence at instrumentation start (the
first evaluated cycle).

**Time bases.** Every record's cycle field is a **`TensorUnit` logical cycle**
— the unit's own clock, which freezes with the unit on a writeback stall —
**except `STALL`, which carries a real timing-model cycle**. The `STALL` stream
*is* the logical→real map: one record per frozen real cycle, so real time is
recovered from logical time by counting the intervening `STALL` records.

**Ordering.** Records appear in chronological order of the cycle that produced
them. Within one cycle the stream order is fixed: `STALL`, `OP_ACCEPT`,
`SMEM_EVENT`, `TMEM_WRITE`, `TMEM_OVW`, `COMPLETION`; within one stream,
emission order, which is itself deterministic because every producing hook
iterates fixed-order structures only. A cycle either froze (one `STALL`, no
logical records) or committed (logical records, no `STALL`), so the two time
bases never appear against the same cycle. Each stream's own cycle field is
nondecreasing over the file; across streams, compare only within a time base.

### 4.4 Record schema

| Record | Fields | Emitted when |
|--------|--------|--------------|
| `OP_ACCEPT` | `<cycle> <type> <warp> <effective_row> <tmma_hi> <a_base> <b_base>` | The orchestrator FIFO push commits — the row-7 dispatch pull at the orchestrator's accept (`TensorUnit::accept()`). |
| `SMEM_EVENT` | `<cycle> <kind> <fill_read> <tmemld_burst> <base>` | The row-21a ownership handshake (`TensorUnit::step_smem_grant()`, recorded by `capture_smem_handshake()`) and read-port activity inside a held grant — a per-cycle `compute_fill_read()` query for staging-fill reads; a `TMEMLD` burst emits one `read` per burst cycle (`schedule_next()` for its first cycle, a scheduled-entry query in `capture_smem_reads()` for the rest — one record at 32 banks, two at the 16-bank default, each one bank row further along). |
| `TMEM_WRITE` | `<cycle> <row> <half> <last>` | One record per `TMMA` accumulate write **presented** at the TMEM write port (RMW-pipe exit). |
| `TMEM_OVW` | `<cycle> <row>` | The single overwrite write a `TMEMLD`/`TMEMZ` presents. |
| `COMPLETION` | `<cycle> <warp> <type>` | The row-22 backward per-warp counter decrement fires. |
| `STALL` | `<real_cycle>` | The unit was frozen by the global writeback stall (row 16) for that real cycle — the same cycle the issue-boundary stream's `WB_STALL` marks (§4.8), since both name the FROZEN cycle rather than the arbitration cycle that raised the equation. |

**`type`** ∈ `TMMA`, `TMEMLD`, `TMEMZ`.

**`OP_ACCEPT` field applicability.** Fields an op type does not carry are
emitted as `0`, so a record reflects only what the orchestrator actually
latches:

| `type` | `effective_row` | `tmma_hi` | `a_base` | `b_base` |
|--------|-----------------|-----------|----------|----------|
| `TMMA` | first accumulate row | half select | activation SMEM base | weight SMEM base |
| `TMEMLD` | destination row | `0` | SMEM burst base | `0` |
| `TMEMZ` | destination row | `0` | `0` | `0` |

`effective_row` is the **issue-time-resolved** row `(tmem_base[warp] + imm12) &
0xFFF` (spec §2.2), not the raw immediate — it is the row the FIFO entry's TMEM
writes actually target, and an RTL translation of the FIFO record must carry
the resolved value.

**`SMEM_EVENT` kinds.** `kind` ∈ `grant_request`, `acquire`, `release`, `read`.

| `kind` | Meaning | `fill_read` / `tmemld_burst` / `base` |
|--------|---------|----------------------------------------|
| `grant_request` | The streamer's ownership request is asserted this cycle (level signal — one record per asserted cycle). | all `0` |
| `acquire` | The grant is staged this cycle (the same edge that drives the combinational acquire wire). | all `0` |
| `release` | The grant is dropped this cycle. | all `0` |
| `read` | One cycle of scratchpad read-port activity inside the grant — one operand-staging fill read, or a `TMEMLD`'s burst. | exactly one of `fill_read`/`tmemld_burst` is `1`; `base` is that cycle's bank-row-aligned read address |

**`fill_read` sub-stream.** An operand staging fill presents **one aligned
bank-row read per cycle** on consecutive cycles **from the cycle after the fill
is decided** (spec §4.6.1's decide/act split — the decide cycle claims a slot
and latches the descriptor but drives no address, so it carries a
`grant_request` record and no `read`), and the
order is pinned by spec §4.6.1: the **B (weight) tile's** bank rows first,
ascending from `floor(b_base / row_bytes) × row_bytes` (`row_bytes =
shared_mem_banks × 4`), then the **A (activation) tile's**, ascending from
`floor(a_base / row_bytes) × row_bytes`. Each phase runs for as many rows as
that tile spans — always exactly 2 at the default geometry, because the
§4.6.1 operand rule pins every base to a bank row (an unaligned tile would
span 3, and is a fatal fault, not a longer fill). **Both phases run on every
fill** — the staging buffer holds no residency state, so a `TMMA` whose
activation base repeats the previous one's emits the same four reads as any
other. `base` is the aligned bank-row address, not the operand base. Fills never overlap each other (the next
fill is decided no earlier than the previous fill's last read cycle, so its own
first read is strictly after it) and a fill may not be decided until a pending
`TMEMLD`'s burst cycle has passed, so **at most one `read`
record exists per cycle** across both sub-streams.

**`TMEM_WRITE` derivation.** A `TMMA`'s presented writes occupy the `array_dim`
consecutive cycles ending at its completion cycle `C`, i.e. `[C - array_dim + 1,
C]`; the write at cycle `t` targets `effective_row + (t - (C - array_dim + 1))`,
carries `half = tmma_hi`, and sets `last = 1` at `t == C`. This is the write
side of the same window `TensorUnit::accumulate_read_parity()` derives the read
side of. Back-to-back `TMMA`s start `array_dim` apart, so their windows abut
without overlapping and at most one `TMEM_WRITE` exists per cycle. `row` is
**not** re-wrapped — the 12-bit wrap was applied once at issue (spec §7.1).

**`TMEM_OVW`/`COMPLETION` alignment.** By the uniform completion rule (spec
§4.6.1: completion fires the cycle the op's final TMEM write is presented), a
`TMEMLD`/`TMEMZ`'s `TMEM_OVW` and its `COMPLETION` carry the same cycle, and a
`TMMA`'s `last=1` `TMEM_WRITE` carries the same cycle as its `COMPLETION`.

A move's `COMPLETION` is its `S+2` write presentation, **not** the `S+1` chain
point the next op's start is bound by (spec §4.6.1) — the capture records the
completion event, and the chain point is not a record of its own. The visible
consequence, and the sanity check for a replay: a run of consecutive `TMEMZ`s
emits `COMPLETION` records on **adjacent** cycles, because each executes one
cycle after its predecessor while every write trails by the same two.

### 4.5 What a replay derives from the capture

The consumers of this schema are the RTL workload trace replays in
[`rtl/tb/replay/`](../rtl/tb/replay/), which drive captured stimulus into the
shipped RTL units and compare every output at every clock edge. What they read
out of the records is the contract this schema has to keep stable; anything
listed here that a schema change would break is a breaking change.

**Op identity.** Ops start in FIFO order and completions serialize through the
FIFO head (spec §4.6.1), so the *N*th `OP_ACCEPT` is the *N*th `COMPLETION`.
That pairing is the only handle a replay has on which operand bases belong to
which schedule; it is checked (type and warp must agree), not assumed. An
`OP_ACCEPT` with no `COMPLETION` is an op still in flight when the capture
ended and is dropped — its schedule is unobservable.

**Timing, entirely from CONFIG plus a completion cycle.** No geometry constant
is hardcoded. From a `TMMA`'s completion cycle `C`:

| Quantity | Derivation |
|----------|------------|
| weight-stream start `S` | `C − (array_dim + 2·array_dim + mac_pipeline_depth + rmw_pipeline_depth)` |
| weight beats | `[S, S + array_dim − 1]` |
| activation beats | `[S + 1, S + array_dim]` |
| array output-row commits | each `TMEM_WRITE` cycle minus `rmw_pipeline_depth` |
| accumulate-beat entry at the TMEM port | each `TMEM_WRITE` cycle minus `rmw_pipeline_depth` |
| overwrite entry at the TMEM port | the `TMEM_OVW` cycle minus 1 (the overwrite port is depth 1) |

The two "minus `rmw_pipeline_depth`" rows are the same cycle seen from both
sides of the array→TMEM edge, which is what lets one capture drive both units.

**Values, entirely from the oracles.** The capture carries no data bytes, so a
replay generates SMEM contents as a deterministic function of the byte address
alone (`byte(addr) = f(seed, addr)`), reads operand tiles out of them through
the spec §2.2 row un-permutation (`isa::tensor_tile_row_addr()`, applied at
staging-buffer read-out per §4.6.1), and takes expected values from
`execute_tmma_tile()` and `FunctionalTensorMemory`. Address-keyed generation is
what makes DUT stimulus and oracle input agree without a side channel,
including where two `TMMA`s read the same base at different times.

**Time base.** A replay advances in REAL cycles. It walks real time forward
from `ANCHOR`: a real cycle named by a `STALL` record is frozen (the DUT's
`stall` pin is asserted and no logical cycle is spent) and every other real
cycle advances logical time by one. That is the same statement as
`real(L) = anchor_real + (L − anchor_logical) + stalls_before(L)`, constructed
so the two cannot disagree about which cycles the "stalls before" set contains.

**What the schema does not carry, and why it does not need to.** Operand bytes
(supplied by the generator), `TMEMRD` traffic (`TMEM_READ` never enters the
orchestrator FIFO, so a replay drives the read port only during its
end-of-trace readback drain), and the per-op association of `TMEM_WRITE` /
`TMEM_OVW` records (recovered from the FIFO-order pairing above, then
cross-checked against each op's derived window).

**One boundary the schema can express but the RTL port cannot.** `TMEM_WRITE`
`row` is deliberately not re-wrapped, so a `TMMA` based near the top of the row
space sweeps past `0xFFF`. The RTL row ports are `TMEM_ROW_W` = 12 bits, and
the wrap policy past the row space is not pinned by the spec, so a replay
refuses such a record rather than truncating silently. No workload in the
corpus produces one.

### 4.6 MEMORY boundary-capture trace (`--memory-boundary-trace=<path>`)

#### 4.6.1 What it is

A deterministic, line-oriented text record of every cross-stage event at the
L1 ↔ `ExternalMemoryInterface` boundary — [`timing_discipline.md`](./timing_discipline.md)
row 15 (the REGISTERED forward request slots, the COMBINATIONAL backward
`next_request_stall()` wire, and the REGISTERED response / write-ack FIFOs),
plus row 24 (the `CopyEngine`'s share of the same transport as an id-range
client, spec §5.3.4). Copy-engine reads travel the same wires and are captured
identically; the request **id** distinguishes them, and there is no separate
record kind for them.

Like the TENSOR capture, the instrumentation is **observation-only**: the
writer holds no `Reg`/`Wire`, sits on no modelled edge, and no timing decision
reads it. Records are *staged* by the boundary's producers during their
`evaluate()` and flushed once per tick by `TimingModel::tick()`.

**Time base.** Every record carries a **real timing-model cycle**. The memory
ordering unit is structurally exempt from the global writeback-stall freeze
(`L1Cache` and the backend commit ungated), so it has no logical clock: this
stream has **no `STALL` record** and no logical→real map. `MEM_REQ_STALL` is a
different thing entirely — the *memory backend's* backward request stall, not
the writeback freeze.

#### 4.6.2 Wiring

- **Flag → options.** `PerfSimBackend::run` parses `--memory-boundary-trace=`
  into `TimingTraceOptions::memory_boundary_path`, the peer of
  `tensor_boundary_path`.
- **Options → writer.** The `TimingModel` constructor instantiates a
  `MemoryBoundaryTraceWriter`
  (`sim/include/gpu_sim/timing/memory_boundary_trace.h`) when
  `TimingTraceOptions::memory_boundary_enabled()` and back-points it into the
  `ExternalMemoryInterface` via `set_boundary_trace()`. With the flag absent
  the pointer stays null and every hook is a single null test.
- **Producer surface.** The back-pointer lives on the memory interface because
  every producer of this boundary — the L1's miss path, its write-buffer
  drain, its response/ack pops, and the copy engine's id-range client share —
  drives it through that one surface. The hooks are the `trace_*` members of
  `ExternalMemoryInterface`, shared by both backends so the capture cannot
  drift between `FixedLatencyMemory` and `DRAMSim3Memory`.
- **Per-cycle lifecycle.** `TimingModel::tick()` calls `begin_cycle(cycle_)`
  at the top of the tick (before any stage evaluates) and `commit_cycle()`
  after the last producer has run — in both the normal and the panic branch,
  since the panic branch still runs the whole memory ordering unit. Fixing the
  flush order here rather than at the producers means a producer moving within
  the sweep cannot reshape the file.
- **Capture entry points.** `--memory-boundary-trace=<path>` on the runner;
  `GPU_SIM_MEM_BOUNDARY_TRACE` / `..._LAUNCH` in the environment for the
  workload benches (§1.0.1).

#### 4.6.3 File format

Same conventions as §4.3 — UTF-8, one record per line, LF-terminated,
space-separated positional decimal fields, no nondeterministic content. Three
header lines precede all records:

```
# memory-boundary-trace v1
CONFIG num_mshrs=<n> copy_engine_max_inflight=<n> write_buffer_depth=<n> cache_line_size_bytes=<n> external_memory_latency_cycles=<n> memory_backend=<name>
ANCHOR real=<r>
```

`CONFIG` echoes what a replay harness needs to size its DUT and interpret the
stream: the two id ranges (`[0, num_mshrs)` = L1 MSHR file,
`[num_mshrs, num_mshrs + copy_engine_max_inflight)` = copy-engine line
buffers, spec §5.3.4), the occupancy bound the write-request stream is subject
to (`write_buffer_depth`), the line granularity, and the backend's identity and
nominal latency. `external_memory_latency_cycles`
is meaningful for `memory_backend=fixed`; on `dramsim3` it is the configured
value the run did not use, and the observed spacing is data-dependent.
`ANCHOR` pins the first captured cycle; a replay walks real time forward from
it with no offset table.

**Ordering.** Records appear in chronological order of the cycle that produced
them. Within one cycle the stream order is fixed: `MEM_REQ_STALL`,
`MEM_RD_REQ`, `MEM_WR_REQ`, `MEM_RD_RESP`, `MEM_WR_ACK`; within one stream,
staging order. Every stream's cycle field is nondecreasing over the file, and
all five share the one real-cycle time base, so records may be compared across
streams directly. At most one `MEM_RD_REQ` and one `MEM_WR_REQ` may appear per
cycle — each is a staging into that cycle's single registered request slot
(§5.6's `set_next_*_request` semantics) — and consumers may enforce this
strictly.

#### 4.6.4 Record schema

| Record | Fields | Emitted when |
|--------|--------|--------------|
| `MEM_RD_REQ` | `<cycle> <line_addr> <id>` | A read request is **staged** into the cycle's registered request slot — the `set_next_read_request()` commit that is guaranteed to be admitted. One record per admission. A miss whose line matches a write-buffer entry is held by the read-ordering screen (spec §5.3.2) and emits nothing until it is released, so a `MEM_RD_REQ` never precedes an overlapping `MEM_WR_REQ`. |
| `MEM_WR_REQ` | `<cycle> <line_addr>` | A write request is staged into the registered write-request slot (`set_next_write_request()`), i.e. the write-buffer drain succeeded this cycle. |
| `MEM_REQ_STALL` | `<cycle>` | The backward `next_request_stall()` wire was asserted **and a requester was held by it** — a non-empty write buffer whose drain did not happen. Level signal: at most one record per cycle however many times it is observed. |
| `MEM_RD_RESP` | `<cycle> <line_addr> <id>` | A read completion is **popped** from the cross-stage response FIFO (`stage_response_pop()`), by whichever client owns the head's id. |
| `MEM_WR_ACK` | `<cycle> <line_addr>` | A write completion is retired from the cross-stage write-completion FIFO (`stage_write_ack_pop()`). The retirement carries no cache-side accounting; it removes the write from the backend's outstanding set (spec §5.6.1). |

**`id` semantics.** `id` is the request tag carried end to end: the L1's MSHR
index for ids in `[0, num_mshrs)`, and `num_mshrs + slot` for the copy
engine's line buffers. `MEM_RD_RESP` echoes the id of the `MEM_RD_REQ` it
completes, which is what lets a replay pair them without a side channel. Ids
are reused as soon as an MSHR is freed, so an id is unique only among
*concurrently outstanding* requests — the pairing rule is
first-unmatched-request-with-this-id, not id-as-key-over-the-file.

**Emission point vs. sweep order.** All five records are staged from inside the
`{cache.evaluate → mem_if.evaluate_fabric → mem_if.evaluate_dram →
cache.drain_write_buffer}` memory-ordering unit, or from
`copy_engine_.evaluate()` immediately after it, and all are flushed at the end
of the same tick. Precisely:

| Record | Staged from | Position in the sweep |
|--------|-------------|-----------------------|
| `MEM_RD_RESP` | `L1Cache::handle_responses()` (id in the MSHR range) or `CopyEngine::evaluate()` (id in the engine range) | top of `cache.evaluate`, or in `copy_engine_.evaluate()` after the memory-ordering unit |
| `MEM_RD_REQ` | `L1Cache::step_external_reads()` — the transport's read queue, where the registered read-ordering screen decides which queued read may submit; a primary miss allocated by `process_load` pushes onto that queue rather than submitting directly. Or `CopyEngine::evaluate()` when the slot is free | inside `cache.evaluate`, or in `copy_engine_.evaluate()` |
| `MEM_WR_REQ` / `MEM_REQ_STALL` | `L1Cache::drain_write_buffer()` | last step of the memory-ordering unit |
| `MEM_WR_ACK` | `L1Cache::handle_responses()`'s unconditional write-completion retirement | top of `cache.evaluate`, before the deferred-fill early return |

A record's *cycle field* is the tick it was staged in, regardless of where in
the tick that happened; the fixed flush order above, not the sweep, decides
where it lands within the cycle.

**Why no re-emission on a frozen cycle.** The L1 and the backend are never
frozen, so their hooks run once per real cycle by construction. The copy
engine *is* gated — both its request write and its staged pop sit behind the
top-of-evaluate sample of `wb_arbiter_->current_writeback_stalled()` (row 24) —
so on a frozen cycle it stages nothing and re-derives identically next cycle, contributing
exactly one record at the cycle it actually acts. A miss the L1 *refuses*
(MSHR file full, port lost) is likewise not an admission and contributes no
record; the coalescing unit re-stages it and the record appears on the cycle
it succeeds. The stream is therefore one record per admission, end to end.

#### 4.6.5 What a replay derives from the capture

**Request→completion spacing.** A request staged in cycle `N` is committed at
the end of `N` and admitted to the backend at the top of `N+1` (one cycle of
REGISTERED admission); its completion is pushed onto the cross-stage FIFO
`external_memory_latency_cycles` cycles later and the consumer, reading
committed state, pops it the following cycle. On the fixed backend the two
REGISTERED hops cancel to exactly one extra cycle, so an undeferred read shows
`resp.cycle − req.cycle == external_memory_latency_cycles + 1`, and a write
ack the same over its `MEM_WR_REQ`. Deferral (a fill held on a pinned line, or
a copy-range head the L1 skips) can only push a pop *later*, never earlier —
the spacing is a floor, and a replay uses it as the schedule for its own
backend model.

**What the schema does not carry.** No data bytes: as with the TENSOR capture,
a replay generates line contents as a deterministic function of the address
(`byte(addr) = f(seed, addr)`). No per-lane or per-warp attribution: this is a
line-granular transport boundary, and the lane-level fan-out lives on the
coalescing/gather boundary, not here.

### 4.7 COPY boundary-capture trace (`--copy-boundary-trace=<path>`)

#### 4.7.1 What it is

A deterministic, line-oriented text record of the asynchronous global→SMEM
copy engine's (`CopyEngine`, spec §2.7/§4.6.2) cross-stage boundary events.
The boundaries captured are exactly the `CopyEngine` rows of
[`timing_discipline.md`](./timing_discipline.md): row 7 (the opcoll→unit
dispatch pull, observed at the engine's accept), row 25a (the scratchpad
**write**-port ownership handshake and the group writes inside it), row 26 (the
backward per-warp completion decrement), row 16 (the global writeback-stall
freeze), and the row-walker/AGU line issues that feed row 24.

**Row 24 is not duplicated here.** The engine's share of the external-memory
transport already rides the MEMORY stream (§4.6) as ordinary `MEM_RD_REQ` /
`MEM_RD_RESP` records under ids `≥ num_mshrs`. What this stream adds is the
*attribution* the transport boundary cannot carry: `LINE_ISSUE` names the
`(descriptor row, covering line)` behind each of those ids, which is the AGU
cross-check and the only handle a replay has on the address generator.

Like the other two captures, the instrumentation is **observation-only**: the
writer holds no `Reg`/`Wire`, sits on no modelled edge, and no timing decision
reads it. Records are *staged* during `CopyEngine::evaluate()` /
`CopyEngine::commit()` and flushed by `commit()` past the writeback-stall gate.

**Time base.** Every record's cycle field is a **`CopyEngine` logical cycle**
— the unit's own clock, which freezes with the unit on a writeback stall —
**except `STALL`, which carries a real timing-model cycle**. `COPY` is a frozen
unit and applies the stall at the **top of `evaluate()`**, so a frozen cycle
stages nothing anywhere, advances no logical time, and contributes exactly one
`STALL`. The `STALL` stream *is* the logical→real map:
`real(L) = anchor_real + (L − anchor_logical) + stalls_before(L)`.

**Joining this stream to the MEMORY stream.** The MEMORY capture is on a
**real**-cycle base with no `STALL` analogue (§4.6.1), so the two streams are
joined in *real* time: convert every COPY logical cycle through the `STALL`
records above, then pair by `id`. A `LINE_ISSUE` and the `MEM_RD_REQ` it
produced share the converted real cycle *and* the id; the matching
`MEM_RD_RESP` (same id, later real cycle) is the line's arrival. Consumers must
not compare the two files' cycle fields directly — with no `STALL` record in
the file, a COPY logical cycle and a MEMORY real cycle only coincide on runs
that never stalled.

#### 4.7.2 Wiring

- **Flag → options.** `PerfSimBackend::run` parses `--copy-boundary-trace=`
  into `TimingTraceOptions::copy_boundary_path`, the peer of
  `tensor_boundary_path` / `memory_boundary_path`.
- **Options → writer.** The `TimingModel` constructor instantiates a
  `CopyBoundaryTraceWriter`
  (`sim/include/gpu_sim/timing/copy_boundary_trace.h`) when
  `TimingTraceOptions::copy_boundary_enabled()` and back-points it into the
  `CopyEngine` via `set_boundary_trace()`. With the flag absent the pointer
  stays null and every hook is a single null test.
- **Producer.** `CopyEngine` is the sole producer; every record is hooked at
  the one point its event is a wire-level fact over committed state (§4.7.4).
- **Per-cycle lifecycle.** `evaluate()` advances the unit's logical clock and
  calls `begin()` / `begin_cycle()` immediately **past** the top-of-evaluate
  freeze gate; `commit()` calls `record_stall()` and returns on a frozen cycle,
  and `commit_cycle()` otherwise. That split is what makes the capture
  freeze-idempotent.
- **Capture entry points.** `--copy-boundary-trace=<path>` on the runner;
  `GPU_SIM_COPY_BOUNDARY_TRACE` / `..._LAUNCH` in the environment for the
  workload benches (§1.0.1).
- **Consumers.** The copy-engine RTL replay (ladder rung L2 of
  `rtl/CLAUDE.md`), which does not exist yet — this stream is the capture half
  landed ahead of it.

#### 4.7.3 File format

Same conventions as §4.3 — UTF-8, one record per line, LF-terminated,
space-separated positional decimal fields, enum fields as symbolic tokens, no
nondeterministic content. Three header lines precede all records:

```
# copy-boundary-trace v1
CONFIG copy_fifo_depth=<n> copy_engine_max_inflight=<n> num_mshrs=<n> cache_line_size_bytes=<n> shared_mem_banks=<n> shared_mem_dual_port=<0|1> num_warps=<n>
ANCHOR real=<r> logical=<l>
```

`CONFIG` echoes what a replay harness needs to size its DUT and interpret the
stream: the command-FIFO depth, the line-buffer / response-id count and the
base of its id range (`[num_mshrs, num_mshrs + copy_engine_max_inflight)`, spec
§5.3.4 — the same two constants the MEMORY `CONFIG` carries, so the join needs
no side channel), the global read granule, the bank count that sets the
conflict-free write-group width (`4 × shared_mem_banks` bytes), the
port model that decides whether the tensor streamer's grant can block an
acquire (§5.7 single-port fallback), and the warp count the completion stream
is indexed by. `ANCHOR` pins the logical↔real correspondence at the first
evaluated cycle.

**Ordering.** Records appear in chronological order of the cycle that produced
them. Within one cycle the stream order is fixed: `STALL`, `OP_ACCEPT`,
`SMEM_ACQUIRE`, `SMEM_RELEASE`, `SMEM_WRITE`, `LINE_ISSUE`, `COMPLETION`;
within one stream, staging order. A cycle either froze (one `STALL`, no
logical records) or committed (logical records, no `STALL`), so the two time
bases never appear against the same cycle. Each stream's own cycle field is
nondecreasing over the file; across streams, compare only within a time base.

**At most one record per stream per cycle**, and consumers may enforce this
strictly: one dispatched op per cycle (row 7), one group write per port-owned
cycle and one line read into the transport's single registered request slot
(spec §4.6.2/§5.3.4), one completion through the single FIFO head (§4.6.2).
`SMEM_ACQUIRE`, `SMEM_RELEASE`, and `SMEM_WRITE` are additionally **mutually
exclusive within a cycle**: the grant is read as committed state, so the cycle
that stages it cannot yet write under it, and a release only fires on a cycle
with no ready row to write.

#### 4.7.4 Record schema

| Record | Fields | Emitted when |
|--------|--------|--------------|
| `OP_ACCEPT` | `<cycle> <warp> <src_base> <dest_base> <row_stride> <row_bytes> <rows> <mode>` | The command-FIFO push is staged — the row-7 dispatch pull at the engine's accept (`CopyEngine::accept()`). The fields are the descriptor exactly as the FIFO entry latches it. |
| `SMEM_ACQUIRE` | `<cycle>` | The write-port grant is **staged** this cycle — the same edge that drives the combinational `next_smem_write_acquire()` wire (row 25a). |
| `SMEM_RELEASE` | `<cycle>` | The held grant is dropped this cycle (no row is ready to write). |
| `SMEM_WRITE` | `<cycle> <row_seq> <group_idx> <last_of_descriptor>` | One conflict-free bank-row group is written under the **committed** grant. |
| `LINE_ISSUE` | `<cycle> <row_seq> <line_addr> <id>` | The row walker stages one covering line read into the transport's shared request slot (spec §5.3.4, cache priority). |
| `COMPLETION` | `<cycle> <warp>` | The row-26 backward per-warp counter decrement fires — the descriptor's last scratchpad write committed. |
| `STALL` | `<real_cycle>` | The unit was frozen by the global writeback stall (row 16) for that real cycle — the same cycle the issue-boundary stream's `WB_STALL` marks (§4.8), since both name the FROZEN cycle rather than the arbitration cycle that raised the equation. |

**`mode`** ∈ `LINEAR`, `TILE` (spec §2.7.2). Every other encoding is rejected
by the issue-time `PANIC_COPY_DESC` gate and can never reach the FIFO; the
writer emits `INVALID` rather than a plausible name if one ever does.

**Descriptor fields.** `src_base` (`G`), `dest_base` (`D`), and `row_stride`
(`S`) are byte quantities; `row_bytes` (`L`) and `rows` (`R`) are the
`CPSHAPE` shape fields. The record is the **snapshot at accept** (spec
§2.7.1): a later `CPSHAPE` cannot retro-apply to a descriptor already in the
FIFO, so the record is the whole of what the hardware entry carries.

**`row_seq`** is the **absolute** row index — the count of rows the walker has
retired plus the row's position in the live window. It is monotonic over the
whole run and is **not** reset per descriptor, so consecutive descriptors'
rows occupy consecutive `row_seq` ranges. A descriptor's rows are the `R`
values starting at the `row_seq` its first `LINE_ISSUE` carries; row `r` of a
descriptor reads from `G + r·S` and covers
`ceil(((G + r·S) mod cache_line_size_bytes + L) / cache_line_size_bytes)`
lines (spec §4.6.2). That identity, checked against the `LINE_ISSUE` stream,
is the AGU cross-check this capture exists for.

**`line_addr`** is in `cache_line_size_bytes` units (a line index, not a byte
address) — the same units the MEMORY stream's `line_addr` uses.

**`id`** is `num_mshrs + slot`, the engine's line-buffer index offset into the
shared transport's id space. It is the join key to the MEMORY stream. Slots
come from a **ring** and a slot is not reusable until the row it covers has
been WRITTEN, not when its line lands (spec §4.6.2), so an id is unique across
every read whose row is still in flight — a longer window than
"concurrently outstanding", and the issue order of ids is the ring's order.
The pairing rule is still first-unmatched-issue-with-this-id rather than
id-as-key-over-the-file, because the ring wraps.

**`group_idx`** is 0-based within its row and counts up; a row costs
`ceil(L / (4 × shared_mem_banks))` groups (spec §4.6.2), which is `1` for
every row of at most `4 × shared_mem_banks` bytes. **`last_of_descriptor`** is
`1` iff the row being written is the descriptor's final row (`r == R − 1`) —
it is the row's property, not the group's, so every group of that row carries
it. The `COMPLETION` therefore shares its cycle with the `SMEM_WRITE` whose
`last_of_descriptor` is `1` and whose `group_idx` is that row's last, and with
no other.

**Emission point vs. sweep order.**

| Record | Staged from | Position in `CopyEngine::evaluate()` / `commit()` |
|--------|-------------|--------------------------------------------------|
| `OP_ACCEPT` | `CopyEngine::accept()`, at `fifo_.stage_push()` | the opcoll pull, first thing past the freeze gate |
| `SMEM_ACQUIRE` / `SMEM_RELEASE` | the grant step, `step_write_grant()` | after the response drain, before the row walker |
| `SMEM_WRITE` | the group-write step, `step_formatter()` | right after the grant step, under the committed grant |
| `LINE_ISSUE` | the row walker, `walk_rows()`, at `mem_if_->set_next_read_request()` | the last staging step of `evaluate()`, followed only by the readiness and utilization-flag steps |
| `COMPLETION` | `CopyEngine::commit()`, at `scoreboard_->decrement_outstanding_copy()` | the commit-phase completion block |
| `STALL` | `CopyEngine::commit()`'s freeze early-return | before anything else in `commit()` |

A record's *cycle field* is the logical cycle it was staged in; the fixed
flush order of §4.7.3, not the block order above, decides where it lands
within that cycle.

#### 4.7.5 What a replay derives, and what the schema does not carry

**Descriptor identity.** Descriptors start in FIFO arrival order and complete
through the FIFO head in the same order (spec §4.6.2 — the in-order per-warp
completion obligation is a *stronger* statement of the same rule), so the *N*th
`OP_ACCEPT` is the *N*th `COMPLETION`. That pairing is checked (the warp must
agree), not assumed. An `OP_ACCEPT` with no `COMPLETION` is a descriptor still
in flight when the capture ended.

**Response arrivals.** They are not in this file. A unit-level replay drives
the engine's line-buffer fills from the MEMORY stream's `MEM_RD_RESP` records
whose id is in the engine's range, converted to real time as §4.7.1 describes.
Capturing them twice would put the same event under two record kinds with two
time bases, which is exactly the drift the one-stream-per-boundary rule
exists to prevent.

**Values.** The capture carries no data bytes. As with the other two streams a
replay generates global memory contents as a deterministic function of the byte
address and checks the scratchpad against the functional model's copy walk
(`isa::copy_tile_dest_addr()` is the normative destination-address form for
`TILE`).

**Not carried, deliberately.** The row-25c scheduler occupancy gate (the
`WAIT_COPY_FIFO_FULL` inputs) is a committed-accessor read with no event edge
— it is derivable from `OP_ACCEPT`/`COMPLETION` and `copy_fifo_depth`. The
`CPWAIT` hold is a scheduler-side gate on the scoreboard counter, not an
engine boundary. Neither becomes a record kind.

#### 4.7.6 Golden dump

[`tests/synthetic/copy_engine_smoke/copy_boundary_golden.trace`](../tests/synthetic/copy_engine_smoke/copy_boundary_golden.trace)
is the committed reference dump, produced by the synthetic
`copy_engine_smoke_bench` at its defaults (1 warp). That kernel runs one
`LINEAR` and one `TILE` descriptor, so the golden covers both modes and the
whole record vocabulary except `STALL` — the bench generates no writeback
stall. Regenerate with:

```sh
GPU_SIM_COPY_BOUNDARY_TRACE=<prefix> \
    ./build/tests/synthetic/copy_engine_smoke/copy_engine_smoke_bench
# writes <prefix>.0.trace
```

The golden lives next to the bench that produces it rather than in
`sim/tests/data/` (where the TENSOR and MEMORY goldens sit next to *their*
producing fixtures). It is toolchain-sensitive in a way those two are not: its
cycle numbers come from a compiled RISC-V kernel, so a different assembler or
linker can shift them without any simulator change.

### 4.8 ISSUE/WRITEBACK boundary-capture trace (`--issue-boundary-trace=<path>`)

#### 4.8.1 What it is

The fourth boundary-capture stream: the issue→operand-collect edge (spec §4.3/
§4.4) and the writeback arbiter's GPRF-port decisions (spec §4.7), captured for
the RTL replay and lockstep harnesses of the GPRF / operand-collect / writeback
spine. Like the other three it is an independent channel — its own writer
(`IssueBoundaryTraceWriter`,
[`sim/include/gpu_sim/timing/issue_boundary_trace.h`](../sim/include/gpu_sim/timing/issue_boundary_trace.h)),
its own destination, its own CONFIG header, its own record kinds — and enabling
it never perturbs any other output.

Two properties distinguish it from the earlier streams:

- **Real-cycle time base.** The arbiter's half of this boundary is outside the
  freeze domain: on a frozen cycle the port keeps working (the LDST winner
  drains, and a due writeback held over from the preempt drains from the
  producing unit's skid rank — spec §4.7) while the scheduler/opcoll/unit
  registers hold. A frozen logical clock therefore cannot serve both producers,
  so every record is keyed to the REAL cycle and `WB_STALL` marks the FROZEN
  cycles explicitly. A consumer needing the front-end's logical time discounts
  the `WB_STALL` cycles; the arbiter-side records need no join.
- **Control only, no data.** The timing model is data-free on this path —
  operand values live in the functional model's `TraceEvent`, and the model
  has no register file at all (spec §7 simulator note). The stream therefore
  carries the *schedule* (who issued, who won the port, when), and the RTL
  data plane (GPRF contents, operand vectors, writeback values) is verified by
  testbench-side functional references, not by replay.

#### 4.8.2 Wiring

`--issue-boundary-trace=<path>` →
`TimingTraceOptions::issue_boundary_path` → the `TimingModel` constructor
instantiates the writer and back-points it into BOTH producers. The staging
lifecycle is owned by the `WritebackArbiter`, which is sequenced FIRST in
the evaluate sweep (for `next_busy()` and this window): its `evaluate()` opens the per-cycle window
(`begin_cycle(real)`) and stages the `WB` / `WB_STALL` records; its **ungated**
`commit()` flushes the window — ungated deliberately, matching the port's own
never-frozen behavior. `WB_STALL` is staged on the cycles the arbiter's
REGISTERED writeback stall (`current_writeback_stalled()`) is high — the FROZEN
cycle — not on the arbitration cycle that raised the equation one cycle
earlier; that arbitration event is exported as the
`fixed_writeback_preempted_cycles` counter instead. The `OperandCollector`
stages its `ISSUE` record inside its **freeze-gated** `commit()` (sequenced
before the arbiter's in the commit sweep), so a frozen cycle contributes no
`ISSUE` record and a re-evaluated held op is never double-recorded — the same
idempotence argument as its `operand_collector_busy_cycles` counter.

During a panic drain neither producer runs its normal path (the arbiter does
not evaluate in the panic branch), so panic cycles emit nothing and the
real-cycle sequence simply gaps; replay corpora exclude panicking runs.

Workload benches reach the capture through
`GPU_SIM_ISSUE_BOUNDARY_TRACE=<prefix>` (§1.0.1,
[`tests/common/issue_boundary_capture.h`](../tests/common/issue_boundary_capture.h)).

The runner's RTL backend (`--backend=rtl`) accepts the **same flag** and writes
the **same stream** from the Verilated SM — §4.8.7 — so one command line with
only `--backend` swapped yields the two files `tools/issue_stream_diff.py`
compares.

#### 4.8.3 File format

Line-oriented text, space-separated fields, deterministic: two runs of the
same workload produce byte-identical files. Header:

```
# issue-boundary-trace v1
CONFIG num_warps=<n> warp_size=<n> multiply_pipeline_stages=<n> num_multiply_lanes=<n> num_sfu_lanes=<n> writeback_bitmap_len=<n>
ANCHOR real=<cycle>
```

`CONFIG` echoes the geometry a replay needs to size its DUT and re-derive the
scheduler's §4.3 writeback-bitmap arithmetic from the file alone. `ANCHOR`
pins the real cycle at which instrumentation began. There is no logical field:
this stream has no logical clock (§4.8.1).

Record cycles are non-decreasing. Intra-cycle stream order is fixed —
`ISSUE`, then `WB`, then `WB_STALL` — and each stream carries at most one
record per cycle (single-issue scheduler; single-winner port), asserted at the
staging site.

#### 4.8.4 Record schema

| Record | Fields | Meaning |
|--------|--------|---------|
| `ISSUE <cycle> <warp> <pc> <unit> <has_rd> <rd> <rs1> <rs2> <mask>` | unit ∈ ALU/MULTIPLY/DIVIDE/LDST/SFU/SYSTEM/TENSOR/COPY; `has_rd` 0/1; `rd`/`rs1`/`rs2` architectural register indices; `mask` the 32-bit active mask in decimal | The op the operand collector **latched** this cycle — i.e. the scheduler-face presentation cycle, one cycle after the scheduler's issue decision (`N+1` for an issue at `N`). `rs1`/`rs2` are the two resolved GPRF read addresses the §4.4 uniform single-cycle gather reads: for `TMMA` the `rs2` field carries the rd-field source (§4.4's decode-side field mux). For every other op the two fields are the **raw encoding fields** `instr[19:15]` / `instr[24:20]` as `Decoder::decode()` fills them — so an I-type shift's `rs2` slot carries the shamt, a CSR read's the CSR-number bits, a `LUI`'s both slots carry immediate bits — since the gather reads those two addresses regardless of whether the op consumes them (the RTL's decode zeros an unused source field instead; see §4.8.7). |
| `WB <cycle> <src_idx> <unit> <tier> <warp> <rd> <mask>` | `src_idx` the arbiter registration index (0 ALU, 1 MULTIPLY, 2 DIVIDE, 3 SFU, 4 gather file, 5 SharedMemoryUnit — `TimingModel`'s `add_source` order); `tier` ∈ LDST/FIXED/DIV_DUE/DIV_OPP | The port winner **consumed** this cycle (spec §4.7 priority lattice). `rd != 0` implies the scoreboard pending bit for `(warp, rd)` clears visibly on the next cycle (§8). `tier` names the winning lattice tier: `LDST` for either LDST-typed source (disambiguated by `src_idx`), `FIXED` for a ready fixed unit, `DIV_DUE` for a reserved-slot divide drain, `DIV_OPP` for an opportunistic one. |
| `WB_STALL <cycle>` | — | The freeze domain held at the edge ending this cycle: the arbiter's REGISTERED writeback stall is high (spec §4.7). It marks the FROZEN cycle, one after the arbitration cycle on which an LDST-typed source took the port while a due reserved-slot writeback had to hold — the equation is never raised on LDST-vs-LDST contention, and the arbitration event itself is counted by `fixed_writeback_preempted_cycles`, not recorded here. Same meaning as the TENSOR/COPY `STALL` records and the RTL's `wb_stall_q`: exactly the cycles on which no `ISSUE` can land and every freeze-domain register holds. The port itself keeps working on these cycles, so a `WB` record may share the cycle. |

#### 4.8.5 What a replay derives from the capture

- **Stimulus** for the spine's provisional issue face: each `ISSUE` record is
  one face presentation (warp, read addresses, bundle fields) at its recorded
  cycle.
- **Expected outputs**: the arbiter's client-take schedule and GPRF write
  schedule (`WB` — cycle, client index, warp, `rd`, mask), the registered
  scoreboard-clear pulses (`WB` with `rd != 0`, visible `+1`), and the
  registered stall's assertion schedule (`WB_STALL`), which pins the RTL's
  `wb_stall_q` cycle-for-cycle.
- **Schedule equalities**: for an `ALU`-unit `ISSUE` at cycle `c` with
  `has_rd` and `rd != 0`, the matching `WB FIXED` appears at `c + 5`
  (opcol-latch to arbiter-consume — the §4.7 evaluate→consume offset 8 minus the
  three issue-stage edges the `ISSUE` record already sits past), displaced only
  by the cycles the port was actually withheld. Note that a `WB_STALL` cycle does NOT
  displace the port: the preempted entry drains from the producing unit's skid
  rank on the first cycle the LDST source releases the port, so the port
  schedule across a stall is cycle-for-cycle what it is without one (§4.7); it
  is the `ISSUE` stream that gaps on a `WB_STALL` cycle. The MULTIPLY/SFU/DIVIDE
  offsets follow the §4.7 table the same way.

What the schema does **not** carry: operand or result values (§4.8.1 — the
timing model is data-free here), the identity of a losing presenter (the
loser-holds mechanic is invisible until the loser wins), and divide
completion-slot occupancy.

#### 4.8.6 Golden dump

[`tests/synthetic/copy_engine_smoke/issue_boundary_golden.trace`](../tests/synthetic/copy_engine_smoke/issue_boundary_golden.trace)
is the committed reference dump, produced by the same
`copy_engine_smoke_bench` that produces the §4.7.6 COPY golden (1 warp, one
`LINEAR` + one `TILE` descriptor around ALU and global/shared memory work).
It covers `ISSUE` for the ALU/LDST/COPY/SYSTEM units and the `FIXED` and
`LDST` writeback tiers. Not covered — and owed to the settle-pass fixture
work, tracked in `UNTESTED.md`: MULTIPLY/SFU/DIVIDE issue, the `DIV_DUE` /
`DIV_OPP` tiers, `WB_STALL` (the bench never writeback-stalls), and partial
active masks. Regenerate with:

```sh
GPU_SIM_ISSUE_BOUNDARY_TRACE=<prefix> \
    ./build/tests/synthetic/copy_engine_smoke/copy_engine_smoke_bench
# writes <prefix>.0.trace
```

Like the COPY golden it lives next to the bench that produces it and is
toolchain-sensitive: its cycle numbers come from a compiled RISC-V kernel.

#### 4.8.7 The RTL side: the same stream from the Verilated SM

`gpu_sim --backend=rtl --issue-boundary-trace=<path>` writes this stream from
the RTL through `SmTopHarness::set_issue_boundary_trace()`
([`rtl/harness/sm_top/sm_top_harness.h`](../rtl/harness/sm_top/sm_top_harness.h)).
The harness instantiates the simulator's own `IssueBoundaryTraceWriter`, so
the header and every record are byte-for-byte the §4.8.3/§4.8.4 format; what
differs is where the fields come from and what the cycle field counts.

**Sampling.** Once per harness `step()`, pre-edge — the instant the standing
invariants sample — after the launch pulse. Observation only: the probe
markings in `sm_top_probe.vlt` are all `public_flat_rd`, and no RTL under
`rtl/core/` changes.

| Record | RTL source | Correspondence |
|--------|-----------|----------------|
| `ISSUE` | `issue_cluster`'s exported issue face `is_valid_q` / `is_bundle_q` (the scheduler's ACT-rank register `opcol` reads), recorded on a cycle where `is_valid_q && !wb_stall_q`. Fields are the `dispatch_bundle_t` fields: `warp`, `pc`, `unit`, `has_rd`, `rd`, `rs1`, `rs2`, `active_mask`. | The presentation cycle `opcol` latches — the same event the sim's `OperandCollector::commit()` stages. A face held through a freeze records once, on the cycle it is taken, as the sim's stall-gated commit does. |
| `WB` | The arbiter's grant this cycle — `gwb_accept` (src 4, tier `LDST`), `swb_take` (src 5, `LDST`), `fx_take[0/1/2]` (src 0 ALU / 1 MULTIPLY / 3 SFU, `FIXED`), `dv_take` (src 2, `DIV_DUE` when `dv_due_q` else `DIV_OPP`) — with `warp` / `rd` / `mask` read from the presenting client's face at `wb_arbiter`'s inputs (`wbr_*`, `swb_*`, `fx_*`, `dv_*`). | The consume cycle, as in the sim (the registered `cmt_*` pulse is one cycle later and is not used). **The SMEM client presents no mask** — the arbiter writes every lane — so a src-5 `WB` carries the full mask on the RTL side while the sim records the op's active mask; pass `--ignore-field mask` to the comparator when that difference is not the question. |
| `WB_STALL` | `wb_stall_q` high. | The frozen cycle, exactly as the sim's record. |

**CONFIG** restates the RTL's pinned default geometry (`issue_pkg` /
`dispatch_pkg`: 8 warps, 32 lanes, 4 multiply stages, 4 multiply lanes, 2 SFU
lanes, bitmap 280); the comparator prints a warning when the sim's line
differs, since then the two files describe different machines.

**Cycle origin.** The RTL's cycle field counts from the launch step (the cycle
`lch_valid` is high is cycle 0, the origin of the runner's `Total cycles:`
too); the sim's counts from its own tick 1 with no launch handshake. The two
origins are therefore aligned EMPIRICALLY: `tools/issue_stream_diff.py`
anchors on the first `ISSUE` of the sim's first-issuing warp, matched to that
warp's first `ISSUE` on the RTL side (or takes `--offset N`), reports the
offset, and reports every RTL cycle normalized. On the bring-up programs the
offset is +3 for a single-warp launch (the RTL's first issue lands on cycle
7 after the launch step, the sim's on its tick 4). The RTL run also carries a settle tail after its
last event (`SmTopHarness::kSettleCycles`), so the comparator reports the
last-event delta beside the raw total-cycle delta.

**Known representational differences** (visible as `field` divergences,
not schedule differences): the sim's `ISSUE` `rs1`/`rs2` are the raw encoding
fields (§4.8.4) while the RTL's `dispatch_bundle_t` carries `0` for a source
the op does not read (`slli`, `lui`, CSR reads, …); the SMEM client's `WB`
mask (above). `--ignore-field rs1 --ignore-field rs2 --ignore-field mask`
silences both.

**The comparator.** `tools/issue_stream_diff.py <sim.trace> <rtl.trace>`
matches the streams by SEQUENCE, not by cycle. An event's identity is
`(warp, pc, unit)` for `ISSUE` and `(client, unit, warp, rd)` for `WB`: per
warp, the k-th event must have the same identity (else an **identity**
divergence, which ends that warp's matched prefix) and lands at some drift
(**timing**); the remaining fields (`has_rd`, `rd`, `rs1`, `rs2`, `mask`,
`tier`) are compared on every matched pair and a difference is a **field**
divergence that does not break the match. The cross-warp issue order is
checked separately (**order** — a scheduler picking a different warp), and a
side with more events of a kind is a **count** divergence; `WB_STALL` counts
and cycles are compared directly. Note that the per-warp `WB` match is
order-sensitive, so two units' results retiring in swapped order is reported
as an identity divergence on the `WB` stream. It prints the first divergence
with ±N records of context from both files, an event census, the per-unit
issue→writeback latency histograms of both sides, per-warp per-unit issue and
writeback drift (first/last/min/max), the gap growth grouped by the unit of
the previous issue (where a constant `+k` per instruction class shows at a
glance), a drift-over-time sample per warp, and the totals; exit 0 on exact
agreement, 1 on any divergence, 2 on a parse or usage error; `--json` writes
the summary for tooling. The driver
`tests/rtl_e2e/run_issue_diff.sh` runs manifest entries on two backends with
the flag and invokes the comparator (`--out-dir` keeps the traces and
reports); its perf_sim-vs-perf_sim self-check is the CTest
`rtl_e2e_issue_diff_self_check`, and the cross-backend form is a diagnostic
for the realignment work rather than a gate.

---

## 5. Viewing and Querying Structured Traces

### 5.1 Perfetto

1. Run the simulator with `--trace-file=/tmp/gpu_trace.json`.
2. Open [ui.perfetto.dev](https://ui.perfetto.dev) in a browser.
3. Click **Open trace file** and select the JSON file. Perfetto auto-detects
   the legacy Chrome-trace format.
4. The left panel will show three process groups: **Warp States** (one track
   per warp), **Hardware Blocks** (one track per unit/cache/writeback), and
   **Counters** (numeric tracks).
5. Click any slice to see its args payload.

For long runs, Perfetto's SQL pane is more productive than scrolling. Example
queries live in
[`perfetto_trace_queries.sql`](./perfetto_trace_queries.sql). The current set
covers:

- **Stall breakdown by warp** — sums slice durations per warp and state.
- **Blocked vs. in-flight time** — aggregates `wait_*` slices against active
  slices.
- **Counter averages and peaks** — summarizes each counter track.

Write new queries against the tables Perfetto populates from Chrome traces:
`slice`, `thread_track`, `thread`, `counter`, and `counter_track`. Warp threads
are named `Warp N`; counter tracks are named after the counter keys listed in
§3.6.

### 5.2 chrome://tracing (legacy)

Chromium-based browsers still ship the legacy `chrome://tracing` viewer. Open
it, click **Load**, and pick the JSON file. The same tracks are visible; there
is no SQL pane.

---

## 6. Performance Counters (`Stats`)

### 6.1 What it is

An aggregate end-of-run summary of simulator-wide and per-warp metrics. The
`Stats` struct is always populated during a timing run (instrumentation is
mandatory, not optional). The CLI chooses only the report format.

### 6.2 Wiring

- **Definition:** `struct Stats` in
  [`include/gpu_sim/stats.h`](../sim/include/gpu_sim/stats.h).
- **Producer:** components reach `Stats&` by reference (injected via their
  constructors). Every execution unit, the cache, MSHRs, memory interface,
  fetch stage, scheduler, operand collector, and writeback arbiter update
  counters directly during their `evaluate()`/`commit()` paths.
- **Reports:** `Stats::report(ostream, num_warps)` and
  `Stats::report_json(ostream, num_warps)` in
  [`src/stats.cpp`](../sim/src/stats.cpp).
- **CLI:** the backend calls `report()` by default and `report_json()` when
  `--json` is passed. Output goes to `stdout`.

### 6.3 Counter catalog

Every field in `Stats` is listed below, grouped by section. The JSON report
uses the same field names; the text report groups them under labeled headings.

#### Global

| Field | Meaning |
|-------|---------|
| `total_cycles` | Total cycles executed by the timing model. Equal to the final value of `TimingModel::cycle_count()`. For a lone SM over `hbm_f2` (run as a one-SM lockstep machine, spec §6.8) it is the machine's count — the launch crossing the control pipes to the control plane's DONE join; in a multi-SM run each SM's count runs from its launch pin and the machine's own `Total cycles:` leads the report. |
| `total_instructions_issued` | Number of instructions that reached a dispatch unit. |
| `ipc` (derived) | `total_instructions_issued / total_cycles`. Emitted in both reports when `total_cycles > 0`. Text uses 3 decimals; JSON uses 6. |
| `panic_drain_timeout` (`bool`) | `true` iff a whole-SM panic drain hit `MAX_DRAIN_CYCLES` without the pipeline going quiescent — the escape-hatch halt (spec §4.8.1 step 5, §4.8.4 point 7, defect D9), a stuck-unit symptom distinct from a clean drain. Set once in `PanicController::commit()` (which also exposes the twin `drain_timed_out()` accessor for tests). Stays `false` on a normal drain-then-halt and on any non-panicking run. Text report: prints a `Panic drain timeout: yes (…)` line only when `true`. JSON report: always emitted as `"panic_drain_timeout": true\|false`. The runner's `PANIC:` diagnostic appends `drain_timeout=1` when set. |

#### Per-warp (arrays of length `MAX_WARPS`; only the first `num_warps` are reported)

| Field | Meaning |
|-------|---------|
| `warp_instructions[w]` | Count of instructions issued by warp `w`. |
| `warp_cycles_active[w]` | Cycles during which warp `w` was active (incremented each tick while `warps_[w].active`). |
| `warp_stall_scoreboard[w]` | Scheduler scans in which warp `w` was blocked by a scoreboard hazard — a source operand has an in-flight write (RAW) or the destination register `rd` has an in-flight write (WAW). |
| `warp_stall_buffer_empty[w]` | (Reserved) warp stalled because its instruction buffer was empty. |
| `warp_stall_branch_shadow[w]` | Scheduler scans in which warp `w` was blocked by an in-flight branch/JAL/JALR. |
| `warp_stall_unit_busy[w]` | Scheduler scans in which warp `w` was blocked at the Phase-10B.0 issue gate — a unit-busy structural hazard, a GPRF writeback-bitmap conflict, or an LDST / tensor FIFO-full condition. Kept as a per-warp **roll-up**; the finer per-reason breakdown lives in the `scheduler_*_stall_cycles` counters below. (The operand-collector cooldown was removed when the operand collector became a uniform single-cycle gather, so it no longer contributes here.) |
| `warp_stall_barrier[w]` | Scheduler scans in which warp `w` was parked at a `BARRIER` awaiting release (§4.9). The spread across warps is the arrival skew — the first warp to arrive accumulates the most parked cycles while it waits for the last. |
| `warp_stall_gbarrier[w]` | Scheduler scans in which warp `w` was parked at a `GBARRIER` awaiting the grid release (§4.9.1). The peer of `warp_stall_barrier[w]` on the cross-SM plane; because the release is granted from outside the SM, the spread carries the wait on the slowest SM in the launch as well as the local arrival skew. |

#### Pipeline

| Field | Meaning |
|-------|---------|
| `fetch_skip_count` | Total cycles the fetch stage produced no output. |
| `fetch_skip_backpressure` | Subset: fetch stalled because decode had not consumed the previous fetch output. |
| `fetch_skip_all_full` | Subset: fetch stalled because every warp's instruction buffer was at capacity. |
| `fetch_doomed_words` | Words fetched for a warp during the two-cycle window of its registered redirect or retirement (the resolve cycle and the apply cycle, spec §4.2) — dead at their arrival, never enrolled. Each is a fetch slot spent on a wrong-path word. |
| `fetch_squashed_words` | Words fetched off the sequential guess behind a taken branch or `JAL` of the same warp before the arrival rank corrected the PC (the prefetch squash, spec §4.2) — dead at their arrival, never enrolled. Up to two per taken word on a single streaming warp; zero when other warps fill those slots. |
| `scheduler_idle_cycles` | Cycles the scheduler issued no instruction. |
| `scheduler_frontend_stall_cycles` | Subset: at least one active warp had an empty buffer. |
| `scheduler_stall_backend_cycles` | Subset: all active warps had buffered instructions but none could issue. |
| `scheduler_unit_busy_stall_cycles[ExecUnit]` | Per-unit array indexed by the `NUM_REAL_EXEC_UNITS` (= 8) real `ExecUnit` values, in enum order `ALU, MULTIPLY, DIVIDE, LDST, SFU, SYSTEM, TENSOR, COPY` — this is also the element order of the JSON array. (`COPY`, the async copy engine's `CPASYNC` target.) Both the `TENSOR` and `COPY` slots stay **zero** by construction: neither op has a unit-busy poll — their issue backpressure is FIFO-occupancy accounting, counted separately in `tensor_fifo_full_stall_cycles` / `copy_fifo_full_stall_cycles`. Counts scheduler scans blocked because the target unit's structural-hazard countdown (`unit_busy_[]`) was non-zero — i.e. a non-pipelined unit (`DIVIDE`) or the single-slot `SFU`/`LDST` (addr-gen / occupancy) was still occupied. Only the `DIVIDE`, `SFU`, and `LDST` slots are ever non-zero (the fully-pipelined `ALU`/`MULTIPLY` have iteration latency 0; the `SYSTEM` slot stays zero). A finer breakdown of `warp_stall_unit_busy[]`. |
| `scheduler_writeback_contention_stall_cycles[ExecUnit]` | Per-unit array, same 8-element `ExecUnit` indexing/order as the row above. Counts scheduler scans where a fixed-latency op could not issue because its predicted writeback cycle was already claimed in the scheduler's binding writeback bitmap — the scheduler proactively avoided a writeback collision. Covers the single GPRF port (`TMMA`/`TMEMLD`/`TMEMZ` and `CPASYNC` are off-arbiter and reserve no bitmap slot, so they never contribute; `TMEMRD` retires on the ALU port like any fixed-latency op, and `CPSHAPE` runs on the ALU with no `rd` so it reserves nothing either). A finer breakdown of `warp_stall_unit_busy[]`. |
| `scheduler_ldst_fifo_full_stall_cycles` | Scalar. Counts scheduler scans where an LDST issue was blocked by the event-driven LDST FIFO-occupancy gate (issuing would overflow the LdSt addr-gen FIFO). A finer breakdown of `warp_stall_unit_busy[]`. |
| `scheduler_lsu_outstanding_stall_cycles` | Scalar. Counts scheduler scans where a **global** memory op was refused by the per-warp LSU-outstanding gate (spec §4.3) — the warp already held `gather_entries` entries in the LSU. Another finer breakdown of `warp_stall_unit_busy[]`; surfaced as `WAIT_LSU_OUTSTANDING`. A large value against a small `gather_buffer_stall_cycles` says the budget, not the coalescer, is what bounds the warp's memory parallelism. |
| `barrier_arrivals` | `BARRIER` instructions issued — one per warp per barrier reached (§4.9). For a single all-warp barrier this equals the resident warp count; in an N-iteration loop it is N × warps. |
| `barrier_releases` | Barrier release broadcasts — one each time every resident warp has arrived and the parked warps are freed. One per satisfied barrier (N for an N-iteration loop). |
| `gbarrier_parked_cycles` | Machine cycles this SM spent with every resident warp parked at a `GBARRIER` — from the last arrival through the cycle before the release is consumed, so its own drain, the wait for the other SMs and the sync node's release latency (in a multi-SM machine, with the control-plane link's ranks) all land here. Counted by the lockstep multi-SM driver (`MultiSmMachine`) and, at `num_sms = 1`, by the timing model's own join (`TimingModel::consume_self_gbar_release()`): a single SM is charged its sync node's ranks too. |
| `gbarrier_ready_wait_cycles` | The subset of `gbarrier_parked_cycles` on which the SM's exported ready stood (all-arrived **and** drained): the cross-SM wait proper plus the node's registered ranks — three cycles even when this SM is the last to arrive on a lone `fixed` / `dramsim3` SM (the bare `sm_top` attach), nine in a multi-SM machine and on a lone `hbm_f2` SM (the CL core's `soc_top`), whose ready and grant also cross the control-plane link's three ranks each way (spec §6.8). |
| `gbarrier_arrivals` | `GBARRIER` instructions issued on **this SM** — one per warp per grid barrier reached (§4.9.1). |
| `gbarrier_releases` | Grid releases this SM was granted. Unlike `barrier_releases` the SM does not self-grant: it becomes ready (all resident warps arrived **and** the SM drained) and the machine releases every ready SM together. One per grid barrier crossed. At `--num-sms=1` the SM is the whole machine and grants itself the release, so a single-SM kernel using `gpu_grid_sync()` still reports arrivals and releases. |
| `operand_collector_busy_cycles` | Cycles during which the operand collector was occupied. With the uniform single-cycle gather, every issued instruction occupies the collector for exactly one cycle (`TMMA` reads its weight base through the rd-field mux on the existing two source ports — no extra opcoll cycle). `BARRIER`, `GBARRIER`, `TWAIT`, `TMEMBASE`, `CPWAIT`, and `INVALID` are retired scheduler-side and never enter the collector; `CPASYNC` and `CPSHAPE` are ordinary two-source S-type gathers and do occupy it for one cycle. |
| `branch_predictions` | Predictions scored (equal to branch/JAL/JALR completions). A `JOIN` (spec §2.6) is not counted here — it enters the branch shadow but has no predictor entry. A **divergent** conditional branch (`DIVERGE_PUSH`) **is** counted (it is a real branch completion), even though it never trains the predictor and never bumps `branch_mispredictions` — so on a divergent binary the mispredict *rate* `branch_mispredictions / branch_predictions` has an inflated denominator (divergent branches add to the denominator but never the numerator). |
| `branch_mispredictions` | Predictions whose direction/target disagreed with the execution result. A **divergence** flush — a divergent conditional branch (`DIVERGE_PUSH`) or a `JOIN_SWITCH` (§2.6) — is **never** counted here, even when the static direction also happened to be wrong: a mask-driven flush executes both directions, so "predicted vs actual direction" is meaningless for it, and counting it would make the stat depend on branch direction. Only uniform branches (and JAL/JALR) can raise this counter. |
| `branch_flushes` | Fetch redirects that flush the warp's instruction buffer. Includes ordinary mispredictions **and** the two divergence redirects (spec §2.6/§4.2): a **divergent conditional branch** (`DIVERGE_PUSH`, which always flushes to the fall-through because the active mask narrowed) and a **`JOIN_SWITCH`** (redirect to the parked group). Uniform branches and `SETRPC`/`JOIN_MERGE`/`JOIN_NOP` contribute no flush. On a divergence-free binary this equals the mispredict count exactly. |

#### Warp divergence (spec §2.6)

All six fields below are counted at the ALU's `evaluate()` resolve point in
[`sim/src/timing/alu_unit.cpp`](../sim/src/timing/alu_unit.cpp) — the same
site `branch_predictions`/`branch_mispredictions`/`branch_flushes` use, and
gated the same way (once per resolve, not per stalled re-evaluation) —
**except** `setrpc_issued`, which is counted at scheduler issue time in
[`sim/src/timing/warp_scheduler.cpp`](../sim/src/timing/warp_scheduler.cpp)
because `SETRPC` carries `DivergenceOutcome::NONE` and never reaches the
ALU's divergence-outcome resolve code (it only arms a reconvergence-PC
register in the functional model at execute — the scheduler's generic issue
path, keyed on `InstructionType::SETRPC`, is the only point downstream of
decode that can identify it), and `divergence_stack_peak`, which is mirrored
from the functional model's own running high-water mark (see below).

| Field | Meaning |
|-------|---------|
| `setrpc_issued` | `SETRPC` instructions issued. Arms a reconvergence PC; never itself pushes or pops the stack. |
| `divergent_branches` | Conditional-branch resolutions the ALU classified `DIVERGE_PUSH` — a strict subset of `branch_flushes` (every `DIVERGE_PUSH` is always a flush; see §6.3 Pipeline). |
| `join_switches` | `JOIN` resolutions classified `JOIN_SWITCH` — also a strict subset of `branch_flushes`. |
| `join_merges` | `JOIN` resolutions classified `JOIN_MERGE` — reconverged, no flush. **Counts MERGE RESOLUTIONS, not raw stack entries drained.** The functional model may collapse several same-`rpc` stack entries into a single `JOIN_MERGE` outcome within one `JOIN` execution (spec §2.6: "a loop that diverged in several iterations stacks several same-rpc entries" and drains them all in one `JOIN`), and the timing model counts that as ONE resolution — so this counter answers "how many `JOIN`s merged," never "how many stack entries were popped." (Latency is separate: the timing model *does* charge one cycle per drained entry, holding an N-entry merge N−1 extra cycles at the ALU to model the RAM-backed stack's sequential pops (spec §2.6/§4.2), but the counter still increments exactly once per `JOIN_MERGE`.) |
| `join_nops` | `JOIN` resolutions classified `JOIN_NOP` (stack empty, or top-of-stack `rpc` didn't match this `JOIN`'s address) — no flush, no stack effect. |
| `divergence_stack_peak` | High-water mark of the reconvergence stack depth, observed across ALL warps over the whole run — one scalar peak, not summed or per-warp. Tracked inside `FunctionalModel::push_div_stack()` (the only mutator that can grow a stack) via the `FunctionalModel::divergence_stack_peak()` accessor, and mirrored into `Stats` once per instruction issue in `WarpScheduler::evaluate()` (a plain copy is correct because the source is monotonic non-decreasing within a run). |

**A binary containing no `SETRPC`/`JOIN` at all** — every hand-written `.S`
kernel, since `tools/divergence_pass.py` only instruments kernels built
through `add_gpu_kernel()` — shows all six fields at exactly 0.

**A `kernel_cc` binary built through the divergence pass is a different
case, and only four of the six fields are guaranteed 0 on it.** The pass
instruments every conditional branch it cannot statically prove uniform
(conservative taint dataflow; see the Phase-4 commit and
`tools/divergence_pass.py`), so `setrpc_issued` and `join_nops` can be
**non-zero even when no lane ever actually diverges at runtime**: a
provably-uniform branch still gets `SETRPC`+`JOIN` bracketing if the pass's
taint analysis could not prove it, the branch resolves `UNIFORM_BRANCH`
every time (no stack push), and each of its `JOIN`s consequently resolves
`JOIN_NOP` (empty stack). `divergent_branches`, `join_switches`,
`join_merges`, and `divergence_stack_peak` are the four fields that are
authoritative evidence of **actual** runtime divergence and are guaranteed 0
on any binary where no lane ever takes a different path from its
warp-mates, instrumented or not. Empirically: `gemv_cc_kernel.elf` (pass
pruned some but not all of its branches) shows `setrpc_issued=64`,
`join_nops=4`, and the other four fields all 0; `matmul_shared_cc_kernel.elf`
keeps its copy-descriptor round-robin loops and cross-tile `(m,n)`-walk branches
instrumented (the taint analysis cannot prune a bound derived from
`gpu_warp_id()`/`gpu_num_warps()`), so `setrpc_issued` and `join_nops` are
nonzero and scale with the tile/round count (e.g. `setrpc_issued=712`,
`join_nops=544` at `128×256×384`), yet all four authoritative fields stay 0 —
every one of those branches is warp-uniform and resolves without a stack push.

#### Per execution unit (`UnitStats { busy_cycles, instructions }`)

Emitted for each of `alu_stats`, `mul_stats`, `div_stats`, `ldst_stats`.
`mul_stats` is scalar-`MUL`-only. The `TENSOR` orchestrator has no `UnitStats`
entry — its utilization is surfaced through the dedicated tensor counters below
(`tensor_mma_count`, `tensor_tile_cycles`, …). Text report rows: `ALU`, `MUL`,
`DIV`, `LD/ST`; JSON keys: `alu`, `mul`, `div`, `ldst`.

| Field | Meaning |
|-------|---------|
| `<unit>_busy_cycles` | Cycles the unit processed an instruction (incremented in the unit's `commit()`, gated so a writeback-stalled cycle is not double-counted). |
| `<unit>_instructions` | Instructions accepted by the unit. |
| Utilization (derived) | `100 × busy_cycles / total_cycles`, emitted in the text report only. |

#### SFU (`SfuStats { busy_cycles, instructions, func_instructions[16] }`)

The Special Function Unit (spec §2.3) generalizes the former `tlookup_stats`:
alongside `busy_cycles` and total `instructions` (same semantics as `UnitStats`)
it carries a per-function-ID breakdown. Raw `TLOOKUP` (funct3=0) counts as
function **0**; each `SFU` op counts under its descriptor ID (1–15). Text report:
an `SFU` row (`busy=… instructions=… utilization=…%`) followed by one `fn NN: …`
line per non-zero function. JSON keys: `sfu_busy_cycles`, `sfu_instructions`,
`sfu_func_instructions` (a 16-element array).

| Field | Meaning |
|-------|---------|
| `sfu_busy_cycles` | Cycles the SFU processed an op (incremented in `commit()`, writeback-stall-gated). |
| `sfu_instructions` | Total SFU ops accepted (`== sum(sfu_func_instructions)`). |
| `sfu_func_instructions[fid]` | Ops accepted for function ID `fid` (0 = raw TLOOKUP). |

#### Instruction mix (issue slots)

The issue-time mix histograms, binned in `WarpScheduler::count_issue_mix()` on
every path that increments `total_instructions_issued` — so
`sum(issued_by_type) == total_instructions_issued` by construction. Counted at
**issue**, not retire: a squashed wrong-path instruction never issued and is
absent, while an issue-consumed op (`BARRIER`/`GBARRIER`/`TWAIT`/`CPWAIT`/`TMEMBASE`,
which never reach an execution unit) is present. The three sub-histograms
further split the bins whose opcode identity drives ISA work; their `none`
slots stay zero for well-formed instructions.

| Field | Meaning |
|-------|---------|
| `issued_by_type[t]` | Issue slots consumed by `InstructionType` `t` (32 bins, `ALU_R` … `INVALID`). |
| `issued_alu_r_ops[op]` | `ALU_R` issues by `AluOp` (11 bins, `add` … `none`). |
| `issued_alu_i_ops[op]` | `ALU_I` issues by `AluOp`, same indexing. |
| `issued_mem_ops[op]` | `LOAD` + `STORE` issues by `MemOp` (9 bins, `lb` … `none`). |
| `issued_muldiv_ops[op]` | `MUL` + `DIV` issues by `MulDivOp` (9 bins, `mul` … `none`). |

Text report: an `--- Instruction Mix (issue slots) ---` section listing every
non-zero bin with its share of `total_instructions_issued`, the type histogram
first and then one block per non-empty sub-histogram. JSON keys
`issued_by_type`, `issued_alu_r_ops`, `issued_alu_i_ops`, `issued_mem_ops`,
`issued_muldiv_ops` are **objects** keyed by op name (zero bins omitted), not
the positional arrays used elsewhere.

For the self-contained multi-launch benches, setting `GPU_SIM_MIX_DUMP=1` makes
`run_launch()` (`tests/common/launch_sequencer.h`) emit one machine-parsable
stderr line per launch — `MIX <elf-path> cycles= issued= tile_cycles= idle=
frontend= backend= ext_rd= ext_wr= rd_lat= rd_lat_n= miss= hit= mshr_stall=
copy_wait= stage_stall= stage_fetch= twait= cpwait= tfifo= sb= ub= be= bar=`
followed by the non-zero histogram bins as `t<i>=`, `r<i>=`,
`i<i>=`, `m<i>=`, `d<i>=` (type / ALU_R / ALU_I / mem / mul-div, index into the
corresponding enum). Pairing the mix with `tensor_tile_cycles` and the
scheduler idle split on the same line is what separates an array-bound launch
from an issue-bound one; the traffic fields do the same for memory. External
reads and writes are both **full `cache_line_size_bytes` (128 B) lines** at
this interface, so bytes moved is `(ext_rd + ext_wr) × 128` — and
`ext_rd / cycles × (rd_lat / rd_lat_n)` is the average number of line reads in
flight, the Little's-law reading that tells a DRAM-peak limit apart from a
memory-level-parallelism one. `copy_busy` is `copy_engine_busy_cycles` and the `cih<N>=` fields are the
`copy_inflight_histogram` bins (zero bins omitted). `sb`/`ub`/`be`/`bar` are the per-warp
`warp_stall_scoreboard` / `warp_stall_unit_busy` / `warp_stall_buffer_empty` /
`warp_stall_barrier` arrays **summed over warps** — those are incremented once
per *active* warp per cycle in a first-match-wins gate scan (a retired warp is
skipped entirely), so their denominator is active warp-cycles, not
`cycles × num_warps`; compare absolute counts across configurations rather than
converting them to a share. Unset environment ⇒ no output and no behavioral
change, the same convention as `GPU_SIM_SMEM_PATTERN_DUMP` above.

Setting `GPU_SIM_MEM_DUMP=1` makes the same `run_launch()` emit a companion
memory-system line per launch — `MEM <elf-path> cycles= hit= miss= ld_hit=
ld_miss= st_hit= st_miss= wa_st_miss= rd_screen= port_hold= mshr_stall=
wb_stall= pin_stall= merged_ld= merged_st= gb_stall= ext_rd= ext_wr=` — the L1
hit/miss split, the structural stall counters and the store-ordering counters,
for attributing a multi-launch chain that never prints `Stats`. `wa_st_miss`,
`rd_screen` and `port_hold` are the write-around and ordering counters below.
Same unset-environment convention.

Setting `GPU_SIM_LAUNCH_DUMP=1` reduces the same idea to its smallest useful
form: one line per launch,
`LAUNCH <elf-path> cycles=<n> kernel_cycles=<n> status=<ok|timeout|panic>`,
carrying no `Stats` at all. It is emitted by **every launch runner**, not just
`run_launch()` — both RTL runners emit the identical line from the same helper,
so a chain run on the simulator and the same chain run on either Verilated
machine correlate launch for launch. `cycles` is the runner's whole count and
`kernel_cycles` (`LaunchResult::kernel_cycles`) is that count with any
completion-detection window taken off — the column to diff across machines:

| Runner | Selected by | `cycles` is | `kernel_cycles` is |
|--------|-------------|-------------|--------------------|
| `run_launch()` (`tests/common/launch_sequencer.h`) | the default | the timing model's `cycle_count()` | the same number |
| `tests/common/rtl_launch_runner.h` | a GPT-2 flagship bench's `--rtl` | the harness's own count from the launch pulse, on a fresh `sm_top` instance per launch, INCLUDING its §6.5 settle window (`SmTopHarness::kSettleCycles`, 64 quiet cycles) | `cycles` less the settle window on a completed launch (the launch pulse through the last busy cycle); `cycles` itself when the launch never settled |
| `tests/common/cl_launch_runner.h` | a GPT-2 flagship bench's `--rtl-cl` | the hardware `CYCLE_LO`/`CYCLE_HI` launch→DONE count, on one persistent `cl_core` instance for the whole chain | the same number (the hardware's own DONE settle window is inside the CYCLE count and is not the harness's to remove) |

On the `--rtl` arm the external memory is the FIXED-mode Avalon slave at the
delay `rtl_tb::sm_fixed_delay_for_sim_latency` derives from the chain's
`external_memory_latency_cycles` (`avalon_slave.h`: delay = L − 6, measured so a
global load's external round trip costs the same cycles on both machines), the
same conversion the runner's `--backend=rtl` makes.

`status` is `panic` on an EBREAK/fault, `ok` when every resident warp drained,
and `timeout` otherwise. A failed launch also prints a stderr failure block, one
per RTL arm:

- `--rtl` prints `RTL_LAUNCH_FAIL <verdict> <elf> cycles=<n>` followed by the
  harness's standing-invariant verdict, the latched panic record and every
  warp's fetch PC.
- `--rtl-cl` prints `CL_LAUNCH_FAIL <verdict> <elf> kernel_cycles=<n>` followed
  by the invariant verdict and the §6.1.1 panic record (`sm=`, `warp=`,
  `cause=`, and `pc=` or `pc=none`). There is no fetch-PC line: that witness
  comes from a Verilator observation probe, and the CL harness drives the host
  surface only — as a deployment host does. Diagnose a hang on that arm by
  re-running the same chain under `--rtl`.

`<verdict>` is `PANIC`, `TIMEOUT` or `INVARIANT` on both. Same
unset-environment convention.

#### Memory system

| Field | Meaning |
|-------|---------|
| `cache_hits` / `cache_misses` | Request-level totals (cache-line requests from the coalescer). Counted only on accepted requests, never on retries blocked by MSHR-full or write-buffer-full. |
| `load_hits` / `load_misses` / `store_hits` / `store_misses` | Split by operation type. Same accept-only accounting as the totals above. |
| Hit rate (derived) | `100 × cache_hits / (cache_hits + cache_misses)`, emitted in the text report only. |
| `mshr_stall_cycles` | Cycles the coalescer was unable to issue into a full MSHR file. |
| `write_buffer_stall_cycles` | Cycles a SCATTER could not be granted because §5.3.2's **record ledger** had no free slot (or no room in the transport's write queue for the record when it arrives). The gate is tested where the scatter is *requested* — at its own grant — so the store is **admitted at the client face and waits in place**, exactly as one that loses the lane↔line network does; it is not a command-face refusal. Covers a store hit, a written-around store miss, and a store-secondary drain alike. |
| `unique_lines_histogram` | Per-access histogram of the number of unique 128-byte lines a memory access touched under leader-election coalescing. A `std::array<uint64_t, 32>` indexed by `unique-line-count - 1`: index 0 counts fully-coalesced accesses (1 line), index 31 counts fully-scattered accesses (32 lines). Incremented once per warp memory access, on the entry's last unload beat — the cycle the coalescing unit pops the decoupling FIFO's meta head and seeds its residual (spec §5.2). A divergent access (spec §2.6) counts unique lines over only its ACTIVE lanes — the coalescer's residual mask seeds from `TraceEvent.active_mask`, so an inactive lane's stale address never contributes a line. JSON emits this as a 32-element `unique_lines_histogram` array; the text report prints one line per non-empty bucket plus a total access count. |
| `total_line_requests` | Sum of unique lines over all memory accesses — the total number of 128-byte cache line requests the coalescer issued. Equals `Σ (index+1) × unique_lines_histogram[index]`. Inherits the same active-lane-only counting as `unique_lines_histogram`. |
| `external_memory_reads` / `external_memory_writes` | Requests submitted to the external memory interface. |
| `external_read_latency_total` / `external_read_latency_count` | Sum and count of submit→response cycles for completed external reads. Both backends populate these (FixedLatencyMemory adds `latency_` per completion; DRAMSim3Memory measures actual fabric-clock delta). The text report emits the derived average; used to calibrate the fixed-backend default against the DRAMSim3 backend. |
| `total_load_latency` / `total_loads_completed` | Used to derive average load latency (`total_load_latency / total_loads_completed`), emitted in the text report. |
| `gather_buffer_stall_cycles` | Cycles the coalescing unit's start gate refused to pull a load entry because the target warp's gather buffer was busy (§5.2.1). The hazard is tested on the FIFO's meta head BEFORE the entry is pulled, so the blocked entry keeps occupying its FIFO slot. Cycles the gate refuses for §5.2's per-warp blocking term — a different warp entry already in a slot — are NOT counted here; that is not a gather hazard. Under the idealized load/store path (`SimConfig::ideal_ldst_latency_cycles`) it counts that stage's equivalent stall instead. |
| `ideal_ldst_ops` | Warp memory ops retired by the idealized load/store path. Always 0 on a run using the real memory system. |
| `ideal_ldst_latency_total` | Sum of those ops' *achieved* agen-entry-to-result latency. The quotient with `ideal_ldst_ops` (printed as `Ideal LSU achieved lat.`) is what the sweep delivered, which is the configured latency plus whatever the one-outstanding-load-per-warp limit and the single gather-buffer deposit port added. |
| `gather_buffer_port_conflict_cycles` | Cycles a HIT lost the gather-buffer write port to a same-cycle FILL. **Permanently 0** under the realigned schedule — one grant per cycle plus a fixed result trail means two applies can never contend — and deliberately kept as a single-port **invariant guard**: a non-zero reading means the one-grant-per-cycle rule has been broken, not that the port is contended. A test asserts it stays 0. |
| `loads_dropped_x0` | Completed loads whose destination is `x0`. The load executed in full (claimed a gather buffer, accessed cache/memory, assembled every active lane, spec §2.6), but writing `x0` is a nop, so the completed buffer is dropped without occupying a writeback-port cycle (never presented to the writeback arbiter). The drop fires the cycle the buffer's registered completion becomes readable — one cycle after the completing fill, and none of the request pipeline's `LSU_GATHER_WB_REQUEST_CYCLES`, which it bypasses entirely. One per dropped load. |
| `mshr_merged_loads` / `mshr_merged_stores` | Secondary-MSHR allocations (same-line merges). |
| `resident_chained_accesses` | Accesses the tag answered HIT for that were nonetheless dispositioned as **secondaries**, because a same-line chain still held an un-drained member (spec §5.4 *Guaranteed* — residency is not the hit condition). They are counted in `cache_hits` / `load_hits` / `store_hits` as well, since hit/miss is the tag's answer; this is the sub-population that pays a chain turn instead of a hit's schedule and occupies one MSHR each. A rising value beside `mshr_stall_cycles` is a run of same-line accesses over one live chain. |
| `line_pin_stall_cycles` | Cycles a miss or fill stalled because the target set was chain-pinned by a different line (spec §5.3.1). The chain pin is the design's only pin reason. |
| `secondary_drain_cycles` | Cycles spent draining dependent chains after a primary fill. |
| `fill_conflict_retry_cycles` | Cycles a load or store command was rejected because a fill installed into its set the same cycle (registered tag array fill-conflict retry). |
| `write_buffer_port_conflict_cycles` | Cycles a write-through enqueue was refused because the single write-buffer enqueue port was already claimed this cycle (secondary drain > HIT arbitration). **Permanently 0** under the realigned schedule, for the same reason as `gather_buffer_port_conflict_cycles` above, and kept for the same reason: it is a single-port invariant guard, asserted to stay 0, not a live arbitration counter. |
| `write_around_store_misses` | Store misses served by write-around (spec §5.3 *Write miss*): no MSHR, no external read, no tag install — the store's masked bytes went straight to the write buffer. A subset of `store_misses`; the complement is the store misses that found a same-line fill in flight and chained as secondaries. |
| `record_read_hold_cycles` | Cycles a miss disposition's **allocate** was held because a write-through record for the same line was still inside the cache — reserved by an accepted scatter or accumulating over its compose tap's run — and therefore invisible to §5.3.2's read-ordering screen, which scans the write buffer (spec §5.4). The allocate is where the external read is issued, so holding it is what keeps the read behind the write; it is the complement of `read_screen_hold_cycles`, one stage earlier. |
| `chain_close_retry_cycles` | Cycles a client command was refused because a chain-closing **pin clear** for its own line was presented on that cycle. The tag array and the MSHR file are both registered, so a verdict taken on that one cycle would read a departing chain tail and a pin already committed to drop; the producer re-presents against the honest answer one cycle later. Rare by construction — one cycle per chain closure, and only for a command to that same line. |
| `read_screen_hold_cycles` | Cycles the **read queue's head** was held ineligible by the read-ordering screen (spec §5.3.2) because its line address matched a still-queued write-through, so the write drains first. The screen sits at the transport, not at the command: it holds a *queued read*, never the cache command that allocated it, which is why there is no `READ_SCREENED` stall reason and no warp-rest state for it. The verdict is **registered**, so every read head additionally spends exactly one warm-up cycle ineligible; that warm-up is **not** counted here — only a cycle whose verdict is both valid and matching increments. The cache half of §5.4's store→load closure. |
| `external_read_order_hold_cycles` | Cycles the external port held a read command because an earlier overlapping write was still outstanding inside the backend (spec §5.6.1 same-address ordering). The port half of §5.4's store→load closure — it covers the window past submission, where `read_screen_hold_cycles` covers the window a write sits in the write buffer. `dramsim3` backend only; the `fixed` backend serves in strict FIFO order and needs no hold. |
| `hbm_pc_reads[32]` / `hbm_pc_writes[32]` / `hbm_pc_beats[32]` | `hbm_f2` backend only. Per HBM pseudo-channel, the line reads and line writes this SM's bridges accepted toward it (the slice map's verdict on the extended address, spec §5.6.2) and the 256-bit AXI beats they carried (`beats_per_line` per access, both directions). JSON arrays in pseudo-channel order. Zero under every other backend. |
| `hbm_nonlocal_accesses` | `hbm_f2` backend only. Accepted commands whose pseudo-channel lies outside the port's own 4-port switch block (`resources/aws_f2_target.md`). Under the DRAM fabric model each pays the switch's distance latency on its way to the IP (`2d − 1` AXI ticks at block distance *d*, +9 across the stack boundary) and its data crosses its master pair's lateral link (`hbm_lateral_stall_ticks`); under `axi_fixed` it is a census only. Under the default `local` slice map a footprint in an SM's private slices is local; slice 0 and the upper half are shared on an unowned segment (spec §6.8), so at more than one SM every access to them — the whole 64 MB default footprint — counts here. Zero at one SM for a footprint below 2 GB (the upper half's pseudo-channels 4–7 sit in the next block). |
| `hbm_lateral_stall_ticks` | `hbm_f2` backend, DRAM fabric model only. AXI ticks (450 MHz, not SM cycles) in which one of this SM's ports had a non-local beat ready at the HBM IP — an R beat due back to it, or a W beat the IP had room for — and was held off its master pair's lateral link: the link still busy (an R beat holds it 2 ticks, a W beat 2, a burst's last W beat 4) or granted to the pair's other port (ports {4b, 4b+1} and {4b+2, 4b+3} of block b share one link per direction; the two alternate when both wait). Counted per waiting port per tick. Zero when every access is local. |
| `hbm_bridge_stall_cycles` | `hbm_f2` backend only. Cycles a command stood refused at a bridge face (`avl_waitrequest`): a command crossing full (AR/AW/W at their RTL depths), the posted-write ring at its bound, or the same-address read-after-write hold. The seam's backpressure, one stage below the splitter's own stall. |
| `hbm_bridge_raw_hold_cycles` | The subset of `hbm_bridge_stall_cycles` spent on the same-address read-after-write hold (spec §5.6.2 A-I1): a read to a line whose write has not yet returned its BRESP. The `hbm_f2` counterpart of `external_read_order_hold_cycles`. |
| `line_port_busy_cycles` | Beats the shared lane↔line network (spec §5.3.1 *Port model*) spent moving data. One per beat, so an operation contributes its own granted beat count. Under the default banked quarter port a hit extraction / compose / secondary drain contributes its packing **floored at `WARP_SIZE / line_port_beat_lanes`** — the phased walk's `N ∈ [4, 16]`, or `max(4, packing)` under the `dynamic` scheme; nothing ever finishes early (see the `l1_bank_beats_*` / `l1_fixed_phase_*` rows below) — and fills keep the fixed whole-line 4. Under the unconditional anchor (`l1_banked_line_port = false`) every operation contributes exactly `WARP_SIZE / line_port_beat_lanes`. At the degenerate one-beat `line_port_beat_lanes = 32` anchor the network is a single-cycle port that the gather and scatter directions can each use in the same cycle, so this counts *operations* rather than exclusive busy cycles; at narrower settings it is the network's exclusive occupancy. |
| `line_port_wait_fill_cycles` | Cycles a fill was deferred because the lane↔line network was busy — a load fill waiting for its extraction. The fill stays in `pending_fill_` and is retried each cycle, so MSHR chain order is preserved. Always 0 at the degenerate one-beat `line_port_beat_lanes = 32` anchor. |
| `line_port_wait_drain_cycles` | Cycles a secondary-chain drain was held because the lane↔line network was busy. Each chain entry pays its own grant. Always 0 at the degenerate one-beat `line_port_beat_lanes = 32` anchor. |
| `line_port_wait_cmd_cycles` | Cycles the client face refused to take work because the lane↔line network or the face's own one-command-in-flight rule was busy. **It counts two situations, matching `PORT_BUSY`'s two causes.** (1) A *presented* command is refused at the face — tested immediately after the fill-conflict retry and therefore **before** the tag lookup, pin check, MSHR check and write-buffer check — so the command is dropped, `next_cmd_ready()` stays false, and the coalescing unit re-presents the identical command next cycle. (2) An *already-accepted* act re-bids for the network and **waits in place**: nothing is dropped and `next_cmd_ready()` was already true. Because cause (2) and the face's cadence hold are width-independent, this counter is **not** 0 at the degenerate one-beat `line_port_beat_lanes = 32` anchor — only the fill and drain waits below are. It is also no longer usefully contrasted against `gather_buffer_port_conflict_cycles` / `write_buffer_port_conflict_cycles`, which are permanently 0. **A pure load stream barely moves it**: the coalescing unit's own turnaround (an accepted request's outcome plus the ELECT/MATCH pair, §5.2) is at least as long as the client face's load cadence, so it re-presents onto a free face. Stores are what make network occupancy observable here — a store holds the face for its own longer cadence, which outlasts that turnaround. |
| `l1_bank_beats_quarter` / `l1_bank_beats_interleaved` | Raw **dynamic**-scheme packing of the banked L1 lane↔line datapath (4 quarter banks × 32 bytes, up to 8 lanes of arbitrary gather/scatter against a **single** quarter per beat; `l1_bank_group_beat_count()` in `coalescing_unit.h`): the sum over accepted line requests of `Σ_banks ⌈lanes-in-bank / 8⌉` under the named mapping — `quarter` = contiguous 32-byte quarters (addr bits [6:5]), `interleaved` = word-interleaved (bits [3:2]). This scheme assumes cross-phase repacking hardware the architecture does not build, so it is a would-cost lower bound, not the shipped charge — that is the `l1_fixed_phase_*` pair below. Only one quarter is served per beat, so concentration packs tightly and thin spreading fragments — the opposite polarity from the SMEM bank-conflict model. Caveat: a primary load miss's extraction actually rides its fixed 4-beat fill, so for primaries these record the datapath's packing of the lane group, not a charge the model levies at fill time. |
| `l1_bank_beats_histogram_quarter` / `l1_bank_beats_histogram_interleaved` | Per-line-request dynamic-packing histograms for the two mappings, `std::array<uint64_t, 8>` indexed by `packing − 1`; packing is in [1, 7]. The dynamic charge is `max(4, packing)` at `line_port_beat_lanes = 8`, so mass at or below index 3 is charged exactly 4 beats (the headroom only an early-exit sequencer could recover — not modeled) and mass above index 3 is the fragmentation cost that scheme would add. The floored total is `Σ_i max(4, i+1) × hist[i]`. |
| `l1_fixed_phase_beats_quarter` / `l1_fixed_phase_beats_interleaved` | Fixed-phase packing of the same requests (`l1_fixed_phase_beat_count()` in `coalescing_unit.h`) — the **architectural** walk (spec §5.3), so the `quarter` total is the charge the default configuration levies: the beat sequencer walks the four fixed lane phases (lanes 0–7, 8–15, 16–23, 24–31) in ascending order with **no cross-phase repacking hardware**; a phase whose active lanes span multiple quarters serializes one beat per touched quarter in ascending quarter order, and an empty or single-quarter phase costs its one beat (no early exit — the fixed walk is what makes the sequencer cheap). Totals are `Σ` over accepted line requests of `Σ_phases max(1, quarters touched)`, in [4, 16] per request. Same fill caveat as the row above. |
| `l1_fixed_phase_histogram_quarter` / `l1_fixed_phase_histogram_interleaved` | Per-line-request fixed-phase histograms, `std::array<uint64_t, 13>` indexed by `beats − 4` (range [4, 16]). Index 0 counts requests the simple first-8-lanes-first beat order serves with **no repacking anywhere**; all other mass is the serialization cost the missing repacking hardware imposes, request by request. |

All eight are recorded **unconditionally**, exactly once per **accepted** line request (at the coalescer's accept point, so a command held by a busy network and re-staged records nothing extra), under **both** mappings and **both** packing schemes, regardless of `config.l1_banked_line_port` / `l1_bank_packing` — the classifiers are pure, so every run reports what each scheme would cost and the knobs change only which one is **charged**. Under the default banked port a hit extraction, store compose, write-around compose, or secondary drain occupies the network for the fixed-phase count under `phased` (the architectural walk) or `max(WARP_SIZE / line_port_beat_lanes, packing)` under `dynamic` — both computed at staging from `config.l1_bank_map` / `l1_bank_packing` and carried on the command / MSHR entry. The whole-warp crossing is the floor in both schemes, so quarter spreading only ever **adds** beats; fills keep the fixed whole-line charge. With `l1_banked_line_port = false` every crossing costs exactly `WARP_SIZE / line_port_beat_lanes`.

`GPU_SIM_L1_BANKED_LINE_PORT` seeds `SimConfig::l1_banked_line_port` for every `SimConfig` built in the process — including the ones the self-contained multi-launch benches construct themselves — so an A/B sweep needs no per-bench flag. Unset, or any non-empty value other than `0`, ⇒ `true`, the architectural banked quarter port; `0` ⇒ `false`, the unconditional whole-line anchor and A/B baseline (the banked port is restricted by `validate()` to `line_port_beat_lanes == 8`, so a sweep that also narrows or widens the beat width must turn the banked port off). `GPU_SIM_L1_BANK_MAP` seeds `SimConfig::l1_bank_map` the same way: `interleaved` selects the word-interleaved mapping; unset or anything else ⇒ `quarter`, the architectural mapping. (Sweep caveat: `interleaved` combined with the default `phased` walk is measured-catastrophic — a unit-stride phase spans all four banks at 16 beats/request — so an interleaved sweep is only meaningful against the `dynamic` scheme.) `GPU_SIM_L1_BANK_PACKING` seeds `SimConfig::l1_bank_packing`: `dynamic` selects the cross-phase repacking scheme; unset or anything else ⇒ `phased`, the architectural walk.

#### Shared memory (scratchpad)

| Field | Meaning |
|-------|---------|
| `shared_mem_loads` | `SHLD` instructions consumed by the `SharedMemoryUnit` (one count per warp access on FIFO pop). |
| `shared_mem_stores` | `SHST` instructions consumed by the `SharedMemoryUnit`. |
| `shared_mem_stores_during_stream` | `SHST` accesses that started draining while the tensor streamer held its SMEM read-port grant -- the write-port overlap enabled by the dual-port banks (`shared_mem_dual_port`, spec §5.7). Always 0 in single-port mode, where the grant blocks the whole pop path. |
| `shared_mem_bank_conflicts` | Sum over warp accesses of `(bank_conflict_degree - 1)` -- the *extra* cycles spent serializing bank conflicts beyond the 1-cycle conflict-free baseline. A fully conflict-free / fully-broadcast access adds 0; an all-same-bank distinct-words access adds 31. A divergent access (spec §2.6) computes degree over only its ACTIVE lanes -- `bank_conflict_degree`'s residual mask seeds from `TraceEvent.active_mask`, so an inactive lane's stale address cannot inflate the degree. |
| `shared_mem_conflict_histogram` | `std::array<uint64_t, 32>` indexed by `bank_conflict_degree - 1`: index 0 = conflict-free / fully-broadcast accesses (degree 1), index 31 = worst-case 32-way conflict (degree 32, active lanes only). Mirrors the shape of `unique_lines_histogram`. JSON emits this as a 32-element array; the text report prints one line per non-empty bucket plus a total access count. |
| `shared_mem_pattern_loads` / `shared_mem_pattern_stores` | `std::array<uint64_t, 7>` indexed by `Stats::SmemAccessPattern` -- the lane→bank routing shape the phased scratchpad service would require of the access, computed over active lanes only by `smem_access_pattern()` (`shared_memory_unit.h`, the peer of `bank_conflict_degree()` and counted at the same FIFO-pop point). Every clause is evaluated **per lane phase** (lanes `[p·banks, (p+1)·banks)` are served on service cycle *p*, spec §5.7; `banks = WARP_SIZE` degenerates to one phase and the whole-warp reading). Split by direction because loads exercise the read-routing datapath and stores the write-routing datapath. Classes, in index order: `IDENTITY` (per-phase row-uniform, bank = lane mod banks), `XOR_PERM` (per-phase row-uniform, bank = (lane ^ s) & (banks−1) for a single constant s -- covers both the butterfly-reduction and single-span tile-swizzle idioms), `BROADCAST` (all active lanes access one word), `SEG_BROADCAST` (per-phase row-uniform, same-phase duplicate words), `ROW_PERM` (per-phase row-uniform, a lane↔bank map that is not a constant XOR), `MULTI_ROW` (no same-phase bank collision, but some phase spans multiple bank rows), `CONFLICTED` (two same-phase lanes on one bank with different words). JSON emits each as a 7-element array; the text report prints one `loads / stores` line per non-empty class. |
| `shared_mem_fixed_fast_accesses` | Warp accesses the **fixed bank→slot** scratchpad datapath (one shared row address per bank per service cycle plus a butterfly routing network) serves in `WARP_SIZE / shared_mem_banks` bank cycles — one per lane phase, low phase first (spec §5.7): the lane→bank mapping is butterfly-routable — for every bit *k* of the bank index, either all active lanes agree on bit *k* of `bank(l) ^ (l & (banks−1))` (a shared XOR control bit) or all agree on bit *k* of `bank(l)` (the stage forces it to a constant) — and, for a **load**, each phase's active lanes lie in one bank row; for a **store**, the mapping is all-XOR bijective (`bank(l) ^ (l & (banks−1))` agrees on every bit, rows free — the write network carries each lane's row bits) or per-phase row-uniform, either arm making every phase conflict-free by construction. Computed by `smem_fixed_mapping_fast_path()` (`shared_memory_unit.h`, the peer of `bank_conflict_degree()`) at the same FIFO-pop point as the other shared-memory counters. |
| `shared_mem_fixed_slow_accesses` | Warp accesses that datapath cannot route in one shot, and so serves **word-serially**: one distinct word per cycle, same-word lanes merged by broadcast. The complement of `shared_mem_fixed_fast_accesses`; the two sum to `shared_mem_loads + shared_mem_stores`. |
| `shared_mem_fixed_slow_cycles` | Sum of `smem_distinct_word_count()` (distinct word indices among active lanes) over the **slow** accesses only — the bank-cycle total the word-serial path costs. Fast accesses contribute nothing, so the fixed-mapping occupancy of a run is `shared_mem_fixed_fast_accesses + shared_mem_fixed_slow_cycles` bank cycles plus one `shared_mem_bram_latency_cycles` per access. |

All three are recorded **unconditionally**, on every `SharedMemoryUnit` FIFO pop, regardless of `config.shared_mem_fixed_mapping` — the two predicates are pure, so a run charging the legacy bank-conflict degree still reports what the fixed bank→slot datapath would cost. The flag changes only the **charge**: with it set (the default), an access occupies `shared_mem_bram_latency_cycles` plus one of spec §5.7's four service counts — a fast store `WARP_SIZE / shared_mem_banks` (one bank presentation per lane phase; 2 at the 16-bank default), a fast load one more (the read network's cut; 3), a slow store `2 × smem_distinct_word_count() + 2` and a slow load `2 × smem_distinct_word_count() + 3` — in place of the legacy `shared_mem_bram_latency_cycles + bank_conflict_degree`. `shared_mem_bank_conflicts`, `shared_mem_conflict_histogram`, and the pattern histograms are unaffected by the flag; the conflict histogram keeps its idealized bank-parallel-degree meaning in both modes (at 16 banks a stride-1 warp access is degree 2 there — that is the phased service, not a slowdown).

`GPU_SIM_SMEM_FIXED_MAPPING` seeds `SimConfig::shared_mem_fixed_mapping` for every `SimConfig` built in the process — including the ones the self-contained multi-launch benches construct themselves — so an A/B sweep needs no per-bench flag; a bench that assigns the field after construction overrides the environment. Unset ⇒ `true`, the architectural phased fixed bank→slot charge; set it to `0` for the legacy bank-conflict-degree charge. `GPU_SIM_SHARED_MEM_BANKS` seeds `SimConfig::shared_mem_banks` the same way: unset ⇒ 16 (the spec §5.7 default); any power of two in `[1, WARP_SIZE]` overrides (anything else falls back to 16). The RTL replay capture fixtures pin `GPU_SIM_SHARED_MEM_BANKS=32` so their traces match the shipped 32-bank RTL scratchpad.

Scheduler `shared_mem_fifo_`-full stalls fold into the existing `scheduler_ldst_fifo_full_stall_cycles` counter (the gate is the same combined LDST FIFO-occupancy accounting; per-FIFO size and capacity are used per-issue but the stall is counted with one scalar today).

For the self-contained multi-launch benches (whose harnesses aggregate cycles themselves and never print `Stats`), setting `GPU_SIM_SMEM_PATTERN_DUMP=1` makes `run_launch()` (`tests/common/launch_sequencer.h`) emit one machine-parsable stderr line per launch -- `SMEM_PATTERN <elf-path> loads <7 counts> stores <7 counts>` -- for aggregation across a chain. Unset environment ⇒ no output and no behavioral change (the same convention as `GPU_SIM_TENSOR_BOUNDARY_TRACE`, §4). `GPU_SIM_SMEM_DUMP=1` is the scratchpad-path companion: one `SMEM <elf-path> cycles=… frozen=… preempt=… smem_preempt=… reserved=… hits=… early=… late=… deferral=… store_drain=… barrier_hold=… barrier_releases=…` line per launch carrying `writeback_frozen_cycles`, `fixed_writeback_preempted_cycles`, `smem_writeback_preempt_cycles`, the `smem_wb_reserved*` set, `smem_store_drain_stall_cycles`, `barrier_smem_drain_hold_cycles` and `barrier_releases`, for attributing a chain's writeback freezes and store-drain waits per kernel.

#### Writeback

| Field | Meaning |
|-------|---------|
| `fixed_writeback_preempted_cycles` | Cycles a ready DUE reserved-slot writeback was the preempted loser at the writeback port because a higher-priority LOAD took it — the **arbitration** event, counted on the cycle the collision happens. The due writeback is either a fixed-latency unit (ALU, MUL, SFU) on its selected face **or a divide whose reserved slot is this cycle** (a due divide counts as a reserved fixed writeback). The arbiter registers that event, so the freeze it causes lands on the FOLLOWING cycle (spec §4.7) and is counted separately by `writeback_frozen_cycles`; the preempted entry itself moves to the producing unit's skid rank on the same edge and drains from there on the first cycle the port frees, so the port schedule is unchanged. This is the ONLY GLOBAL writeback-stall source — the divide never preempts a fixed unit (it waits in its completion slot instead), so a divide finishing alongside a fixed retire does not increment this counter. The scheduler's binding writeback bitmap (which DIVIDE joins) makes fixed-vs-fixed contention impossible and confines fixed-vs-due-divide coincidence to a stall boundary. With the SHLD reserved-writeback gate (spec §4.3) landing reserved shared-memory completions in bitmap-protected slots, the preemptors that still increment this counter are the gather buffer (global loads) and unreserved/late shared-memory completions. |
| `writeback_frozen_cycles` | Cycles the freeze domain actually HELD — the cycles on which the arbiter's REGISTERED writeback stall was high and no `ISSUE` could land (spec §4.7). One frozen cycle per preempt event, one cycle later, so on a completed run this equals `fixed_writeback_preempted_cycles` by construction; the two are counted separately because they name different cycles. This is the counter the issue-boundary `WB_STALL` record (§4.8) marks, and the one to divide by `total_cycles` for the machine's stall duty. |
| `smem_writeback_preempt_cycles` | The subset of `fixed_writeback_preempted_cycles` whose preemptor was the `SharedMemoryUnit`'s `SHLD` completion rather than the gather buffer (spec §4.7/§5.7): the unit presents every completion at natural completion, so an unreserved load, and a reserved one that lands early (a freeze skewed the freeze-exempt drain) or late, takes the port over a due fixed/divide writeback and costs one `writeback_frozen_cycles` entry. Keyed on `WritebackEntry::from_scratchpad`. |
| `smem_wb_reserved` | Shared loads that claimed a writeback-bitmap slot at issue under the SHLD reserved-writeback gate (spec §4.3): the fast-path predicate held (path empty, or every in-flight shared op a reserved load on schedule) and the slot was free. |
| `smem_wb_reserved_hits` | Reserved shared loads whose completion presented in exactly the reserved slot — the undisturbed fast path, which the bitmap protects. |
| `smem_wb_reserved_early` | Reserved shared loads whose completion presented BEFORE the reserved slot: a writeback-stall freeze elapsed between issue and completion while the freeze-exempt scratchpad kept draining, so the result landed in a slot the bitmap never protected (spec §4.3). Each is a preemption candidate; nothing holds it to the slot. |
| `smem_wb_reserved_late` | Reserved shared loads that MISSED their slot and fell back to the preempting drain. Every late load left an expired bitmap slot unused. At the shipped constants **every** reserved load is late: the slot claimed sits at evaluate + 14 while the undisturbed completion lands at evaluate + 16 (spec §4.3, the as-built `WB_OFF_SHLD` anchoring), so this counter equals `smem_wb_reserved` and `smem_wb_reserved_hits` stays 0 until the hardware's constants move; a bank conflict, streamer read-port ownership or queueing adds to the lateness. |
| `smem_wb_reserve_deferral_cycles` | Scheduler scans in which a reservable SHLD was deferred because its slot was already claimed — the one-cycle single-warp issue cost that replaces a whole-machine writeback-stall freeze. |
| `smem_store_drain_stall_cycles` | Scheduler scans in which a `TMMA`/`TMEMLD` was refused by the §5.7 shared-store RAW gate: a shared op the issue stage put on the scratchpad path had not completed at the `SharedMemoryUnit`, or the unit's store path was not quiescent (an entry queued, a store in service, or a store record still landing on the banks), so the candidate's staging `SHST`s might not yet be in the banks. Surfaced as `WAIT_SMEM_STORE_DRAIN`; a finer breakdown of `warp_stall_unit_busy[]`. |
| `barrier_smem_drain_hold_cycles` | Cycles on which every resident warp had arrived at the `BARRIER` but the release was withheld because the scratchpad's store path was not quiescent (spec §4.9/§5.7) — an arrived warp's `SHST` was still queued, draining, or landing. One barrier that waits N cycles for its producer's store adds N. |
| `divide_opportunistic_drain_count` | Number of divides that drained from the completion slot into an otherwise-idle writeback cycle BEFORE their reserved slot — the early-exit latency win. High when the writeback port has slack (the common case at IPC < 1). |
| `divide_reserved_drain_count` | Number of divides that drained at their reserved writeback slot (`issue + 276`), the fallback when the port stayed busy through the whole opportunistic window. For a worst-case divide (K = 272, spec §4.6) there is no opportunistic window, so it always drains here. |

#### Tensor core

The `TENSOR` orchestrator is off-arbiter (it presents no writeback and has no
`UnitStats` entry), so its activity is surfaced through these dedicated scalar
counters (§4.6.1).

| Field | Meaning |
|-------|---------|
| `tensor_mma_count` | Number of `TMMA` ops that completed (each a 16×16×16 tile = 4096 MACs). Incremented in `TensorUnit::commit()` when a `TMMA` completion fires (`TMEMLD`/`TMEMZ` completions are not counted here). |
| `tensor_tile_cycles` | Cycles in which any tensor work was resident (FIFO non-empty, or an op accepted this cycle) — the orchestrator's occupancy/utilization measure. Gated on the this-cycle scratch flag so a writeback-stall-frozen cycle is not double-counted. |
| `tensor_stream_smem_blocked_cycles` | Cycles the SMEM streamer held its ownership grant (`smem_owned_` set) — the window during which `SharedMemoryUnit` `SHLD` pops are blocked (§5.7). With the operand staging buffer this is the **fill** window (one acquire cycle, the fill's decide cycle, and its bank-row reads), **not** the tile stream window: expect roughly `2 + tensor_stage_fetch_cycles/tensor_stage_fills` cycles for a cold single tile against a 16-cycle steady-state period, versus ~16/16 before the buffer existed. Back-to-back fills share one decide cycle rather than paying one each — the next fill is decided on the cycle the previous one presents its last read — so a run of *n* chained fills costs `2 + n × fill_reads`. Under the default dual-port banks the grant covers only the read ports, so `SHST` pops proceed during this window (counted by `shared_mem_stores_during_stream`); in single-port mode the window blocks both `SHLD` and `SHST`. |
| `tensor_fifo_occupancy_histogram` | `std::array<uint64_t, 17>` indexed by FIFO occupancy (0 = empty .. 16 = full at the default `tensor_fifo_depth`). Sampled once per non-frozen cycle in `TensorUnit::commit()` — bucket = the committed FIFO size at the start of that cycle (`fifo_.current_size()`, read before that cycle's push/pop are applied), clamped into the last bucket if `tensor_fifo_depth` is configured above 16. A writeback-stall-frozen re-evaluation of `commit()` returns before reaching the sample point, so it is never double-counted. Mirrors the shape of `unique_lines_histogram`/`shared_mem_conflict_histogram`, but with a fixed 17-bucket width rather than one sized from `WARP_SIZE` (spec Appendix B.3). At the default `tensor_fifo_depth` of 128 the clamp bucket is the steady-state common case — bucket 16 reads "16 or more queued", not "full"; bucket 0 (empty = array starvation) is the diagnostically load-bearing bucket. JSON emits this as a 17-element array; the text report prints one line per non-empty bucket plus a total cycle count. |
| `tensor_stage_fills` | Operand-staging fills **decided** — one per `TMMA` (spec §4.6.1). `TMEMLD` bypasses the buffer (its 32-word burst goes straight to TMEM) and `TMEMZ` reads no SMEM, so neither contributes. Equals `tensor_mma_count` on a completed run. |
| `tensor_stage_fetch_cycles` | Total aligned bank-row read cycles those fills consumed (the reads only — the decide cycle drives no address and is not counted here) — the streamer's true SMEM read-port footprint. One fetch reads `shared_mem_banks` words (one word per bank, conflict-free by construction) — 64 B at the 16-bank default, so a 256 B tile costs 4 reads (the §4.6.1 operand rule pins bases to bank rows, so the span never varies), and A and B are fetched on **separate** cycles. Every fill fetches both tiles, so this is exactly `8 × tensor_stage_fills` at the 16-bank default (`4 ×` at 32 banks). |
| `tensor_stage_start_stall_cycles` | Cycles on which the next op was otherwise eligible to start (pipeline ordering satisfied, grant held where needed) but its operands were not yet resident — the **start gate**'s cost (§4.6.1). Includes the first tile's grant acquire, fill decision and reads, which nothing precedes them to hide behind. Near-zero in steady state, where the fill of tile *n+1* completes during tile *n*'s stream; a large value means the buffer is not getting far enough ahead (too few `tensor_stage_pair_slots`, or SMEM contention delaying fills). |
| `tensor_stream_align_violations` | Ops (one per `TMMA`/`TMEMLD`) whose operand base broke contract clause **C1** — not tile-row (16 B) aligned for `TMMA`, not word aligned for `TMEMLD` (spec §4.6.1). |
| `tensor_stream_interstream_violations` | Ops whose weight and activation streams contended for a bank in the same cycle — clause **C2**. Under the contiguous tile layout this happens exactly when `((a_base >> 4) − (b_base >> 4)) & 7 == 1` and the two tiles do not overlap (streams reading the *same* word broadcast-merge into one access and do not conflict). |
| `tensor_stream_intrastream_violations` | Ops where one stream's own words in a single cycle collided — clause **C3**. Structurally impossible for a contiguous aligned tile row (4 consecutive words = 4 distinct banks); it becomes load-bearing only once tile rows are stored non-contiguously. |
| `tensor_stream_contract_violations` | Ops breaking **any** clause. `≤` the sum of the three above, since one op can break several (a misaligned base typically trips C1 and C2 together). The **first** violation of a run also prints a one-line `std::cerr` diagnostic naming the op, PC and bases — the counters alone are invisible in benches that print their own summary rather than `Stats::print_summary`. A conforming run prints nothing. |
| `tensor_stream_bank_conflict_cycles` | Summed `(degree − 1)` over every modelled stream cycle: the serialization the banks *would* impose if the streamer could stall. **It never is charged** — a systolic array streaming on a fixed cadence has no backpressure path, which is why a violation is a fault rather than a slowdown. Diagnostic magnitude only; it feeds nothing back into timing. |
| `tensor_stream_conflict_histogram` | `std::array<uint64_t, 32>` indexed by worst-per-op degree − 1, same shape/indexing as `shared_mem_conflict_histogram`. Index 0 (degree 1) is the conflict-free bucket and should be the only populated one while the operand layout conforms. Counted once per scheduled SMEM-reading op in `TensorUnit::commit()`, gated on a per-cycle `Wire` so a writeback-stall-frozen re-evaluation cannot double-count. `TMEMZ` reads no SMEM and is never analyzed, so it does not appear. |
| `tensor_fifo_full_stall_cycles` | Scheduler scans where a `TMMA`/`TMEMLD`/`TMEMZ` could not issue because the orchestrator FIFO was full by in-flight occupancy accounting (surfaced to warp tracks as `WAIT_TENSOR_FIFO_FULL`). |
| `twait_stall_cycles` | Scheduler scans where a `TWAIT imm` warp was held because its own outstanding-tensor counter was still `> imm` (the unsigned 12-bit wait threshold; `imm = 0` is a full drain). Surfaced as `WAIT_TWAIT`. |
| `tmemrd_issued_nonzero_count` | `TMEMRD`s that **issued** while the issuing warp's outstanding-tensor counter was nonzero. Counted at TMEMRD issue in `WarpScheduler::evaluate()`. Hardware has no `TMEMRD` gate on the outstanding-tensor counter (spec §4.3 — the structural row-parity port gate is not an ordering gate), so this is **legal** — but it means the kernel read TMEM without a preceding full drain, and correctness then rests entirely on the wait-group threshold provably having retired the rows read. Not a performance metric: it is the **audit** counter for the `TWAIT` discipline (`tmemrd_hazard_violations` below is the one that fires when the reasoning was wrong). Most shipping kernels drain fully before readback and read 0. The deliberate exception is `matmul_shared`'s `MM_SHADOW_EPILOG` build (spec §9.1), whose epilog reads one accumulator parity under a `gpu_twait_group(G)` while the array streams `G` ops into the *other* parity — it reports one count per `TMEMRD` by design (e.g. 1,782 on the `--m=64 --n=1024 --k=256` bench). A nonzero value on any *other* kernel is a prompt to re-derive its wait thresholds, not necessarily a bug. |
| `tmemrd_hazard_violations` | `TMEMRD`s whose resolved TMEM row was covered by one of the **issuing warp's own** enqueued-but-not-yet-retired `TMMA`/`TMEMLD`/`TMEMZ` writes. **Any nonzero value is a software-contract violation, not a performance datum**: the read would be silent numerical corruption on RTL (the orchestrator writes that row cycles later) while remaining *silently correct* in this simulator, because the functional model executes at issue in program order and hands back the architecturally settled value. This counter is the only thing that can see it. Counted at TMEMRD issue in `WarpScheduler::evaluate()`; `SimConfig::tmemrd_hazard_fatal` (default **true**, §1) makes it an immediate `std::runtime_error`, so a violating run normally stops at the first read — pass `--tmemrd-hazard-fatal=false` to count instead. With the `TMEMRD` *ordering* interlock deleted (spec §4.3), this checker **is** the enforcement mechanism for the readback contract; RTL keeps only the counter. (The structural row-parity port gate that `TMEMRD` does carry is unrelated — it defers issue by cycles for port reasons and cannot make a pending-row read safe.) |
| `tmemrd_parity_gate_cycles` | Scheduler scans on which an otherwise-ready `TMEMRD` candidate was held **out of issue** because the `TMMA` accumulate read active at its execute cycle (issue + 2) targets the same **row-parity** TMEM slice (spec §4.3, §7.1) — one count per gated ready candidate per cycle. Incremented in `WarpScheduler::evaluate()` (the documented Stats-in-evaluate exception), **after** the combined issue gate, so it counts only candidates that would otherwise have been eligible; the gate block mutates nothing on its pass path. Unlike the two `tmemrd_*` rows above this is **not** observation-only — it counts a real issue deferral. Surfaced on warp tracks as `WAIT_TMEM_PORT`, with the reliability caveat in §3.4. **How to read it:** as a fraction of total cycles it bounds what the gate could possibly be costing, and on an issue-bound machine that fraction overstates the cost badly, because another warp normally issues in the freed slot (a matmul_shared launch reports 344 gate cycles out of 20,234 total, and the real GPT-2 prefill chain got *faster* under the gate — the deferrals hand issue slots to warps that had work). A value that is both large and correlated with a cycle regression is the signal that would justify the 4-way (halves × parity) TMEM banking recorded and rejected in the design; nothing observed so far comes close. |
| `tensor_outstanding_peak` | Highest per-warp outstanding-tensor count observed over the run: `max` of `Scoreboard::current_outstanding_tensor(w)` over every warp and every non-frozen cycle, sampled from **committed** state at the top of `TimingModel::tick()` (so a writeback-stall re-evaluation cannot perturb it). **Observation only** — nothing reads it back, and it has no RTL analog beyond the counter it watches. The counter is a `uint8_t` (spec §8) and overflow is structurally impossible: the tensor-FIFO occupancy gate (spec §4.3) caps total in-flight ops at `tensor_fifo_depth`, which `SimConfig::validate()` bounds at 255, and the FIFO pops only at completion so its occupancy *is* the in-flight count. This counter exists because that safety is a coupling to a gate somewhere else, and a kernel that concentrates a whole SM tile's tensor stream on **one** warp (`matmul_shared`'s `MM_WARP_SPEC` build, spec §9.1) leans on it hard: it reads exactly `tensor_fifo_depth` (128 at the default) on every projection shape, i.e. the steering warp rides the occupancy gate continuously. A data-parallel 8-warp build reads ~32 (one warp's `TMMA` batch plus its `TMEMZ`s). A value approaching 255 would mean the gate's bound has been broken. |

The two hazard rows come from the **same-warp TMEMRD hazard checker**
([`sim/include/gpu_sim/timing/tmem_hazard_tracker.h`](../sim/include/gpu_sim/timing/tmem_hazard_tracker.h)),
which — like the streamer bank model above — is **pure simulator
instrumentation with no RTL analog**: it holds no `Reg`/`Wire`, sits on no
REGISTERED or COMBINATIONAL edge, and no scheduling decision reads it. Per
warp it keeps a *refcount* (not a bitmap — chained `TMMA`s legitimately
accumulate into the same rows) of TMEM rows with enqueued-but-unretired
writes. Rows are added at issue in `WarpScheduler::evaluate()` next to the
`Scoreboard::increment_outstanding_tensor()` call and removed at completion in
`TensorUnit::commit()` next to the matching decrement, so the pending-row set
and the outstanding-tensor counter can never disagree about what is in flight.
Row sets mirror spec §7.1 exactly: `effective_row = (tmem_base[warp] + imm12)
& 0xFFF` resolved once, a `TMMA` sweeping 16 rows from there **without
re-wrapping**, `TMEMLD`/`TMEMZ` touching one, and any row `≥ tmem_rows`
clamped — a dropped write never enters the pending set and cannot raise a
false hazard.

#### Copy engine (spec §2.7, §4.6.2, §5.7; Appendix B.3)

The `COPY` unit is off-arbiter like the tensor orchestrator (no writeback, no
`UnitStats` entry), so its activity is surfaced through these dedicated scalar
counters. All are **informational**, not frozen architectural metrics, and
every one of them reads 0 for a binary that issues no `CPASYNC` — the
inertness property the engine's introduction was gated on.

| Field | Meaning |
|-------|---------|
| `copy_descriptors_completed` | Descriptors whose **last scratchpad write committed** — the `CPWAIT` release event (§4.6.2). Incremented in `CopyEngine::commit()`; completions are strictly serialized through the command-FIFO head, at most one per cycle, in arrival order. Equals the number of `CPASYNC`s issued on a completed run. |
| `copy_rows_written` | Descriptor rows fully written to the scratchpad under the write-port grant. A row costs `ceil(row_bytes / (4 · shared_mem_banks))` port-owned cycles (one per conflict-free bank-row group) plus the two formatter re-prime cycles every row pays before its first group (§4.6.2 *Write cadence*), so this counts *rows*, not cycles. Sums to `Σ rows` over all completed descriptors. |
| `copy_line_reads` | Covering global line reads the row walker issued onto the shared transport: `ceil((offset_in_line + L) / cache_line_size_bytes)` per row, where `offset_in_line = (G + r·S) mod cache_line_size_bytes`. An **unaligned** source base costs an extra read per row — the direct diagnostic for a descriptor whose `G`/`S` are not line-friendly. |
| `copy_engine_busy_cycles` | Cycles the command FIFO held work (or a descriptor was accepted this cycle) — the engine's occupancy/utilization measure, the peer of `tensor_tile_cycles`. Gated on a this-cycle scratch flag so a writeback-stall-frozen cycle is not double-counted. |
| `copy_inflight_histogram[N]` | Cycles on which exactly `N` of the engine's line buffers were **resident** — claimed when their read issued, released only when the row they cover was written (§4.6.2) — sampled at `commit()` after the cycle's claims and releases (33 bins; occupancy ≥ 32 saturates into the last). It is buffer occupancy, not outstanding-read count: a landed line still holds its buffer while its row waits to be written, so the two differ whenever the write path, not memory, is the constraint. **Index 0 is the burstiness reading**: aggregate bandwidth cannot tell a fetcher that sustains a moderate rate from one alternating between saturated and idle, and the two want opposite fixes. A steady engine is unimodal near its budget; a bimodal 0-and-budget split means the consumer, not memory, is setting the rate. |
| `copy_mem_wait_cycles` | Busy cycles on which **no row was written while at least one line read was outstanding** (an unreturned read, counted off the row window — *not* off buffer residency, which outlives it) — the memory-latency exposure the in-flight budget exists to hide. Raising `copy_engine_max_inflight` should shrink this with the row/line/descriptor totals unchanged; if it does not, the bottleneck is the write port or the request slot, not memory concurrency. |
| `copy_fifo_full_stall_cycles` | Scheduler scans where a `CPASYNC` could not issue because the copy engine's command FIFO was full by in-flight occupancy accounting (`copy_issued_total_` minus committed FIFO pushes; §4.3). Surfaced to warp tracks as `WAIT_COPY_FIFO_FULL`. The exact clone of `tensor_fifo_full_stall_cycles`. |
| `cpwait_stall_cycles` | Scheduler scans where a `CPWAIT imm` warp was held because its own outstanding-**copy** counter was still `> imm` (the unsigned 12-bit wait threshold; `imm = 0` is a full drain). Surfaced as `WAIT_CPWAIT`. |
| `copy_write_port_blocked_shst_cycles` | Cycles a `SHST` at the head of `shared_mem_fifo_` was withheld because the engine owned — or was acquiring — the scratchpad write ports (§5.7). The **priority-inversion watch counter**: the engine has absolute priority on the write side, and this is the residual cost to the SIMT store path. Structurally bounded (one cycle per bank-row group plus the two-cycle inter-row re-prime the engine spends holding the grant, DRAM-paced), so a large value means an engine-heavy kernel is also doing heavy `SHST` staging — the case to re-examine. Counted by `SharedMemoryUnit::pop_blocked()` (called from its `evaluate()`), not by the engine. Always 0 when no descriptor is in flight; loads are never counted here (under dual-port banks they pop regardless; under single-port banks the grant blocks them but this counter stays store-only). |

### 6.4 Report formats

- **Text (`Stats::report`)**: `=== GPU Simulator Statistics ===` with named
  sections for Global, Per-Warp, Pipeline, Warp Divergence, Execution Units,
  Memory System, Shared Memory, Tensor Core, Copy Engine, and Writeback. Percentages and
  derived metrics (IPC, utilization, hit rate, avg load latency) appear where
  applicable.
- **JSON (`Stats::report_json`, enabled by `--json`)**: a single flat object.
  All scalar fields appear as top-level keys; per-warp arrays are emitted as
  JSON arrays of length `num_warps`. The key set is stable and intended to be
  consumed by the benchmark and comparison tooling
  (`tools/bench_compare.py`, `tests/run_workload_benchmarks.sh`, etc.).

### 6.5 Relationship to the structured trace

Counters emitted on the Counters track (§3.6) are **instantaneous per-cycle
samples**. Stats counters (§6.3) are **aggregates over the whole run**. Where
they measure the same underlying quantity, a cycle-by-cycle sum of the trace
counter should approach the corresponding `Stats` aggregate (subject to
definition differences — e.g. `mul_occupancy` is pipeline slots, while
`mul_stats.busy_cycles` counts any busy cycle).

Use the trace counters to understand *when* a metric changed; use the stats
counters to understand *how much* it changed across the whole run.

---

## 7. Tests

Observability has dedicated coverage in
[`sim/tests/test_integration.cpp`](../sim/tests/test_integration.cpp):

- **`Trace snapshot: load miss is classified as memory_wait`** — asserts that
  a warp with an outstanding MSHR appears in `MEMORY_WAIT` in the committed
  `CycleTraceSnapshot`.
- **`Trace snapshot: MSHR pressure is classified as wait_l1_mshr`** — asserts
  that a coalescer stall on a full MSHR file produces `AT_REST` +
  `WAIT_L1_MSHR`.
- **`Trace file: emits Chrome trace JSON with warp states and counters`** —
  smoke test: runs the timing model with a `TimingTraceOptions` pointing at a
  temp file and verifies the file contains `traceEvents`, warp thread names,
  the `active_warps` counter, a `memory_wait` slice, and an `issue` instant
  event.

The snapshot's build discipline (§3.2) has its own coverage in
[`sim/tests/test_cycle_snapshot.cpp`](../sim/tests/test_cycle_snapshot.cpp):
the optional is empty before the first tick; a lazily-built snapshot reports
the tick that just completed (not a stale earlier one) and is stable across
repeat queries within a tick; and running the same program twice — once with a
`TimingTraceOptions` output path (eager build) and once without (lazy build) —
produces field-identical snapshots on every cycle.

Unit tests for `Stats` live implicitly across the component tests, which are
the sole producers of the counters they verify. End-to-end validation of
counter values happens in `test_integration.cpp` (the "stats collection" case).

The copy engine's observability surface has its own coverage:

- [`sim/tests/test_copy_engine.cpp`](../sim/tests/test_copy_engine.cpp) pins
  `copy_descriptors_completed` / `copy_rows_written` / `copy_line_reads`
  against closed-form derivations of the row walker, and asserts that a
  deeper `copy_engine_max_inflight` strictly reduces `copy_mem_wait_cycles`
  with the other three unchanged.
- [`sim/tests/test_copy_write_arbitration.cpp`](../sim/tests/test_copy_write_arbitration.cpp)
  pins `copy_write_port_blocked_shst_cycles` (it fires only for a withheld
  head `SHST`, never for a load).
- [`sim/tests/test_copy_backpressure_wait.cpp`](../sim/tests/test_copy_backpressure_wait.cpp)
  pins `copy_fifo_full_stall_cycles` / `cpwait_stall_cycles` and the
  `WAIT_COPY_FIFO_FULL` / `WAIT_CPWAIT` rest reasons on the committed
  per-cycle snapshot, including the all-zero case for a binary that issues
  no `CPASYNC`.

The §4 boundary capture is pinned from both ends:

- [`sim/tests/test_tensor_boundary_trace.cpp`](../sim/tests/test_tensor_boundary_trace.cpp)
  is the producer side — a fixture kernel dumped and compared byte-for-byte
  against the committed golden
  [`sim/tests/data/tensor_boundary_golden.trace`](../sim/tests/data/tensor_boundary_golden.trace).
- [`rtl/tb/replay/tb_replay_selftest.cpp`](../rtl/tb/replay/tb_replay_selftest.cpp)
  is the consumer side — the strict-parse contract (unknown record type, wrong
  field count, malformed value, missing or reordered header, backwards cycle,
  `SMEM_EVENT` field applicability), the §2.2 swizzle round-trip against
  `isa::tensor_tile_row_addr()`, the logical/real time base under hand-worked
  stall patterns, and the §4.5 schedule derivation re-checked against the same
  committed golden.
The §4.7 COPY capture has its reference dump committed
([`tests/synthetic/copy_engine_smoke/copy_boundary_golden.trace`](../tests/synthetic/copy_engine_smoke/copy_boundary_golden.trace),
§4.7.6) but **no test yet compares against it** — the schema is pinned ahead of
the copy-engine RTL and its replay harness, and the producer- and consumer-side
suites land with them.

- The retro-fill CTests `rtl_replay_capture_*` / `rtl_replay_tensor_{array,mem}_*`
  run the capture on three workloads and replay each against both shipped RTL
  units. Each replay is paired with two mutation gates
  (`--mutate=operand-bit`, `--mutate=beat-shift`) that must produce a reported
  divergence — without them a replay that silently checked nothing would look
  identical to one that checked everything.

---

## 8. Pointers to Source of Truth

| Concept | File |
|---------|------|
| Structured trace types, snapshot structs, Chrome writer | [`sim/include/gpu_sim/timing/timing_trace.h`](../sim/include/gpu_sim/timing/timing_trace.h), [`sim/src/timing/timing_trace.cpp`](../sim/src/timing/timing_trace.cpp) |
| TENSOR boundary-capture writer (§4 schema implementation) | [`sim/include/gpu_sim/timing/tensor_boundary_trace.h`](../sim/include/gpu_sim/timing/tensor_boundary_trace.h), [`sim/src/timing/tensor_boundary_trace.cpp`](../sim/src/timing/tensor_boundary_trace.cpp) |
| TENSOR boundary-capture hook sites | [`sim/src/timing/tensor_unit.cpp`](../sim/src/timing/tensor_unit.cpp) (`accept`, `evaluate`, `commit`, `compute_tmem_write`, `compute_fill_read`) |
| TENSOR boundary-capture destination hook (workload benches) | [`tests/common/tensor_boundary_capture.h`](../tests/common/tensor_boundary_capture.h), called from [`tests/common/launch_sequencer.h`](../tests/common/launch_sequencer.h) |
| MEMORY boundary-capture writer (§4.6 schema implementation) | [`sim/include/gpu_sim/timing/memory_boundary_trace.h`](../sim/include/gpu_sim/timing/memory_boundary_trace.h), [`sim/src/timing/memory_boundary_trace.cpp`](../sim/src/timing/memory_boundary_trace.cpp); hooks are the `trace_*` members of [`sim/include/gpu_sim/timing/memory_interface.h`](../sim/include/gpu_sim/timing/memory_interface.h) |
| COPY boundary-capture writer (§4.7 schema implementation) | [`sim/include/gpu_sim/timing/copy_boundary_trace.h`](../sim/include/gpu_sim/timing/copy_boundary_trace.h), [`sim/src/timing/copy_boundary_trace.cpp`](../sim/src/timing/copy_boundary_trace.cpp) |
| COPY boundary-capture hook sites | [`sim/src/timing/copy_engine.cpp`](../sim/src/timing/copy_engine.cpp) (`accept`, `evaluate`'s grant / group-write / row-walker blocks, `commit`) |
| COPY boundary-capture destination hook (workload benches) | [`tests/common/copy_boundary_capture.h`](../tests/common/copy_boundary_capture.h), called from [`tests/common/launch_sequencer.h`](../tests/common/launch_sequencer.h) and directly by `copy_engine_smoke_bench` / `matmul_shared_cc_bench` |
| TENSOR boundary-capture consumers (RTL replay, §4.5) | [`rtl/tb/replay/`](../rtl/tb/replay/) — `boundary_trace.{h,cpp}` (strict parser), `replay_support.{h,cpp}` (time base, seeded operands, divergence report), `replay_schedule.{h,cpp}` (per-op derivation), `replay_tensor_array.cpp`, `replay_tensor_mem.cpp`. The random lockstep cosim in [`rtl/tb/lockstep/`](../rtl/tb/lockstep/) reads no capture, but reuses `replay_support`'s seeded operand generator and divergence report shape, so those two are a shared surface rather than a replay-private one. |
| §2.2 intra-tile row swizzle (the single authority) | [`sim/include/gpu_sim/isa.h`](../sim/include/gpu_sim/isa.h) (`tensor_tile_row_addr`) |
| Per-cycle snapshot construction, event emission, slice coalescing | [`sim/src/timing/timing_model.cpp`](../sim/src/timing/timing_model.cpp) (`build_cycle_snapshot`, `record_cycle_trace`, `current_cycle_snapshot`, `emit_cycle_events`, `update_track_slice`, `flush_track_slice`, `finalize_trace`, `trace_cycle`) |
| Cache trace-event structs | [`sim/include/gpu_sim/timing/cache.h`](../sim/include/gpu_sim/timing/cache.h) (`CacheMissTraceEvent`, `CacheFillTraceEvent`, `CacheSecondaryDrainTraceEvent`, `CachePinStallTraceEvent`; the first three derive from `CacheMshrTraceEvent`, the fields copied from the MSHR entry) |
| Stats struct and reports | [`sim/include/gpu_sim/stats.h`](../sim/include/gpu_sim/stats.h), [`sim/src/stats.cpp`](../sim/src/stats.cpp) |
| CLI wiring for traces and `--json` | [`runner/src/main.cpp`](../runner/src/main.cpp), [`runner/src/backends/perf_sim_backend.cpp`](../runner/src/backends/perf_sim_backend.cpp) |
| Example Perfetto SQL queries | [`resources/perfetto_trace_queries.sql`](./perfetto_trace_queries.sql) |
| Architectural context | [`resources/gpu_architectural_spec.md`](./gpu_architectural_spec.md) |
