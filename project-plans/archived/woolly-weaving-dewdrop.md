# Plan: Split VDOT into a dedicated ACCUM unit + shared-memory ⇄ accumulator path

## Context

Today VDOT8 and integer `MUL` share one `MULTIPLY` execution unit, and `MOV_G2A`
(`acc ← gpr`) writes the accumulator file from the `ALU`. That sharing made the
accumulator port entangled with the GPRF port: a writeback contention on the
accumulator file had to assert the **global** `writeback_stall_` freeze, because a
GPRF-slot-reserving `MUL` could be in flight behind a VDOT8 in the same pipeline
(freezing only the VDOT8 would make that `MUL` miss its prescheduled slot).

On the target FPGA, VDOT8 and `MUL` will not share DSP slices, and they write
entirely separate register files. **Decoupling them into separate execution units**
removes the shared-pipeline hazard and lets accumulator-port contention be handled
by a *local* stall on the VDOT lane instead of a global pipeline freeze — a more
faithful model of the eventual hardware.

This is delivered in two phases:

- **Phase 1 — the split.** Move VDOT8 **and** MOV_G2A into a new `ExecUnit::ACCUM`
  unit (`AccumUnit`). It becomes the *sole* fixed-latency accumulator-file writer,
  so the parallel accumulator writeback bitmap is deleted and the unit tracks no
  writeback slot. `MUL` stays on `MULTIPLY`; `MOV_A2G` (writes the GPRF) stays on
  the `ALU`. Behavior is preserved for today's instructions except: MOV_G2A's
  latency moves from 3 (ALU) to the VDOT pipeline depth (5 by default), since it
  now rides the same single-latency pipeline.

- **Phase 2 — the new data path.** Add `SHLDA` (`acc[rd[3:0]] ← shmem[gpr[rs1]+imm]`)
  and `SHSTA` (`shmem[gpr[rs1]+imm] ← acc[rs2[3:0]]`), funct3=0x3 under OP_SHLD /
  OP_SHST (addressing always via a GPR — an accumulator is never an address
  operand). A `SHLDA` retires on the accumulator port from the `SharedMemoryUnit`
  and **takes precedence over** the ACCUM unit, triggering the decoupled local
  stall.

### The decoupled stall (Phase 2), precisely

A new **local** combinational-backward wire `accum_writeback_stall` is asserted by
the arbiter only when a `SHLDA` accumulator result and the ACCUM unit's result
both present on the same cycle (SHLDA wins). Its consumers:

1. **ACCUM unit** — gates its `commit()` on `global writeback_stall_ || accum_writeback_stall`.
   On the stall it freezes (pipeline + result buffer held, re-presents next cycle);
   the MULTIPLY-style pure-read `consume_result()` means an unconsumed result is
   simply held by the frozen commit (no release wire needed). Honoring the global
   stall too avoids a double-accept while the operand collector is globally frozen.
2. **OperandCollector** — freezes **only if** `accum_writeback_stall` is set **and**
   its `current_output()` targets `ExecUnit::ACCUM` (else it proceeds normally; a
   non-ACCUM op flows to its own, unaffected unit). It already freezes on the global
   stall. It drives a new backward wire `collector_stalled` = `global_stall ||
   (accum_stall && output_targets_accum)`.
3. **WarpScheduler** — its existing `global_stall` early-return is unchanged
   (freezes `bitmap_head_`). For the *local* stall it does **not** early-return
   (bitmap_head must keep advancing in lockstep with the still-running GPRF units);
   instead it reads the operand collector's `collector_stalled` and, if set, runs
   its top-of-evaluate bookkeeping but **issues nothing** this cycle (operand
   collector is full).

The five GPRF-side units (ALU, MULTIPLY, DIVIDE, TLOOKUP, LDST) never observe
`accum_writeback_stall`. Because `SHLDA` accumulator results from the
`SharedMemoryUnit` are spaced ≥ `bram_latency + 1` (≥2) cycles apart (single
in-flight), the ACCUM unit is preempted at most one cycle at a time and then gets a
free cycle to drain — so the frozen pipeline never backs up and needs no completion
FIFO or issue throttle beyond this chain.

---

## Phase 1 — Split MULTIPLY → MULTIPLY + ACCUM unit

### New `ExecUnit::ACCUM` and its ripple

- **`sim/include/gpu_sim/types.h`** — insert `ACCUM` before `NONE` in `ExecUnit`;
  bump `NUM_REAL_EXEC_UNITS` 6→7.
- **`sim/include/gpu_sim/timing/execution_unit.h`** — `kExecUnitCount` 6→7; add
  `kUnitIterationLatency[ACCUM]=0` (fully pipelined) and `kIssueToWritebackOffset[ACCUM]=0`
  (**reserves no bitmap slot** — its real latency is internal to the unit, not a
  reserved-slot offset); add `case ExecUnit::ACCUM` returning 0 in
  `compute_issue_to_writeback_offset()`. Do **not** add ACCUM to
  `compute_writeback_bitmap_len()`'s `max()` (offset 0).
- **`sim/include/gpu_sim/timing/warp_scheduler.h`** — `SchedulerIssueOutcome`: add
  `UNIT_BUSY_ACCUM` and `COLLECTOR_STALL`.
- **`sim/src/timing/warp_scheduler.cpp`** — `unit_busy_outcome()`: add `ACCUM` case.
- **`sim/include/gpu_sim/timing/timing_trace.h`** — `WarpRestReason`: add
  `WAIT_UNIT_ACCUM` and `WAIT_COLLECTOR`.
- **`sim/src/timing/timing_model.cpp`** — `exec_unit_name()`: add `"accum"`;
  `scheduler_rest_reason()`: map the two new outcomes.
- **`sim/include/gpu_sim/stats.h`** — add `UnitStats accum_stats;`. (The
  `NUM_REAL_EXEC_UNITS`-sized scheduler arrays resize automatically.)
- **`sim/src/stats.cpp`** — `report()` `print_unit("ACCUM ", accum_stats)`;
  `report_json()` `emit_unit("accum", accum_stats)`.
- **Python diagram tools** — add `AccumUnit` to the Execute cluster in
  `tools/pipeline_order.py` (`MODULE_ORDER`), `tools/render_signal_diagram.py`
  (`MODULE_GRID`, `NODE_LABEL`, `MODULE_DATAFLOW_ORDER`), and
  `tools/diagram_extract_md.py` (`MODULES`, `ALIAS_PATTERNS_RAW`, `GROUP_FANOUT`).
  Regenerate the AST snapshot fixture so `signal_diagram_ast_snapshot` stays green.

### New unit — `sim/include/gpu_sim/timing/accum_unit.{h,cpp}` (`AccumUnit`)

Model on `MultiplyUnit` (pipeline deque + single `result_buffer_`, MULTIPLY-style
pop + pure-read `consume_result()`), with these differences:

- `get_type()` returns `ExecUnit::ACCUM`. It pulls from the operand collector and
  self-selects on `target_unit == ExecUnit::ACCUM`.
- It only ever produces accumulator writebacks: `accept()` sets `wb.valid` from
  `decoded.writes_accum` and calls `route_dest(true, rd, accum_index)`;
  `current_result_writes_accum()` returns `result_buffer_.current().valid` (always
  accum-destined).
- Pipeline depth reuses `config.multiply_pipeline_stages` (preserves VDOT8 timing
  exactly; MOV_G2A inherits the same depth). *Note for the spec:* a future
  `accum_pipeline_stages` config knob can decouple them, since the hardware uses
  separate DSPs; reusing the value now keeps the diff focused.
- `commit()` gate (Phase 1): `if (wb_arbiter_->next_writeback_stall()) return;`
  — identical freeze discipline to MULTIPLY today. Phase 2 ORs in the local
  `next_accum_writeback_stall()`.
- Per-unit stats go to `stats_.accum_stats`.

### MULTIPLY and ALU lose their accumulator paths

- **`sim/src/timing/multiply_unit.cpp` / `.h`** — remove the VDOT8 / `writes_accum`
  handling: `accept()` sets `entry.wb.valid = writes_back` and the dest is the GPRF
  `rd` (drop the `route_dest`/`writes_accum` branch); delete the
  `current_result_writes_accum()` override (base default `false`). MULTIPLY is now
  GPRF-`MUL`-only.
- **`sim/src/timing/alu_unit.cpp` / `.h`** — remove the MOV_G2A / `writes_accum`
  handling (`rb.valid = writes_back`; dest is GPRF `rd`); delete the
  `current_result_writes_accum()` override. `MOV_A2G` is unaffected — it has
  `has_rd=true`, `writes_accum=false`, so it retires as an ordinary GPRF writeback.

### Decoder — `sim/src/decoder.cpp`

- VDOT8 (`FUNCT7_VDOT8`): `target_unit = ExecUnit::ACCUM` (was MULTIPLY).
- MOV_G2A (`FUNCT7_MOV_G2A`): `target_unit = ExecUnit::ACCUM` (was ALU).
- MOV_A2G: unchanged (`ExecUnit::ALU`).

### Scheduler — remove the accumulator bitmap

- **`sim/src/timing/warp_scheduler.{h,cpp}`** — delete `accum_writeback_bitmap_`,
  its `initialize`/`register_state` entry, its top-of-evaluate expiry (the
  `accum_bitmap_next[...] = nullopt` line), the accum-bitmap collision check, and
  the accum-bitmap reservation at issue. **Keep** the accumulator *scoreboard*
  pending set (`set_accum_pending` on `writes_accum`) and the RAW/WAW accum-pending
  hazard check — those are still required and now apply to ACCUM-unit ops. ACCUM is
  a fully-pipelined target: it falls through the generic issue branch with
  `kUnitIterationLatency[ACCUM]=0` (no structural busy gate) and reserves no slot.

  *Safe because:* the ACCUM unit is single-latency and the scheduler issues ≤1
  op/cycle, so two accumulator results can never collide at the port — the bitmap
  was only needed to deconflict VDOT(MULTIPLY) vs MOV_G2A(ALU), which are now one
  unit.

### Wiring — `sim/src/timing/timing_model.{h,cpp}`

- Construct `accum_ = std::make_unique<AccumUnit>(config.multiply_pipeline_stages, stats)`.
- Wire `set_operand_collector`, `set_sim_cycle`, `set_writeback_arbiter`.
- `wb_arbiter_->add_source(accum_.get())` (its own `ExecUnit::ACCUM` type; arbiter
  classifies it distinctly, so registration order vs the GPRF/LDST sources is
  immaterial).
- Phase 2 wiring (scheduler↔collector backward read) added below.

### Phase 1 verification gate

Build + full regression. Expect to update only tests asserting **MOV_G2A latency =
3 / ALU offset** (now ACCUM, latency 5) and any test enumerating the execution-unit
set / `kExecUnitCount`. VDOT8 timing is unchanged. The decoupled-stall machinery is
dormant (no accumulator-port contender exists yet).

---

## Phase 2 — SHLDA / SHSTA and the decoupled accumulator-port stall

### ISA / decode / functional (same shape as the superseded plan)

- **`isa.h`** — `FUNCT3_SHA = 0x3`.
- **`types.h`** — `InstructionType::SHARED_LOAD_ACCUM`, `SHARED_STORE_ACCUM`.
- **`decoder.cpp`** — under OP_SHLD `f3==0x3`: `SHARED_LOAD_ACCUM`, `LDST`,
  `has_rd=false`, `writes_accum=true`, `accum_index=rd&0xF`, `num_src_regs=1`,
  `imm_i`. Under OP_SHST `f3==0x3`: `SHARED_STORE_ACCUM`, `LDST`, `has_rd=false`,
  `reads_accum=true`, `accum_index=rs2&0xF`, `num_src_regs=1` (rs1 base only),
  `imm_s`.
- **`functional_model.cpp`** — two cases beside SHARED_LOAD/STORE: the accum-load
  reads `shared_mem_.read32(rs1+imm)` and the existing `writes_accum` writeback
  router stores it to the accumulator file; the accum-store writes `accum_val`
  (already read via `reads_accum`) to `shared_mem_`. Both set
  `is_shared_load`/`is_shared_store` so AGU routing + bank-conflict timing are
  reused.

### Carry the accumulator destination through the AGU

- **`ldst_unit.h`** — add `bool writes_accum; uint8_t accum_index;` to
  `AddrGenFIFOEntry`.
- **`ldst_unit.cpp` `accept()`** — populate both from `input.decoded`.

### `SharedMemoryUnit` produces accumulator-destined SHLDA results

- **`shared_memory_unit.cpp` `evaluate()`** load branch — if `entry.writes_accum`,
  build the writeback unconditionally (no x0-drop — the accumulator file has no x0)
  via `wb.route_dest(true, 0, entry.accum_index)`; else the existing GPRF path
  (incl. x0-drop) is unchanged. `SHSTA` (`writes_accum=false`) flows through the
  existing store path untouched.
- **`shared_memory_unit.h`** — override `current_result_writes_accum()` to return
  `result_buffer_.current().valid && result_buffer_.current().writes_accum`.
  `get_type()` stays `LDST`; the unit is already global-stall-exempt and uses
  loser-holds, which is exactly what the accumulator port needs.

### Arbiter — accumulator-port arbitration + the local stall

**`writeback_arbiter.{h,cpp}`**:

- Add `Wire<bool> accum_writeback_stall_` + `bool next_accum_writeback_stall() const`
  (reset at top of `evaluate()`, asserted-blocking polarity, naming per the
  cross-stage discipline).
- GPRF-port LDST classification: exclude accum-destined LDST results
  (`is_ldst(s) && current_has_result() && !current_result_writes_accum()`) — so a
  `SHLDA` result is never mistaken for a GPRF load. (`first_fixed_with_result()`
  already excludes accum-destined fixed results, which now means the ACCUM unit is
  excluded from the GPRF fixed scan.)
- Replace the old "drain every accum-destined source" block (lines 174–199) with a
  two-source single-port lattice mirroring the GPRF one:
  - `accum_ldst` = the LDST source with an accum-destined result (the
    `SharedMemoryUnit`); `accum_fixed` = the `get_type()==ACCUM` source with a
    result (the ACCUM unit).
  - If `accum_ldst` present: it wins (exempt; drains via its release wire). If
    `accum_fixed` also present → `accum_writeback_stall_.drive(true)` and
    `stats_.accum_writeback_preempted_cycles++`.
  - Else if `accum_fixed` present **and** `!writeback_stall_.value()` (the ACCUM
    unit honors the global stall, so don't drain a globally-frozen unit that will
    re-present): drain it.
  - Either drain clears the accumulator pending bit at `accum_index`.

### ACCUM unit, OperandCollector, WarpScheduler — the back-pressure chain

- **`accum_unit.cpp` `commit()`** — gate becomes
  `if (next_writeback_stall() || next_accum_writeback_stall()) return;`.
- **`operand_collector.{h,cpp}`** — add `Wire<bool> collector_stalled_` +
  `bool next_collector_stalled() const`. In `evaluate()` compute
  `stalled = next_writeback_stall() || (next_accum_writeback_stall() &&
  current_output_targets_accum)`, drive the wire, and use the same condition to gate
  `commit()` (the existing global-stall early-return generalizes). "Targets accum"
  = the held `instr_.next()` / current output decode has `target_unit==ACCUM`.
- **`warp_scheduler.{h,cpp}`** — add an operand-collector back-pointer
  (`set_operand_collector`) wired in `timing_model.cpp`. The existing global-stall
  early-return is unchanged. In the issue path, before selecting/issuing a warp,
  if `opcoll_->next_collector_stalled()` is set, skip issuing this cycle (record
  `COLLECTOR_STALL` diagnostics) while still running the top-of-evaluate
  bookkeeping. Do **not** early-return (bitmap_head must advance).

### Scheduler shared-FIFO gate

- **`warp_scheduler.cpp`** — extend `issue_is_shared` to include
  `SHARED_LOAD_ACCUM` / `SHARED_STORE_ACCUM` so they gate against the shared-memory
  FIFO. SHLDA sets `set_accum_pending` (via `writes_accum`); SHSTA's `reads_accum`
  is covered by the existing accum RAW check. Neither reserves a bitmap slot (LDST
  target).

### Stats

- **`stats.h`/`.cpp`** — `accum_writeback_preempted_cycles` counter (report + JSON).

---

## Documentation (trigger-table obligations)

- **`gpu_architectural_spec.md`**: §2.2 / §4.6 — VDOT8 is now its own `ACCUM`
  execution unit (separate DSPs); MULTIPLY is `MUL`-only. §2.2.1 — MOV_G2A now
  executes on the ACCUM unit (latency 3→5); MOV_A2G stays on the ALU. §2.4 —
  SHLDA/SHSTA encoding + GPR-only addressing. §4.3 — accumulator writeback bitmap
  removed; the local `accum_writeback_stall` back-pressure chain (collector
  conditional freeze + issue gate). §4.7 — accumulator port is a two-source
  local lattice (SHLDA > ACCUM unit), decoupled from the global stall; the ACCUM
  unit honors the global stall but the SHLDA source is exempt. §5.7 — SharedMemory
  unit can present accum-destined loads (never x0-dropped). §7.1 / §8 — accumulator
  file now also written by SHLDA; pending set by SHLDA, checked by SHSTA.
- **`perf_sim_arch.md`** — new `accum_unit.{h,cpp}`; changed responsibilities of
  `MultiplyUnit`, `ALUUnit`, `WritebackArbiter`, `OperandCollector`, `WarpScheduler`,
  `SharedMemoryUnit`.
- **`trace_and_perf_counters.md`** — `WAIT_UNIT_ACCUM`, `WAIT_COLLECTOR`,
  `accum_stats`, `accum_writeback_preempted_cycles`.
- **`timing_discipline.md`** — new local backward wires `accum_writeback_stall`
  (arbiter → ACCUM unit / collector / scheduler) and `collector_stalled`
  (collector → scheduler); ACCUM unit honors the global stall, SharedMemoryUnit
  remains exempt. Update the per-boundary inventory; keep `timing_naming_lint` green.
- **`README.md` / `onboarding.md`** — note the new ACCUM execution unit and the
  SHLDA/SHSTA instructions in the ISA/feature listing.
- **`AGENTS.md`** — Project Structure is directory-level; no new top-level dir, so
  no change expected (new source files are registered in `perf_sim_arch.md`).

## Tests — `sim/tests/`

- **Split (Phase 1):** decode of VDOT8/MOV_G2A now target `ExecUnit::ACCUM`; an
  `AccumUnit` unit test (pipelined accept→writeback on the accum port, MOV_G2A and
  VDOT8 both retire there); MULTIPLY no longer accepts VDOT8; ALU no longer writes
  the accumulator; MOV_G2A end-to-end latency is now the VDOT depth.
- **Decoupled stall (Phase 2):** SHLDA accum result + ACCUM-unit result same cycle ⇒
  SHLDA drains, `accum_writeback_stall` asserts, ACCUM unit holds and drains next
  cycle; the operand collector freezes **only** when holding an ACCUM op; a non-ACCUM
  op in the collector flows through unfrozen; the GPRF-side units and `bitmap_head_`
  are unaffected (assert a DIVIDE iteration / MUL pipeline keeps advancing through
  an accum-port preemption). Confirm a `SHLDA` to acc index 0 is not dropped.
- **acc⇄shmem round-trip:** SHSTA an accumulator to scratchpad, SHLDA back to a
  different accum index, verify per-lane equality; SHSTA RAW-stalls on a pending
  accumulator.
- Full regression green.

## Verification

1. `cmake -B build && cmake --build build -j8`.
2. `ctest --test-dir build` — new tests + full regression.
3. `tools/lint_timing_naming.py` (CTest `timing_naming_lint`) green; regenerate and
   confirm `signal_diagram_ast_snapshot` after adding `AccumUnit` to the diagram
   tools.
4. `bash ./tests/run_workload_benchmarks.sh --build-dir build` — no regression;
   `python3 tools/bench_compare.py --baseline <pre-change ref>` to confirm VDOT8/
   matmul timing is unchanged by the split (clear `tools/.bench_history.db` first
   per the known dirty-cache caveat).

## Commit strategy

Two atomic commits (each bundling its code + doc + test updates): (1) the unit
split, (2) SHLDA/SHSTA + the decoupled stall. Each leaves the suite green.
