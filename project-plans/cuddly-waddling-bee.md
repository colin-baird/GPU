# Decouple VDOT8 accumulation into a dedicated accumulator register file

## Context

VDOT8 reads **three** source registers — `rs1`, `rs2`, and `rd` as the accumulator
(`decoder.cpp:251-262`, `reads_rd=true`, `num_src_regs=3`). The register file has only
**2 read ports** (spec §7), so the operand collector serializes a 3-operand gather into
**2 cycles** (`operand_collector.cpp:13`). Worse, the operand collector is a single global
slot and its scheduler gate (`opcoll_cooldown_cycles_`, `warp_scheduler.cpp:370`) is
SM-wide: a VDOT8 issue blocks the *next* issue cycle for **all** warps. A steady VDOT8
stream — the entire INT8 matmul inner loop — is therefore capped at **0.5 issues/cycle
SM-wide**, even though the multiply pipeline accepts one per cycle. We leave a clean 2× on
the table on the most important kernel.

**Fix:** give VDOT8's accumulator its own home — a small (16-entry) per-lane
special-purpose accumulator register file, separate from the 32-entry GPRF. VDOT8's `rd`
field is *reinterpreted* to index this file; `rs1`/`rs2` still come from the GPRF (2 reads →
**1-cycle gather**). Adding a dedicated accumulator file is cheap on FPGA (a shallow
distributed-RAM RF with its own ports) and is the standard tensor-core/MAC pattern, far
cheaper than adding a 3rd GPRF read port (a full BRAM replica for one instruction).

**Outcome:** VDOT8 gathers in 1 cycle → cooldown 1 → issues 1/cycle, matching the multiply
pipeline, in the tiled-accumulator regime. We also take the second win the separate file
enables: VDOT8's accumulator write uses the accumulator file's own write port and stops
contending for the shared GPRF writeback port (the **writeback-arbiter bypass**).

**Decisions (from planning Q&A):** include **both** move directions (GPR→ACC and ACC→GPR);
place instructions as **custom-0 funct7 variants**; **include** the writeback-arbiter
bypass; **defer** DSP-cascade accumulator forwarding (so same-accumulator RAW still stalls,
unchanged from today).

## Design overview

New per-lane accumulator file: `NUM_ACCUM_REGS = 16`, indexed by the **low 4 bits** of the
normal 5-bit register field (bit 4 reserved / must-be-zero). Three instructions in custom-0
(opcode `0001011`):

| Instr | funct7 | Semantics | GPRF reads | Accum |
|-------|--------|-----------|-----------|-------|
| `VDOT8` (reinterpreted) | `0x00` | `acc[rd&0xF] += dot8(rs1, rs2)` | rs1, rs2 | reads+writes `rd&0xF` |
| `MOV_G2A` | `0x01` | `acc[rd&0xF] ← gpr[rs1]` | rs1 | writes `rd&0xF` |
| `MOV_A2G` | `0x02` | `gpr[rd] ← acc[rs1&0xF]` | — (writes rd) | reads `rs1&0xF` |

The accumulator file gets its **own** hazard tracking (a parallel pending array) and its
**own** writeback port. Forwarding is out of scope, so a back-to-back VDOT8 to the *same*
accumulator index stalls on the accumulator-file RAW chain exactly as a MUL chain does today.

## Changes by area

### 1. ISA / decoder
- **`sim/include/gpu_sim/types.h`**: add `NUM_ACCUM_REGS = 16`; add `InstructionType::MOV_G2A`, `MOV_A2G`.
- **`sim/include/gpu_sim/trace_event.h`** (`DecodedInstruction`): add `bool reads_accum=false`, `bool writes_accum=false`, `uint8_t accum_index=0`.
- **`sim/src/decoder.cpp`** (custom-0 case, `251-262`): split on funct7.
  - `VDOT8` (f7=0x00): set `num_src_regs=2`, `reads_rd=false`, **`has_rd=false`** (no GPRF write), `reads_accum=writes_accum=true`, `accum_index = d.rd & 0xF`.
  - `MOV_G2A` (f7=0x01): `num_src_regs=1`, `has_rd=false`, `writes_accum=true`, `accum_index = d.rd & 0xF`, `target_unit=ALU`.
  - `MOV_A2G` (f7=0x02): `num_src_regs=0`, `has_rd=true` (GPRF rd), `reads_accum=true`, `accum_index = d.rs1 & 0xF`, `target_unit=ALU`.
- **`sim/include/gpu_sim/isa.h`**: optional funct7 constants for the two move variants (reuse `OP_VDOT8`; no new opcode).

### 2. Functional model
- **New `sim/include/gpu_sim/functional/accumulator_file.h`**: `FunctionalAccumulatorFile`, backing `uint32_t accum_[MAX_WARPS][WARP_SIZE][NUM_ACCUM_REGS]`, with `read/write/reset` mirroring `FunctionalRegisterFile` (no r0 pinning — it's special-purpose).
- **`sim/include/gpu_sim/functional/functional_model.h`**: add member `FunctionalAccumulatorFile accum_file_` + accessor (next to `reg_file_`).
- **`sim/src/functional/functional_model.cpp`** `execute()` (`92-246`): in the lane loop, read `accum_val = reads_accum ? accum_file_.read(warp,lane,accum_index) : 0`. `VDOT8` → `execute_vdot8(rs1_val, rs2_val, accum_val)`. Add `MOV_G2A` (`result = rs1_val`) and `MOV_A2G` (`result = accum_val`) cases. After `evt.results[lane]=result`, route the write: **if `writes_accum`** → `accum_file_.write(warp,lane,accum_index,result)`; **else** the existing GPRF write (`237-242`). (`MOV_G2A` has `has_rd=false`, so the GPRF guard already skips it.)

### 3. Timing — accumulator hazards
- **`sim/include/gpu_sim/timing/scoreboard.h`**: extend `ScoreboardBits` with `bool pending_accum[MAX_WARPS][NUM_ACCUM_REGS]` (stays inside the single `Reg<ScoreboardBits>`, so it's auto-enrolled via the existing `register_state(&bits_)`). Add `current_accum_pending` / `set_accum_pending` / `clear_accum_pending` mirroring the GPRF trio (no r0 special-case).
- **`sim/src/timing/warp_scheduler.cpp`** `is_scoreboard_clear()` (`56-73`): add `if ((d.reads_accum || d.writes_accum) && scoreboard_->current_accum_pending(warp, d.accum_index)) return false;` (covers VDOT8 RAW+WAW, MOV_G2A WAW, MOV_A2G RAW). Issue site (`372-374`): add `if (scoreboard_ && d.writes_accum) scoreboard_->set_accum_pending(selected_warp, d.accum_index);`.

### 4. Timing — gather/cooldown cleanup (mostly auto-corrects)
With VDOT8 now `num_src_regs==2`, the 2-cycle gather machinery drops out — the code was written in anticipation of exactly this (see the "Drops out when opcoll becomes always-1-cycle" comments):
- **`operand_collector.cpp:13`**: the `num_src_regs==3 ? 2 : 1` branch is now never taken for VDOT8 → 1-cycle gather. The 2-cycle branch becomes dead; simplify to always-1.
- **`warp_scheduler.cpp`** `is_vdot8` (`329`), cooldown (`370`), offset arg (`331`): remove the `is_vdot8`/2-cycle-gather plumbing. Cooldown is now always 1 (a no-op gate) — remove the vestigial `opcoll_cooldown_cycles_` gate (`warp_scheduler.h:260-265`, decrement `121-123`, gate `284-288`, set `370`).
- **`execution_unit.h`**: delete the `is_vdot8 ? +1` block in `compute_issue_to_writeback_offset` (`125-127`); drop the `is_vdot8` parameter from both overloads and the `is_vdot8=true` arg in `compute_writeback_bitmap_len` (`146`). (Bitmap length is unchanged — DIVIDE still dominates.)

### 5. Timing — writeback-arbiter bypass
The accumulator file has its own write port, so VDOT8 accumulation must not consume the single shared GPRF writeback port.
- **`WritebackEntry`** (`execution_unit.h:157-166`): add `bool writes_accum=false`, `uint8_t accum_index=0`.
- **`multiply_unit.cpp` / `alu_unit.cpp`**: when building the entry for an accum-writing op, set `writes_accum`, `accum_index` from `decoded`, **and force `dest_reg=0`** so the GPRF clear path never fires for it.
- **`writeback_arbiter.cpp`** (`evaluate()`, clear at `131-136`): add a **second, independent accumulator writeback port**. Accum-destined results (`writes_accum`) are drained on this port — `clear_accum_pending(warp, accum_index)` — separately from, and in the same cycle as, the single-winner GPRF arbitration. GPRF writers are untouched. Net effect: a VDOT8 accum write and a GPRF writeback retire together (the bypass).
- **GPRF writeback-bitmap reservation**: VDOT8 reserves none automatically (`writes_back = has_rd && rd!=0` is now false). For the rare accum-port collision (VDOT8 from MULTIPLY vs MOV_G2A from ALU), mirror the existing `writeback_bitmap_` reservation with a small parallel accum bitmap (reuse `bitmap_slot` / `compute_writeback_bitmap_len` machinery), or resolve by priority + the existing writeback-stall discipline. **This is the one piece needing care** — keep it minimal and let regression confirm.
- Accum-clear timing = issue + MULTIPLY offset (`stages+2`), so same-accumulator RAW latency is ~unchanged (no forwarding).

### 6. Migration of existing VDOT8 users (breaking change)
Reinterpreting `rd` is a **semantic change**: `VDOT8 x5, x1, x2` now accumulates into `acc[5]`, not GPR `x5`. Every existing user must migrate to *init (MOV_G2A from x0) → accumulate → read out (MOV_A2G)*.
- `grep -rn "encode_vdot8\|VDOT8" sim/tests tests tools` and migrate each: decoder/functional/latency/scheduler unit tests, any `tests/synthetic` kernel, and the matmul benchmark kernels behind `tools/matmul_shape_sweep.py` / `roofline_matmul.py`.
- To **demonstrate the win**, ensure a matmul kernel uses **multiple independent accumulator indices** (register tiling). A single-accumulator kernel stays RAW-bound and will show no speedup — the gather/bypass fix only helps when independent VDOT8s issue back-to-back.

## Documentation (trigger table)
- **`gpu_architectural_spec.md`**: §2.2 VDOT8 reinterpretation + accumulator semantics; new subsection for the accumulator file and `MOV_G2A`/`MOV_A2G` encodings (follow the §2.2 encoding-table format); §4.4 operand collector (VDOT8 now 1 cycle); §4.7 writeback (accumulator-port bypass); §7 register file (add the accumulator file, note reserved funct7 space for future accum↔memory ops).
- **`perf_sim_arch.md`**: new `accumulator_file.h`; updated responsibilities for `decoder`, `functional_model`, `scoreboard`, `warp_scheduler`, `operand_collector`, `writeback_arbiter`, `execution_unit`.
- **`trace_and_perf_counters.md`**: new `InstructionType` labels in traces; the `OPCOLL_BUSY` scheduler diagnostic is removed with the cooldown gate — update the `Stats`/diagnostics catalog.
- **`README.md`, `resources/onboarding.md`**: brief note on the accumulator file + the VDOT8 accumulation model (user-visible new instructions).
- **`UNTESTED.md`**: add entries only if anything ships without targeted tests.

## Verification
- **Build:** `cmake -B build && cmake --build build -j8`.
- **Unit (`ctest`):**
  - *Decoder*: reinterpreted VDOT8 (`reads_accum`/`writes_accum`/`accum_index`, `num_src_regs==2`, `has_rd==false`), `MOV_G2A`, `MOV_A2G`.
  - *Functional*: round trip — `MOV_G2A` zero-init → N×`VDOT8` accumulate → `MOV_A2G` readout matches a reference dot product; 16-entry index masking; GPRF/accum isolation (`VDOT8 acc[3]` leaves GPR `x3` untouched).
  - *Latency* (`test_instruction_latency.cpp:301-304`, `test_timing_components.cpp:369-398`): VDOT8 operand-collect **1** cycle (was 2); issue→writeback offset == plain MUL (no +1).
  - *Hazards*: same-index back-to-back VDOT8 stalls until writeback; independent indices issue 1/cycle (the win); accum vs GPRF pending are independent.
  - *Bypass*: a VDOT8 accum write and a GPRF writeback retire the same cycle; the VDOT8-vs-`MOV_G2A` accum-port collision is handled.
- **Regression:** `bash ./tests/run_workload_benchmarks.sh --build-dir build` (consume `RESULT`/`SUMMARY`).
- **A/B:** `python3 tools/bench_compare.py --baseline HEAD` — **clear `tools/.bench_history.db` first** (dirty-tree collision). Expect matmul throughput improvement on the tiled-accumulator kernel; near-neutral elsewhere.

## Out of scope / future
- **DSP-cascade accumulator forwarding** — collapse same-accumulator RAW to 1/cycle; deferred per decision.
- **Direct accumulator↔shared-memory load/store**, routed through the existing LD/ST unit (not a private memory port), once shared memory lands. Reserve custom-0 funct7 space now.
