# Plan: Replace VDOT8 with a Weight-Stationary Systolic-Array Tensor Core (SMEM-fed, TMEM-backed)

## Context

Today the core matmul arithmetic primitive is **VDOT8** — a packed INT8×INT8→INT32
dot-product-accumulate instruction running on a dedicated, fully-pipelined **ACCUM unit**
that writes a per-lane **16-entry accumulator file** (spec §2.2, §4.6, §7.1, §8). Kernels
hide its latency by interleaving 8 independent accumulator chains in the inner loop.

We are pivoting the matmul datapath to a **16×16 weight-stationary systolic array** fed
directly from shared memory, accumulating into a new SM-global **Tensor Memory (TMEM)**.
This supersedes the earlier 8×8 output-stationary / per-warp-TMEM draft of this plan in
full — the dataflow, ISA, memory structures, and hazard model below replace it.

**Decisions locked with the user:**

1. **Weight-stationary dataflow.** `C[N×16] = A[N×K] · B[K×16]` with the weight tile **B**
   (K=16 × M=16) resident in the array. Activations **A** stream in row-by-row; one INT32
   output row of C exits per cycle (after pipeline skew). **K and M are fixed at the array
   dimension (16)**; N — the number of streamed activation rows — is the future variable
   dimension. **v1 fixes N=16 (square tiles only).**
2. **Weight load via row broadcast:** weight rows are presented on a bus to all array rows,
   one row latched per cycle via per-row enables — 16 cycles to load a tile. Activations
   begin streaming **one cycle after the first weight row lands**, riding the diagonal
   wavefront.
3. **Double-buffered weights, bubble-free back-to-back tiles.** Each PE holds two weight
   slots and switches buffers as the diagonal wavefront passes. Tile *n+1*'s weights stream
   into the back buffer while tile *n*'s activations stream — **no bubbles between tiles in
   v1** (this is not deferred).
4. **Inputs exclusively from shared memory.** Steady state consumes 16 B/cyc of activations
   (SMEM channels 0–15) + 16 B/cyc of weights (channels 16–31) = 32 B/cyc of the 128 B/cyc
   SMEM bandwidth. v1 assumes a conflict-free SMEM layout (no bank-conflict modeling on the
   stream). While streaming, the streamer **owns SMEM exclusively** (blocks reads AND
   writes) with **absolute priority, no yielding between tiles**; the scheduler keeps
   issuing non-SMEM instructions. SHLD/SHST starvation under long multiply waves is an
   accepted, documented characteristic (future fix: async global→SMEM writes — out of scope).
5. **TMEM (Tensor Memory):** output-only, **SM-global** (single thread block; all warps
   share one address space). **32 banks (columns) × 32-bit**, parameterizable rows,
   **default 128 rows = 16 KB** (= `MAX_WARPS × 16`; the 12-bit immediate gives headroom to
   4096 rows). Column ↔ lane is a fixed 1:1 map for TMEM↔GPRF/SMEM moves. The array's
   16-wide output rows write the **lower or upper 16-column half**, selected by the TMMA
   encoding.
6. **TMEM data flow:** SMEM→TMEM load **overwrites** (init/bias); array output **always
   accumulates** (`+=`); TMEM→GPRF read is the **only** read-out path (epilog:
   TMEM → registers → global store or SHST). **The TMEM→SMEM path does not exist.** A
   full-row TMEM-zero op avoids staging zeros through SMEM.
7. **Orchestration — async multi-outstanding.** No per-warp limit: a warp may have
   **multiple tensor ops outstanding**, tracked by a **per-warp outstanding counter**. The
   orchestrator queues **every TMEM-writing op** (TMMA, TMEMLD, TMEMZ) in **one FIFO**
   (parameterizable depth, default `2 × MAX_WARPS` = 16) — the orchestrator is the **sole
   TMEM writer**, so a warp's TMEM writes retire in program order for free. Issue applies
   **backpressure when the FIFO is full** (cloned from the LDST FIFO-occupancy gate).
   Completion is **asynchronous**, decrementing the issuing warp's counter via a backward
   wire. **TMEMRD** — the only TMEM op *not* in the FIFO — **auto-interlocks**: it stalls
   at issue while its own warp's counter is nonzero (hardware interlock; keeps sim behavior
   honest vs the RTL for same-warp code). A new **TWAIT** instruction stalls the issuing
   warp until its counter reaches zero — the producer-side flush for cross-warp handoff via
   plain **BARRIER** (TWAIT → BARRIER → consumers read). There is **no tensor barrier**;
   BARRIER is unchanged; cross-warp races remain software's responsibility (SMEM precedent).
8. **VDOT8 removed entirely** — delete VDOT8 / MOV_G2A / MOV_A2G, the ACCUM unit, the
   accumulator file, and **delete (not retarget) SHLDA/SHSTA**. SHLD/SHST unchanged. All
   matmul/GEMV kernels are rewritten. Datatypes unchanged: INT8×INT8→INT32.

**Throughput (motivates the design):** steady state, one 16×16×16 tile (4096 MACs) completes
every 16 cycles = **256 MAC/cyc (512 int-ops/cyc) at full PE utilization**, vs VDOT8's
128 MAC/cyc pipelined peak and ~64 MAC/cyc realistic single-issue ceiling. With
multi-outstanding issue, **a single warp can keep the array saturated** by chaining TMMAs —
full tensor throughput no longer depends on warp count. The A/B benchmarks are expected to
show a **speedup**. First-tile fill (~17 cycles of weight skew) is paid once per idle→busy
transition, then amortized.

This document is a **plan only** — it modifies no code. It specifies the spec changes, the
codebase change map, the critical timing-discipline risks, and a sequenced execution order.

---

## 1. Target microarchitecture

- **Array scope: one SM-wide shared 16×16 array** (256 INT8 MACs — matches the FPGA budget;
  today's ACCUM unit already instantiates 128 INT8 multipliers). Contended by all resident
  warps through the orchestrator FIFO; latency hidden by warp switching (Principle #4) or by
  a single warp chaining multiplies.
- **Tensor orchestrator (the TENSOR unit):** a front-end FIFO (default depth 16) holding
  every queued TMEM-writing op from all warps in arrival order. The head op executes:
  a TMMA's weight stream begins as soon as the back weight buffer and the SMEM stream port
  are free, its activation stream follows; a TMEMLD is a **single full-bandwidth 32-word
  SMEM read** by the streamer, written to its TMEM row; a TMEMZ is a 1-cycle row clear.
  Each completion (last output row / row write committed) fires the backward
  **counter-decrement** for the issuing warp. Completions are serialized through the single
  FIFO head, so at most one decrement per cycle. The FIFO is finite and **issue gates on
  its occupancy** (LDST-gate pattern with scheduler-side in-flight accounting — this
  subsumes the issue→FIFO travel window).
- **SMEM streamer:** owns the SMEM read/write port while a stream is active. Arbitration
  vs. the `SharedMemoryUnit`: streamer has absolute priority but waits for an in-flight
  shared access to finish draining before taking ownership; queued `shared_mem_fifo_`
  entries wait until the streamer releases (which, under a full FIFO of back-to-back tiles,
  can be hundreds of cycles). Address generation is internal to the streamer
  (base + 16 B × cycle for tile streams; one 32-word burst for TMEMLD).
- **Timing-model shape:** the array itself is modeled as occupancy accounting (weight
  stream 16 cyc overlapped with previous activation stream 16 cyc; output row *r* of
  multiply *m* commits at a fixed skew after its activation row enters). Per the
  timing-models-match-target-RTL principle, no per-PE state is simulated — the functional
  model computes the full tile at issue; the timing model schedules stream slots and the
  completion events.
- **Occupancy:** steady state = 16 cycles/tile (stream-limited). Idle-start = 1 (first
  weight row) + 16 (weight rows overlap activation skew) + ~16 ≈ 33 cycles to first
  completion; exact constants derived in the spec phase and mirrored in
  `timing_reference_traces.md`.

---

## 2. New ISA (replaces VDOT8 / MOV_G2A / MOV_A2G / SHLDA / SHSTA)

All warp-uniform; register operands are read from **lane 0** (kernel_cc uniformity
contract). Encodings reuse the freed `custom-0` space (VDOT8/MOVs deleted) and the freed
`custom-2`/`custom-3` `funct3=0x3` slots (SHLDA/SHSTA deleted); exact funct assignments are
a spec-phase detail.

| Instr | Format | Operands | Semantics |
|-------|--------|----------|-----------|
| **`TMMA.LO` / `TMMA.HI`** | I-type, custom-0 | `rs1` = activation SMEM base (GPR), **`rd` field = weight SMEM base (GPR, read as a source)**, `imm12` = TMEM base row | Enqueue one 16×16×16 multiply: stream B then A from SMEM; output row *i* **accumulates** into TMEM row `imm+i`, lower (`LO`) or upper (`HI`) 16-column half. No GPRF write; off-arbiter; async completion; increments the warp's outstanding counter. |
| **`TMEMLD`** | I-type, custom-2 (freed 0x3 slot) | `rs1` = SMEM byte address (imm NOT added), `imm12` = TMEM dest row | **Overwrite** one full 32-column TMEM row from 32 consecutive SMEM words (lane↔column 1:1). **Enqueued in the orchestrator FIFO** (targets TENSOR, not LDST); the streamer performs the read. Increments the counter. |
| **`TMEMRD`** | I-type | `imm12` = TMEM source row, `rd` = **real GPRF destination** | Read one full TMEM row into all 32 lanes (1:1). Fixed-latency op with an ordinary GPRF writeback + bitmap slot — follows the MOV_A2G-on-ALU precedent (ALU-adjacent path with a TMEM read port). **Auto-interlock:** stalls at issue while the issuing warp's outstanding counter is nonzero (it is the only TMEM op outside the FIFO's program-order guarantee). |
| **`TMEMZ`** | I-type | `imm12` = TMEM row | Zero one full row. Enqueued in the orchestrator FIFO; increments the counter. Full-row only: tiles packed LO/HI into the same rows cannot zero independently — don't share rows, or init via `TMEMLD`. |
| **`TWAIT`** | I-type | `imm12` = wait threshold (**v1: must be 0**; nonzero reserved for future `wait_group(N)`-style partial waits) | Issue-stage gate: the issuing warp is ineligible while its outstanding counter > `imm`. Per-warp only — no cross-warp rendezvous. Cross-warp handoff = `TWAIT` (producer flush) + plain `BARRIER`. |

- **Encoding notes:** I-type has no `rs2` field, so the weight base reads through the **`rd`
  field** — a decode/operand-collector **field mux over the existing two read ports** (no
  third port, no extra opcoll cycle; rd is a *source* here, so the scoreboard treats it as
  RAW, not WAW). The 12-bit immediate is the full TMEM row index. LO/HI and the future
  **"reuse resident weights"** flag (skip the B stream when consecutive tiles share
  weights — halves SMEM traffic; deferred, but the funct space reserves it) come from
  funct3/funct7 variants.
- **Immediate-only TMEM addressing — kernel consequence:** with both read ports consumed by
  the SMEM bases, the TMEM row cannot be computed at runtime. Per-warp output regions
  therefore require **warp_id-selected code paths** (inter-warp divergence is allowed; only
  intra-warp uniformity is contracted), and the natural cooperative pattern is **split-K**:
  all warps accumulate different K-slices into the *same* TMEM rows, synchronized by
  TWAIT + BARRIER before the epilog reads.

---

## 3. Spec change map (`/workspace/resources/gpu_architectural_spec.md`)

| Section | Action |
|---------|--------|
| §1 Overview | ISA summary: "VDOT8 packed dot-product" → "weight-stationary systolic tensor core (SMEM-fed, TMEM-backed, async multi-outstanding)". |
| **§2.2** VDOT8 extension | **Rewrite** as "Tensor Core": dataflow (weight-stationary, row broadcast + enables, diagonal wavefront, double buffering), TMMA/TMEMZ encodings and semantics, warp-uniform lane-0 operand convention, the async outstanding-counter model, per-tile overflow analysis (wrapping INT32, tile-granular headroom). |
| §2.2.1 Accumulator moves | **Remove** MOV_G2A/MOV_A2G; replace with TMEMLD/TMEMRD/TMEMZ. |
| §2.4 Shared mem access | **Delete** SHLDA/SHSTA rows (freed `funct3=0x3` → TMEMLD, which routes to TENSOR, not LDST). SHLD/SHST unchanged. Document the streamer's exclusive-ownership window and its effect on the shared path. |
| §2.5 Barrier | BARRIER unchanged. Add **TWAIT** (per-warp issue-stage gate on the outstanding counter; imm threshold, v1 = 0, nonzero reserved). |
| §3 Warp/thread config | "Accumulator regs 16×32-bit" → TMEM row (32 banks × `tmem_rows`, default 128 = 16 KB); note the per-warp outstanding counter. |
| §4.3 Warp scheduler | Replace the accumulator-pending bullet with: the **per-warp outstanding counter** (incremented at TMMA/TMEMLD/TMEMZ issue; decremented by the async backward wire); the **tensor-FIFO occupancy gate** (LDST-gate clone with in-flight accounting; new stall reason `WAIT_TENSOR_FIFO_FULL`); the **TMEMRD auto-interlock**; the **TWAIT gate**. No unit-busy poll and no travel window for tensor ops. |
| §4.4 Operand collection | Remove the VDOT8 bullet; add the **rd-field source mux** (TMMA reads rs1 + rd-field on the existing two ports, 1 cycle; lane-0 value convention). |
| §4.5 Dispatch | Unit-group list: ACCUM → TENSOR (orchestrator). |
| **§4.6** Execution units | **Replace ACCUM row** with **TENSOR**: single FIFO of all TMEM-writing ops (default depth 16, issue-gated on occupancy), SMEM streamer with exclusive ownership + absolute priority, double-buffered array occupancy model, async completion → counter decrement, TMEMRD as the fixed-latency read path. Add a §4.6.x microarchitecture subsection (weight bus/enables, wavefront, buffer switch, steady-state 16-cyc/tile; first-tile fill constants; TMEMLD/TMEMZ as degenerate FIFO ops). |
| §4.7 Writeback | TMMA/TMEMLD/TMEMZ present nothing at the arbiter — the orchestrator is the sole TMEM writer and writes it directly. **Delete the accumulator port entirely** (the two-source lattice AND the SHLDA-vs-ACCUM global-stall preemption from 387c2f2 — both sources are gone; the arbiter goes back to a single GPRF port). TMEMRD retires on the **GPRF port** with a normal bitmap reservation. |
| **§5.7** Shared memory | Add the **streamer ownership/arbitration contract**: absolute priority, waits for in-flight access, blocks reads and writes, `shared_mem_fifo_` backpressure unchanged, starvation characteristic documented. The SharedMemoryUnit has **no TMEM path** (SHLDA machinery deleted, nothing retargeted). |
| **§7.1** Accumulator file | **Rewrite** as "Tensor Memory (TMEM)": SM-global, 32 banks × 32-bit × `tmem_rows` (default 128), column↔lane map, LO/HI half writes, single writer (the orchestrator: array +=, TMEMLD/TMEMZ overwrite), reader (TMEMRD), zero-on-launch/reset, cross-warp races = program's responsibility via TWAIT+BARRIER (SMEM precedent). |
| §8 Scoreboard | Accumulator pending array → **one outstanding counter per warp** (width bounded by the FIFO depth): set/cleared as §4.3; gates TMEMRD (interlock) and TWAIT; a warp's TMEM *writes* need no scoreboard ordering at all — the single orchestrator FIFO retires them in program order by construction. |
| §6.6 Reset | Accumulator-file zero → TMEM zero on CTRL.RESET / launch; counters and FIFO cleared. |
| §9.1 / §10 / §11 | Core-compute framing: 256 MAC/cyc steady state, single-warp saturation, split-K + TWAIT/BARRIER pattern. Phase-1 exclusions: **variable N** (square tiles only), **TWAIT nonzero threshold (wait-groups)**, **reuse-resident-weights flag**, **async global→SMEM writes**, bank-conflict modeling on the stream. Confirm the new backward wires (counter decrement, streamer grant) conform to Principle #6. |
| Appendix A / B | Resolved-question entries (weight-stationary, dims, TMEM geometry/addressing, immediate-only consequence, multi-outstanding + TWAIT model, sole-writer FIFO, SHLDA/SHSTA deletion); update validation-contract counters. |

---

## 4. Critical timing-discipline risks (highest-risk pieces)

1. **Streamer ↔ SharedMemoryUnit SMEM ownership (new cross-stage edge — top risk).** A
   backward grant/busy wire pair between the orchestrator's streamer and the
   `SharedMemoryUnit`: the streamer requests ownership, waits for an in-flight shared
   access to drain, then holds it across tiles. Sketch both directions (forward "stream
   active" / backward "shared access draining") before coding, per Principle #6; the
   evaluate sweep must order the two units so the grant is same-cycle-consistent. No
   existing edge has this shape (the closest precedent is the arbiter's loser-holds wire).
2. **Async completion backward counter-decrement.** With all TMEM writers off-arbiter there
   is no arbiter-driven scoreboard clear; the orchestrator drives a **backward decrement
   wire at each op completion** (model on the gather buffer's `next_release_` /
   DivideUnit's `next_drain_`; ≤1 per cycle since completions serialize through the FIFO
   head). Same-cycle increment (issue) + decrement (completion) for one warp must compose
   in the staged `next_` value, and the wire must honor the global writeback-stall freeze
   discipline (`seed_next()`/gated-`commit()`) so a stalled cycle re-evaluates identically.
3. **Tensor-FIFO backpressure gate.** Now that the FIFO is not overflow-proof, the
   scheduler gates tensor-op issue on FIFO occupancy. This is a **clone of the existing
   LDST FIFO gate** (`warp_scheduler.cpp:280-296`): backward read of committed FIFO size +
   scheduler-side `tensor_issued_total_ − fifo_pushes` in-flight accounting, which subsumes
   the issue→accept travel window. Known pattern — medium risk only because it's new wiring.
4. **What got SIMPLER vs the previous drafts (assert this in review):** (a) the old
   two-queue ordering hazard is **eliminated by design** — the orchestrator is the sole
   TMEM writer, so a warp's TMEM writes cannot reorder; (b) there is no TBAR and no
   quiescence-vs-last-write race; (c) no divide-style busy gate or travel window beyond the
   standard FIFO accounting; (d) the TMEMRD interlock means same-warp read-after-multiply
   is correct in RTL exactly where the (functional-at-issue) simulator shows it correct.

---

## 5. Codebase change map

**Decode / types / ISA**
- `isa.h` — remove `FUNCT7_VDOT8/MOV_G2A/MOV_A2G`, `FUNCT3_SHA`; add TMMA.LO/HI, TMEMLD,
  TMEMRD, TMEMZ, TWAIT encodings.
- `types.h` — `ExecUnit::ACCUM` → `TENSOR` (keep last-before-NONE per `execution_unit.h:18-20`);
  `InstructionType`: remove `VDOT8/MOV_G2A/MOV_A2G/SHARED_*_ACCUM`, add
  `TMMA/TMEM_LOAD/TMEM_READ/TMEM_ZERO/TWAIT`; replace `NUM_ACCUM_REGS` with
  `TMEM_BANKS = 32` + config-driven rows.
- `trace_event.h` — `DecodedInstruction`: replace `reads_accum/writes_accum/accum_index`
  with tensor fields (tmem row imm, lo/hi flag, rd-is-source flag); `WritebackEntry`:
  delete `writes_accum/accum_index` and the accum leg of `route_dest` (no TMEM writebacks
  exist — TMEMRD is an ordinary GPRF entry).
- `decoder.cpp` — replace the VDOT8/MOV and SHLDA/SHSTA decode blocks; TMMA decodes
  rd-field as source #2 (`num_src_regs=2`, `has_rd=false`); TMEMLD targets **TENSOR** (not
  LDST — it never touches the AGU); TMEMRD has a real rd; TWAIT decodes like BARRIER
  (SYSTEM/issue-consumed) with the threshold immediate.

**Functional model + TMEM storage**
- **New** `functional/tensor_memory.h` (`FunctionalTensorMemory`) replacing
  `accumulator_file.h` — **global** `tmem[rows][32]`, `load_row/read_row/accumulate_row/zero_row/reset`.
- `functional/alu.cpp` (or new `functional/tensor_core.cpp`) — remove `execute_vdot8`; add
  the 16×16×16 weight-stationary tile-matmul reference math (reads A/B from functional
  shared memory at the lane-0 base addresses, accumulates C rows into TMEM).
- `functional_model.cpp` — `accum_file_` → `tmem_`; TMMA/TMEMLD/TMEMRD/TMEMZ cases; TWAIT
  is a functional no-op (issue-gate only, like BARRIER); reset clears `tmem_`.

**Timing tensor orchestrator (core change)**
- **New** `timing/tensor_unit.{h,cpp}` replacing `accum_unit.{h,cpp}` — orchestrator:
  `RegFifo` of queued TMEM-writing ops (depth `tensor_fifo_depth`, default 16), streamer
  state machine (weight/activation stream slots, double-buffer occupancy, TMEMLD burst,
  TMEMZ clear), per-completion backward counter-decrement wire, committed-occupancy
  accessor for the scheduler gate, SMEM ownership request wire.
- `timing/shared_memory_unit.*` — grant/hold handshake with the streamer **only**; delete
  the entire accumulator-writeback path (`is_shared_load_accum`, accum-port presentation) —
  nothing is retargeted.
- `timing/scoreboard.h` — `pending_accum[..][NUM_ACCUM_REGS]` → `outstanding_tensor[warp]`
  counter (same `Reg` discipline; width bounded by `tensor_fifo_depth`).
- `warp_scheduler.{cpp,h}` — `is_scoreboard_clear`: TMEMRD interlock (counter nonzero →
  ineligible); issue path: tensor-FIFO occupancy gate cloned from the LDST gate
  (`tensor_issued_total_` in-flight accounting, new `WAIT_TENSOR_FIFO_FULL` outcome);
  counter increment at TMMA/TMEMLD/TMEMZ issue; TWAIT consumed at issue (BARRIER-style,
  never dispatched) gating on `counter > imm`; delete the ACCUM special-case comments;
  TMEMRD reserves a normal GPRF bitmap slot.
- `operand_collector.cpp` — rd-field source mux (gather source #2 via the rd field when the
  decode flag is set).
- `execution_unit.h` — registry tables: `ACCUM`→`TENSOR` (offset 0, no iteration latency —
  the orchestrator self-schedules); TMEMRD's fixed offset added where its host unit lives;
  **delete `current_result_writes_accum()`** (no accum/TMEM port sources remain).
- `writeback_arbiter.{h,cpp}` — **delete the accumulator port entirely**: the two-source
  lattice, the SHLDA-vs-ACCUM preemption, and its global-stall path (387c2f2's machinery).
  Back to a single GPRF port; TMEMRD retires there as an ordinary fixed-latency source.
- `timing_model.cpp` — construction/registration/wiring/evaluate-order (arbiter →
  orchestrator → shared-memory unit → … per the sweep-order needs of §4), drain queries
  (pipeline_drained includes FIFO + streamer + nonzero counters), trace reads.
- `config.h` — `tensor_array_dim` (default 16; K=M=array_dim, v1 N=array_dim),
  `tmem_rows` (default 128), `tensor_fifo_depth` (default `2 × MAX_WARPS` = 16),
  `validate()` (rows ≤ 4096 for imm12; banks fixed 32).

**kernel_cc + kernels**
- `gpu.h` — remove `vdot8/gpu_g2a/gpu_acc_zero/gpu_a2g/gpu_shlda/gpu_shsta`; add
  `gpu_tmma_lo/hi(a_base, b_base, tmem_row_imm)`, `gpu_tmem_load/read/zero`, `gpu_twait()`;
  rewrite the header truth-comment (warp-uniform lane-0 operands, immediate TMEM rows,
  async multi-outstanding + TWAIT/BARRIER handoff, split-K pattern, inter-warp divergence
  allowed for region selection).
- `kernel_cc/examples/matmul_shared_kernel.c`, `gemv_kernel.c` + the three `.S` kernels —
  rewrite: stage A/B tiles into SMEM (conflict-free layout), `TMEMZ`/`TMEMLD` init, chained
  TMMAs per K-loop (no per-warp serialization — keep the FIFO fed), `TWAIT` + `BARRIER` at
  the K-loop/epilog boundary, `TMEMRD` epilog to global. **Immediate-only TMEM rows force
  warp_id-branched region selection or split-K — re-derive the tiling around this.
  Substantial, risky.** GEMV is expected to be inefficient (N=1 vs fixed 16-row tiles) —
  **accepted for v1**; variable-N is the future fix.

---

## 6. Tests, benches, stats/trace

- **Benches:** host INT8 GEMM references and result-compares **stay** (the oracle is
  primitive-agnostic); kernel binaries, tile-shape constraints (multiples of 16), and
  counters read all change. Entry points (`tests/run_workload_benchmarks.sh`,
  `tools/bench_compare.py`) stay.
- **Sim unit tests:** `test_accumulator_file.cpp` → `test_tensor_memory.cpp`; update
  decoder/scoreboard/scheduler/opcoll/shared-memory/arbiter/latency/integration/
  reference-trace tests (anything asserting ACCUM offset-5, accum-port preemption, or
  accum-pending). **New:** `test_tensor_orchestrator.cpp` (FIFO order across warps,
  multi-outstanding counters, async decrement), `test_tensor_backpressure.cpp` (FIFO-full
  gate + in-flight accounting, cloned from the LDST-gate tests), `test_twait_interlock.cpp`
  (TWAIT threshold gate; TMEMRD auto-interlock; TWAIT+BARRIER producer/consumer handoff),
  `test_smem_stream_arbitration.cpp` (ownership handshake, in-flight drain, starvation
  window). Register in `sim/tests/CMakeLists.txt`.
- **Stats/trace:** remove `accum_stats`/`accum_writeback_preempted_cycles`; add
  `tensor_mma_count`, `tensor_tile_cycles`, `tensor_fifo_occupancy` histogram,
  `tensor_fifo_full_stall_cycles`, `tensor_stream_smem_blocked_cycles`,
  `twait_stall_cycles`; ACCUM trace track → TENSOR (orchestrator + stream phases);
  `WAIT_UNIT_ACCUM` → tensor wait reasons (`WAIT_TENSOR_FIFO_FULL`, `WAIT_TWAIT`,
  `WAIT_TMEM_INTERLOCK`).

---

## 7. Documentation updates (trigger-table walk)

| Doc | Why |
|-----|-----|
| `resources/gpu_architectural_spec.md` | Changed ISA/pipeline/exec-unit/memory/scoreboard behavior (§3 map). |
| `resources/perf_sim_arch.md` | Files renamed/added (`accumulator_file`→`tensor_memory`, `accum_unit`→`tensor_unit`) + SharedMemoryUnit responsibility change. |
| `resources/trace_and_perf_counters.md` | New `Stats` fields, TENSOR track, wait-reason changes. |
| `resources/kernel_cc_programming_model.md` | Accumulator/intrinsics model → SMEM-staged tiles, TMMA/TMEM ops, async outstanding + TWAIT/BARRIER handoff, split-K pattern, immediate-row consequence. |
| `resources/timing_discipline.md` | Canonical-unit list ACCUM→TENSOR; add the new backward wires (counter decrement, streamer grant, FIFO-occupancy read) to the signal inventory; note the **deleted** accum-port preemption edge and accumulator port. |
| `resources/cpp_coding_standard.md` | New cross-stage accessors follow the naming rules; `lint_timing_naming.py` stays green. |
| `resources/timing_reference_traces.md` | Replace ACCUM/VDOT8 traces with: first-tile fill, steady-state 16-cyc/tile, chained-TMMA single-warp saturation, FIFO-full backpressure, stream-blocked SHLD, TWAIT release (feeds `test_reference_traces.cpp`). |
| `resources/onboarding.md`, `README.md`, `.claude/CLAUDE.md` (=`AGENTS.md`) | Architecture-at-a-glance names VDOT8 — update to the tensor core. |
| `UNTESTED.md` | Add/remove entries as targeted tests lag/land. |
| Lint/diagram | `timing_naming_lint` + `signal_diagram_ast_snapshot` stay green (rename + new accessors propagate). |

---

## 8. Implementation sequencing (regression-as-contract checkpoints)

1. **Spec first** — rewrite per §3; pin the encoding functs, first-tile latency constants,
   and the streamer handshake. *(docs only)*
2. **Enums / decode / functional + TMEM** — `types.h`, `isa.h`, `trace_event.h`,
   `decoder.cpp`, `tensor_memory.h`, `functional_model.cpp`. **Checkpoint:** functional
   GEMM correct via the new ops; `test_tensor_memory` + `test_decoder` green.
3. **Orchestrator + counters + SMEM arbitration** — `tensor_unit.*`, `scoreboard.h`,
   `shared_memory_unit.*` handshake, `warp_scheduler.*` (gates + TWAIT),
   `operand_collector.cpp`, `timing_model.cpp`. **Highest risk (§4.1/4.2).** **Checkpoint:**
   `test_tensor_orchestrator`, `test_tensor_backpressure`, `test_twait_interlock`,
   `test_smem_stream_arbitration` green; timing lint passes.
4. **Writeback/ports simplification** — delete the accumulator port + preemption lattice,
   TMEMRD GPRF path. **Checkpoint:** `test_writeback_arbiter_dual_ldst`,
   `test_shared_memory_*` green.
5. **Kernels + intrinsics** — `gpu.h`, the three `.S` kernels, the two `.c` kernels.
   **Checkpoint (the big gate):** `tests/run_workload_benchmarks.sh` matmul/GEMV correct.
6. **Benches/tests cleanup + reference traces** — counters, tile constraints, remaining
   unit tests, CMake; re-derive `timing_reference_traces.md`. **Checkpoint:** full Catch2
   suite green; `tools/bench_compare.py` vs pre-pivot baseline. **Expectation: a matmul
   speedup consistent with the 256-vs-~64 MAC/cyc model (chained TMMAs keep the FIFO fed);
   a GEMV regression is expected and accepted (N=1 on fixed 16-row tiles).**
7. **Docs** — walk the §7 trigger table; lints + diagram snapshot green.

---

## 9. Reuse / precedents (don't reinvent)

- **LDST FIFO-occupancy gate** (`warp_scheduler.cpp:280-296`) — the exact pattern for the
  tensor-FIFO backpressure gate (committed-size backward read + issued-total in-flight
  accounting; subsumes the travel window).
- **DivideUnit completion FIFO** — the RegFifo shape for the orchestrator queue;
  `next_drain_`/`next_release_` for the backward counter-decrement wire.
- **BARRIER issue-consumed handling** (`warp_scheduler.cpp` barrier block) — TWAIT is
  consumed at issue the same way (never dispatched, no writeback), gating on the warp's own
  counter instead of the arrival broadcast.
- **MOV_A2G-on-ALU** — the precedent for TMEMRD as a fixed-latency side-file read with an
  ordinary GPRF writeback.
- **Loser-holds / grant wires in the arbiter** — the nearest precedent for the
  streamer↔SharedMemoryUnit ownership handshake.
- **`FunctionalAccumulatorFile`** — storage-class shape only (TMEM is global, not per-warp).

---

## 10. Open sub-decisions (spec-phase; recommended defaults)

- **Funct assignments** for TMMA.LO/HI, TMEMLD/TMEMRD/TMEMZ, TWAIT within custom-0/2/3.
- **First-tile latency constants** (weight-bus cycle accounting, output skew) — derive in
  the spec, mirror in reference traces.
- **TMEMRD host unit:** ALU with a TMEM read port (MOV_A2G precedent) vs. a small dedicated
  path presenting at the GPRF port. *Recommend: ALU precedent.*
- **Counter width / FIFO depth relation:** counter saturates at `tensor_fifo_depth` by
  construction (backpressure caps total in-flight); assert, don't size beyond it.
- **Streamer release granularity:** strictly at FIFO-empty vs. per-tile re-arbitration.
  *Locked: absolute priority, no yielding (starvation accepted; async global→SMEM writes are
  the future fix).*

---

## 11. Verification

- **Build:** `cmake -B build && cmake --build build -j8`.
- **Unit tests:** `ctest --test-dir build` — all Catch2 green, including the four new tensor
  tests (§6) and the updated decoder/scoreboard/scheduler/arbiter/reference-trace tests.
- **Lints/diagram:** `ctest --test-dir build -R "timing_naming_lint|signal_diagram_ast_snapshot"`.
- **Functional correctness (the contract):** `bash ./tests/run_workload_benchmarks.sh
  --build-dir build` — matmul, matmul_shared, gemv (+ `_cc` ports) correct vs host INT8
  references on fixed and DRAM backends; consume `RESULT`/`SUMMARY` lines.
- **Performance delta:** clear `tools/.bench_history.db` first (memory note — phantom deltas
  on uncommitted trees), then `python3 tools/bench_compare.py --baseline <pre-pivot-ref>`;
  judge against the §8.6 expectations (matmul up, GEMV down).

---

## 12. Risk summary

1. **Streamer↔SharedMemoryUnit ownership handshake** — a novel cross-stage edge with no
   direct precedent. *Mitigation: design both wire directions in the spec first; dedicated
   arbitration test.*
2. **Counter accounting under stalls** — same-cycle increment+decrement composition and the
   writeback-stall freeze must re-evaluate identically. *Mitigation: staged-`next_`
   discipline; targeted counter tests including stall cycles.*
3. **Kernel rewrite under immediate-only TMEM rows** — warp_id-branched regions / split-K
   with explicit TWAIT placement is a new authoring pattern for this codebase.
   *Mitigation: host reference gates correctness; write the kernel_cc doc section before
   the kernels; the TMEMRD interlock catches missing same-warp waits by construction.*
4. **Missing-TWAIT cross-warp races** — invisible to the functional-at-issue simulator
   (same as SMEM races today). *Mitigation: document loudly in kernel_cc; the interlock
   covers the same-warp case in hardware; cross-warp remains the SMEM-precedent contract.*
5. **Functional↔timing tile mapping** — wrong A/B layout or lane-0 base convention surfaces
   as wrong GEMM results. *Mitigation: functional model (the oracle) lands in phase 2 with
   its own tile tests before any timing work.*
