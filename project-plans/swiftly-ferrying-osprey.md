# Async Copy Engine: global→SMEM operand staging offload — Phased Plan (`swiftly-ferrying-osprey`)

## Context

Operand staging for the tensor array is entirely SIMT-mediated today: warps issue global
loads and `SHST`s (plus the cursor/swizzle address arithmetic around them) to move tiles
from DRAM into the scratchpad. Measured on `matmul_shared_cc` (default shape, 15,823
cycles): 11,235 instructions issued, of which only 512 are `TMMA` — the bulk (8,067 ALU +
~1,500 global loads + 384 `SHST`) is staging and its address math, ~71% issue-port
occupancy spent feeding an array that is itself the bottleneck. This effort adds a small
asynchronous **copy engine** — a fixed-function global→SMEM mover with 2D-strided
descriptors — so that staging stops consuming the issue space in the shadow of `TMMA`
runs, freeing it for future epilog work.

**Agreed scope (user decisions, 2026-07-25):**

- **The copy engine arbitrates for the SMEM write ports against the SIMT path
  (`SHST`), and the engine has priority** — so its line buffers stay shallow (a response
  drains the cycle after it lands; no deep buffering to ride out `SHST` serialization).
- **The external-memory interface is shared with the existing cache/memory system** —
  no second DRAM port. Reuse is maximal (user decision, 2026-07-25b): the engine rides
  the existing request-slot / in-flight / response transport as an **id-range client**
  (F1) rather than growing new plumbing; engine reads still bypass the cache's
  tag/fill/gather machinery entirely. The cache's own MSHR budget (`num_mshrs = 4`) is
  unchanged — the engine's concurrency comes from its own id range, and raising the
  cache's count remains an independent experiment (the recorded "MSHRs 4 → 8+"
  bottleneck item), not conflated with this feature.
- **Descriptors are restricted to one 2D-strided shape** (R rows × L bytes, global row
  stride S). No transpose, no im2col, no gather. Computed operands (e.g.
  `attention_head`'s Kᵀ/P repacks) stay on the SIMT path permanently.
- **Memory-side ordering is relaxed.** Engine reads bypass L1 and carry no coherence
  guarantee against same-launch SIMT stores; software contract only (see § Ordering
  contract).
- **The SIMT staging path is preserved** as the general-purpose/flexibility path and as
  the A/B correctness oracle for converted kernels.
- **No measured cycle win is required initially.** `matmul_shared` is near its ~83%
  array-occupancy ceiling; the win is structural (issue headroom that makes warp
  specialization affordable, and staging concurrency past the 4-MSHR wall). Neutral
  cycles at bit-exact outputs is an acceptable Phase-4 outcome.
- **Hardware pause rule** (inherited from `precious-tumbling-melody.md`): when a phase
  hits a hardware limitation or a descriptor-expressiveness gap, pause, write up options
  with measured data, decide with the user. Do not grow the descriptor format
  unilaterally.

**Companion decision, explicitly out of scope but load-bearing for the payoff:** freed
issue slots do NOT by themselves unlock epilog/compute overlap — the same-warp `TMEMRD`
auto-interlock (`warp_scheduler.cpp:104-107`) still forbids it. The overlap payoff needs
warp specialization (now affordable once staging needs no warps) or a `TMEMST` TMEM→SMEM
burst. That is a separate effort; this plan only builds the input-side enabler and must
not be judged by an overlap win it cannot deliver alone.

**Naming.** The unit is the **copy engine** (`CopyEngine`, `sim/*/timing/copy_engine.*`),
NOT an "operand collector" — that term is taken by the pipeline stage
(`operand_collector.h`). ISA mnemonics use the `CP` prefix.

---

## Measured baseline (2026-07-25, `build/`, pre-change)

| Metric (`matmul_shared_cc --json`, default shape) | Value |
|---|---|
| `total_cycles` | 15,823 |
| `total_instructions_issued` | 11,235 (71% of cycles) |
| — of which `TMMA` (`tensor_mma_count`) | 512 |
| — of which ALU | 8,067 |
| — of which LDST (global loads + C stores + `SHST`) | 1,888 |
| `shared_mem_stores` (all staging) | 384 |
| `tensor_tile_cycles` (array busy) | 9,134 (58%) |
| `mshr_stall_cycles` | 2,731 (17%) |
| `twait_stall_cycles` | 1,247 |
| `tensor_fifo_full_stall_cycles` | 2,044 |

Reading: the array is the bottleneck and staging is already latency-hidden — which is
why the acceptance bar is *bit-exact + cycle-neutral + issue-mix shift*, not a speedup.
The `mshr_stall` line is the one place a direct win is plausible (the engine's own
outstanding-request tracking is not capped at `num_mshrs = 4`).

Phase 0 records the full-suite baseline (`bench_compare` ref + per-bench JSON captures)
before any code lands.

---

## Findings that shape the design

**F1 — The memory transport is reused wholesale: the engine is an id-range client, not
new plumbing.** `ExternalMemoryInterface` (`memory_interface.h:43`) has exactly one
registered read-request slot and one write slot per cycle
(`PulseReg<PendingMemoryRequest> read_request_/write_request_`, `memory_interface.h:231-232`),
and responses are routed purely by `MemoryResponse::mshr_id` — an id that is **opaque to
the transport**; only `L1Cache::complete_fill` interprets it, by blindly indexing its
MSHR file (`cache.cpp:296-297`). The engine therefore reuses the entire request system
by claiming the id range `[num_mshrs, num_mshrs + copy_engine_max_inflight)`: it stages
reads into the same request slot, its lines ride the same `in_flight_` set and the same
`mem_responses_` FIFO, and routing is a range check. The cache's `handle_responses()`
step 3 (`cache.cpp:437-450`) leaves a copy-range head **un-popped** (~3 lines); the
engine, which evaluates later in the sweep, pops it — two consumers with disjoint head
ownership by id, at most one staged pop per cycle by construction. No struct changes,
**both backends untouched**, and no `MSHRFile` involvement at all: copy ids never
allocate entries (the per-slot bookkeeping — which descriptor row an id maps to — lives
in the engine, where it is needed under any design). Engine fills consequently never
touch tags, MSHR entries, set pins, the gather buffer, or writeback — the id range is
precisely the mechanism that keeps them out. The write-ack-drain-before-deferred-fill
deadlock invariant (`cache.cpp:395-427`) is untouched: the range check adds no early
return before the ack drain, and a copy-range head can always be consumed (the engine's
acceptance is unconditional bookkeeping). **Accepted coupling, chosen deliberately:** a
*deferred* cache fill at the FIFO head (`cache.cpp:422-427`) briefly holds copy lines
queued behind it — rare, bounded by the deferral window, and faithful to a shared
read-return path in RTL (AXI/Avalon ID-routed returns, one port owner, two clients with
disjoint ID ranges).

**F2 — The read-request slot is free most cycles; cache-priority arbitration is both
simplest and correct.** The cache stages read requests only on primary misses
(`cache.cpp:184`, `:290`) — acceptance is guaranteed by MSHR-reserved backend capacity,
so it never checks `next_request_stall()` on reads. The engine takes the slot only on
cycles the cache left it empty (engine evaluates after `cache_->evaluate()` and peeks
whether the slot was staged). Cache priority is deliberate even though the engine has
priority on the SMEM side: cache misses are latency-critical (a warp is blocked on
them), the engine is a pipelined prefetcher that tolerates request-slot jitter, and —
decisive for validation — an idle engine perturbs nothing, which is what makes the
Phase-3 cycle-identical gate provable. DRAMSim3's reserved-capacity invariant
(`config.cpp:147-161`: `dramsim3_request_fifo_depth ≥ (num_mshrs + write_buffer_depth) ×
chunks_per_line`) extends by `+ copy_engine_max_inflight × chunks_per_line`.

**F3 — The §5.7 read-port grant is a complete, tested template for the write-port
grant.** The tensor streamer's ownership machinery — `Reg<bool> smem_owned_`
(`tensor_unit.h:357`), the combinational-backward `Wire<bool> smem_acquire_`
(`tensor_unit.h:383`), the committed cross-read `current_stream_port_busy()`
(`shared_memory_unit.h:68-71`), the consumer-side gate
(`shared_memory_unit.cpp:189-217`), the sweep ordering (producer of the backward wire
evaluates first, `timing_model.cpp:841-861`), and the lint/pipeline-order registration
(`tools/pipeline_order.py:51-61`) — maps one-for-one onto the engine-vs-`SHST` write-port
grant, down to the test suite to mirror (`test_smem_stream_arbitration.cpp`). The
mirror-image busy predicate the engine reads before acquiring is "a store is mid-drain":
`busy_.current() && !pending_entry_.current().trace.is_shared_load` under dual-port
banks. Engine wins same-cycle ties via its acquire wire — the user's priority decision,
and the same absolute-priority shape the streamer already has on the read side.

**F4 — The Phase-C swizzled grouped layout (spec §2.2) is already the
accelerator-optimal layout; the engine needs NO new SMEM layout and gets the XOR for
free.** A tile-mode row lands as consecutive 16-B chunks in consecutive 256-B tile
slots; the self-keyed swizzle (`addr ^ ((addr >> 4) & 0x70)`, `gpu.h:187-189`) puts
those chunks on distinct bank quads — the same arithmetic that took SIMT staging from
degree 8 to degree 1 (`neatly-banking-tanager.md` Phase C) makes the engine's scatter
one-word-per-bank. In hardware the "acceleration of the XOR swizzle" is three XOR gates
on three address bits in the engine's address generator. Bonus: the recorded Phase-C
limitation (ragged-K tail staging only improved degree 4 → 2) vanishes on the engine
path, because the engine writes a whole row in one port-owned cycle regardless of quad
overlap between rows.

**F5 — Every ISA/scoreboard mechanism the engine needs has an existing, tested
precedent to clone.**
- Per-warp outstanding counter: `ScoreboardBits::outstanding_tensor`
  (`scoreboard.h:26`) — a second `uint8_t outstanding_copy[MAX_WARPS]` rides the same
  `Reg<ScoreboardBits>`, no new register enrollment.
- Increment at issue: `warp_scheduler.cpp:669-678`. Wait gate: the TWAIT scan-time gate
  (`warp_scheduler.cpp:280-288`). Completion decrement: the registered backward
  `CompletionRequest` wire (`tensor_unit.h:270-274`, applied in `commit()` at
  `tensor_unit.cpp:451-464`), with the panic-flush compensation
  (`timing_model.cpp:979-985`) extended to the new op types.
- FIFO-occupancy issue gate: the `ExecUnit::TENSOR` arm's committed-size +
  monotonic-in-flight shape (`warp_scheduler.cpp:394-416`).
- Per-warp set-once config state: the TMEMBASE template — `std::array` in the
  functional model (`functional_model.h:130`), written under `if (lane == 0)`, reset in
  `init_kernel()`/`reset()`, listed in the warp-uniform-only switch
  (`functional_model.cpp:188-203`).
- Operand-base capture into the timing model: the `TraceEvent::tensor_a_base/b_base`
  path (`functional_model.cpp:394-395` → `tensor_unit.cpp:101-102`); `DispatchInput`
  itself needs no change.
- Encoding space: custom-2 (`0x5B`) funct3 `0x4–0x7` are free (`decoder.cpp:436-438`);
  custom-0 `0x7` stays reserved for the reuse-resident-weights flag
  (spec `gpu_architectural_spec.md:1157`). Next free panic cause: **`0xB`**
  (`isa.h:150-166` ends at `0xA`).

---

## The ISA surface

Three instructions, all warp-uniform (full active mask required —
`PANIC_PARTIAL_MASK_OP` via the `functional_model.cpp:188-203` list; operand values
taken from lane 0). Proposed home: **custom-2 (`0x5B`) funct3 `0x4`/`0x5`/`0x6`**,
leaving `0x7` free. (Custom-2 is the memory/system-flavored opcode — BARRIER, TMEMBASE,
SHLD, TMEMLD — and has exactly the room. Alternative homes in custom-1/custom-3 exist if
Phase 1's encoding review prefers them; finalize there.)

### `CPSHAPE rs1, rs2` — set the per-warp copy shape (S-type, imm12 = 0 reserved)

Set-once-per-configuration register in the TMEMBASE mould, but register-operand (it
needs 32-bit values, and unlike TMEMBASE nothing must be resolvable at issue — the shape
is consumed at execute when the descriptor is snapshotted, so ordinary operand
collection suffices; the TMEMBASE §10 objection does not apply).

- `rs1` = global row stride S in bytes.
- `rs2` = packed shape: bits [15:0] `row_bytes` L, bits [27:16] `rows` R, bits [31:28]
  `mode` (0 = LINEAR, 1 = TILE; others reserved → panic `0xB` at the consuming
  `CPASYNC`). Exact packing is Phase-1 spec work; the fields and widths above are the
  proposal.
- Timing routing: `target_unit = ALU`, no `rd`, 1-cycle occupancy (the SETRPC/JOIN
  precedent, `decoder.cpp:314-334`) — zero new timing machinery. Architectural effect
  happens in the functional model at issue like everything else.

### `CPASYNC rs1, rs2` — enqueue one 2D copy descriptor (S-type, imm12 = 0 reserved)

- `rs1` = global source base G (byte address). `rs2` = SMEM destination base D.
- Enqueues `{G, D, S, R, L, mode}` (shape snapshotted from the warp's CPSHAPE state) to
  the copy engine's FIFO; increments the issuing warp's outstanding-copy counter.
  Subsequent CPSHAPE writes do not affect descriptors already issued.
- **Semantics (architectural, functional model executes fully at issue in program
  order, exactly like TMMA):** for row `r ∈ [0,R)` and byte `j ∈ [0,L)`, source byte
  `G + r·S + j` is written to destination:
  - LINEAR: `D + r·L + j` (rows packed contiguously).
  - TILE: compute the plain row-major grouped address
    `d = D + (r >> 4)·(L/16)·256 + (j >> 4)·256 + ((r & 15) << 4) + (j & 15)`,
    then apply the self-keyed §2.2 swizzle: `d ^= (d >> 4) & 0x70`.
    I.e. chunk `c = j>>4` of row `r` is within-tile row `r & 15` of the `c`-th 256-B
    tile slot of group `r >> 4` — the exact `matmul_shared` staging walk, expressed as
    "row-major grouped address + `gpu_tile_swz`", so the functional model, the engine's
    RTL address generator, and the kernel helper are provably the same function.
- **Legality (checked at issue; violation = new panic cause `0xB`,
  `PANIC_COPY_DESC`):** R ≥ 1; L ≥ 4 and L % 4 == 0; S % 4 == 0; G % 4 == 0; LINEAR: D %
  4 == 0; TILE: L % 16 == 0 and D % 256 == 0 (tile-slot aligned, which makes the
  self-keyed XOR a per-tile row permutation and keeps every engine SMEM write
  one-word-per-bank). Reserved mode values also panic. Global out-of-bounds follows the
  existing `PANIC_MEM_OOB` (`0x7`) convention; SMEM addresses are masked/clamp-tolerant
  like `SHST` (§5.7).
- Timing routing: `target_unit = ExecUnit::COPY` (new enum value;
  `NUM_REAL_EXEC_UNITS` 7 → 8), through the operand collector to `CopyEngine::accept()`
  — the TMMA/TENSOR path shape. Off-arbiter: no result, no writeback slot. G and D
  captured into two new `TraceEvent` fields at execute (the `tensor_a_base` precedent);
  the resolved shape rides in two more packed fields so the timing engine never reads
  functional-model state.

### `CPWAIT imm12` — wait_group on the copy counter (I-type)

Identical semantics to TWAIT (§2.5) against the **outstanding-copy** counter: warp held
while `counter > imm12` (zero-extended); `imm12 = 0` is the full drain. Scan-time
scheduler gate cloned from `warp_scheduler.cpp:280-288`; issue-consumed
(`target_unit = SYSTEM`, no operands). A TWAIT-with-counter-selector variant (TWAIT's
`rd`/`rs1` fields are unread — 10 spare bits, bit-compatible) was considered and
rejected: a clean opcode point costs nothing here (custom-2 has the room), keeps TWAIT's
"imm12 is the whole contract" spec simple, and avoids a silent-zero field that every
existing binary implicitly depends on.

### kernel_cc surface (`gpu.h`)

```c
gpu_cp_shape(stride, packed_shape)   /* .insn s 0x5b, 0x5, ... */
gpu_cp_async(gsrc, sdst)             /* .insn s 0x5b, 0x4, ...  "memory" clobber */
gpu_cp_wait_group(n)                 /* .insn i 0x5b, 0x6, x0, x0, n   "i" constraint */
gpu_cp_wait()                        /* = gpu_cp_wait_group(0) */
```
Plus a `GPU_CP_SHAPE_PACK(rows, row_bytes, mode)` constant-folding helper macro.
Conventions per `gpu.h:11-91`: `GPU_INLINE`, `"memory"` clobbers on both CPASYNC and
CPWAIT, `"i"` constraint on the wait threshold. A new "HARDWARE TRUTHS" item documents
the async contract. `tensor_isa_macros.inc` is NOT extended — the `.S` reference kernels
stay on SIMT staging by design (they are the A/B parity canaries).

---

## The copy engine (timing model)

New unit `sim/include/gpu_sim/timing/copy_engine.h` + `sim/src/timing/copy_engine.cpp`,
sibling to `tensor_unit.*` / `shared_memory_unit.*`, `RegisteredStage`, off-arbiter.

**Structure.** One `RegFifo<CopyOp>` command FIFO (`copy_fifo_depth`, default 16,
validated ≤ 255 for the `uint8_t` counter — the `tensor_fifo_depth` precedent,
`config.cpp:83-89`). Head descriptor is unpacked into a row walker: for each row, issue
the covering 128-B line reads (`⌈(offset_in_line + L) / 128⌉` per row; rows of one
descriptor proceed in order, reads pipelined across rows), track outstanding reads up to
`copy_engine_max_inflight` (default 8 — deliberately above `num_mshrs = 4`; this is the
staging-concurrency lever), and as each row's data is complete, write the row to SMEM in
**one write-port-owned cycle** (all its words hit distinct banks by construction in both
modes — F4). In the timing model no data moves (the functional model already committed
the copy at issue); "line buffers" are occupancy bookkeeping, but the spec documents
them as `copy_engine_max_inflight` × 128 B of storage in RTL, kept shallow precisely
because the engine wins the write ports.

**Completion.** A descriptor completes when its **last SMEM write commits** (not when
its last DRAM response arrives) — that is the point `CPWAIT` release must mean "the
data is in the scratchpad." ≤ 1 completion per cycle through the FIFO head, per-engine
in-order, decrementing `outstanding_copy[warp]` via a `CompletionRequest`-shaped
registered backward wire (clone of `tensor_unit.cpp:424-432` / `:451-464`, including the
frozen-on-writeback-stall early return). **RTL obligation, mirrored from spec §4.6.1
(:519): per-warp in-order completion is load-bearing for `CPWAIT imm > 0` — any future
out-of-order retirement silently breaks wait_group kernels with no functional-model
symptom.**

**Memory side (shared transport, id-range client, cache priority — F1/F2).**
- The engine issues reads as `set_next_read_request(line_addr, id)` with `id ∈
  [num_mshrs, num_mshrs + copy_engine_max_inflight)` — its inflight-slot index offset
  into the shared id space. Lines return on the existing `mem_responses_` FIFO;
  ownership of the head is decided by the id range: the cache's `handle_responses()`
  step 3 skips (leaves un-popped) a copy-range head, and the engine pops it in its own
  `evaluate()` later the same sweep. Both consumers read committed FIFO state; pops are
  mutually exclusive by the range check. **No struct changes, no backend changes, no
  new FIFO, no MSHRFile involvement.**
- Engine stages a read request only on cycles the cache did not (evaluate order below;
  a small `next_read_request_staged()` peek accessor on `ExternalMemoryInterface`).
  The engine never uses the write-request slot and never touches the write-ack channel —
  the `handle_responses()` deadlock invariant (`cache.cpp:395-427`) is untouched by
  construction, and the copy-range skip adds no early return before the ack drain.
- Engine reads **bypass L1 entirely**: no tag probe, no MSHR entry, no fill, no gather
  buffer, no writeback. Rationale: staging data has ~0% hit rate by design (reuse lives
  in SMEM), full-line consumption needs no per-lane gather, and bypassing avoids both
  pollution and the 4-MSHR concurrency cap without raising it.
- Both backends work unchanged (the id is opaque to them). Only the sizing math moves:
  the DRAMSim3 reserved-capacity bound and the `dramsim3_request_fifo_depth` default
  grow by `copy_engine_max_inflight × chunks_per_line` (32 → 64 at defaults), enforced
  in `SimConfig::validate()` (`config.cpp:147-161`).

**SMEM side (write-port grant, engine priority — F3).** Mirror of §5.7's read-port
grant with the roles swapped:
- Engine: `Reg<bool> smem_write_owned_` + combinational backward `Wire<bool>
  next_smem_write_acquire()`; requests the grant only when it has ≥ 1 complete row to
  write, releases when none pending (consecutive ready rows keep the grant,
  back-to-back, without yielding — absolute priority, the streamer precedent).
- Before acquiring, the engine reads the `SharedMemoryUnit`'s committed
  **write-port-busy** predicate (new `current_write_port_busy()`: under dual-port banks,
  a store in flight — `busy_.current() && !pending_entry_.current().trace.is_shared_load`;
  under single-port banks, any in-flight access). An in-flight multi-cycle `SHST`
  serialization finishes before the engine takes over; the engine then holds the ports
  and `SHST` pops are gated (`SHLD` pops are unaffected under dual-port banks — they
  contend with the streamer's read grant, not this one).
- `SharedMemoryUnit::evaluate()`'s pop gate grows the symmetric condition: a store at
  the head does not pop while `copy_engine_->current_smem_write_owned() ||
  copy_engine_->next_smem_write_acquire()`. Under `shared_mem_dual_port = false`, the
  engine's grant blocks the whole pop path (both instruction classes), and the engine
  additionally may not acquire while the tensor streamer holds its read grant (single
  shared port per bank; streamer > engine > SIMT, one owner at a time).
- Engine writes never serialize (one word per bank — F4), so an ownership window is
  exactly one cycle per ready row. `SHST` starvation is bounded by descriptor row
  cadence, which DRAM latency naturally paces; a `copy_write_port_blocked_shst_cycles`
  counter watches it anyway.
- Tensor streamer fills (read ports) and engine writes (write ports) proceed
  concurrently under dual-port banks; a fill racing an engine write to the same words
  is the existing §5.7 read-during-write software-managed hazard, extended verbatim.

**Scheduler.** New `ExecUnit::COPY` arm cloned from the TENSOR occupancy gate
(`warp_scheduler.cpp:394-416`) with its own monotonic `copy_issued_total_`, new
`SchedulerIssueOutcome::UNIT_BUSY_COPY` / `AT_CPWAIT`, `WarpRestReason` mappings, and
counter increments for `CPASYNC` at issue (`warp_scheduler.cpp:669-678` shape). CPWAIT's
scan-time gate sits beside TWAIT's. Panic-flush compensation
(`timing_model.cpp:979-985`) extended to undo squashed CPASYNC increments.

**Evaluate order (both sweeps).** `copy_engine_->evaluate()` runs after the
`{cache.evaluate → mem_if.evaluate_fabric → mem_if.evaluate_dram → drain_write_buffer}`
carve-out (`timing_model.cpp:826-829`) — so it sees the cache's request-slot claim and
the cycle's responses — and before `shared_mem_unit_->evaluate()` (`:861`) — so its
backward acquire wire is driven before its consumer reads it, the standard
producer-before-consumer ordering (`timing_model.cpp:841-860` documents the tensor
precedent in the same window). Mirrored in the panic sweep (`:558-571`). Registered in
`pipeline_order.py` between the memory block and `SharedMemoryUnit`, plus the
`diagram_extract_ast.py` cluster/prefix/edge maps and `lint_timing_naming.py` — the
timing-discipline **New module checklist** (`timing_discipline.md:660-688`) is the gate,
including a new per-boundary-inventory row for each of the three new cross-stage edges
(request-slot share, response FIFO, write-port grant).

**Drain.** Joins `pipeline_drained()` / `execution_units_drained()`; a
`copy_counters_drained()` peer of `tensor_counters_drained()` gates end-of-kernel.

**Observability.** New `--- Copy Engine ---` stats section:
`copy_descriptors_completed`, `copy_rows_written`, `copy_line_reads`,
`copy_engine_busy_cycles`, `copy_mem_wait_cycles`, `copy_fifo_full_stall_cycles`,
`cpwait_stall_cycles`, `copy_write_port_blocked_shst_cycles` (+ JSON, + report). New
hardware trace track (`kCopyTid = 12`, bump `kHardwareTrackCount`), modeled on the
shared-mem track (`timing_model.cpp:1497-1525`). Documented in
`trace_and_perf_counters.md` and spec Appendix B.

**Config.** `copy_fifo_depth` (default 16, ≥ 1, ≤ 255), `copy_engine_max_inflight`
(default 8, ≥ 1 — also the size of the engine's response-id range, so it appears in the
DRAMSim3 capacity bound), plumbed through the standard 6 touch points (declare /
validate / from_json / apply_cli_overrides table / construction / docs).

---

## Ordering contract (spec text, summarized)

1. **CPWAIT observes only the issuing warp's own counter.** Cross-warp visibility of
   engine-staged data requires the standard promotion: producer warp `CPWAIT` →
   `BARRIER` → consumers read. The `matmul_shared` two-barrier round structure
   (`matmul_shared_kernel.c:718-743`) already has exactly the right slots; the drain
   barrier's role is unchanged.
2. **No hardware ordering between engine SMEM writes and tensor streams.** Software
   must `CPWAIT` (+ barrier for cross-warp) before a `TMMA` reads a destination region
   — the same double-buffered-parity discipline that already governs `SHST` vs streams
   (§5.7), with the engine's counter replacing in-order `SHST` completion as what the
   visibility barrier orders.
3. **Relaxed global-side coherence (user decision).** Engine reads bypass L1 and are
   guaranteed coherent only with data written before kernel launch (host/DMA or a prior
   launch). Reading a region written by SIMT global stores within the same launch is
   undefined in v1 — no fence is provided. Note the model-vs-hardware divergence
   explicitly (the §5.7 :958 precedent): the functional model applies effects in program
   order at issue, so a racy kernel passes functionally while being timing-implausible;
   the spec text is the contract, not the functional model's behavior.
4. **BARRIER release vs in-flight copies:** no new hardware rule needed — copies are
   counter-tracked, unlike fire-and-forget `SHST`s (the spec :962 RTL note). The
   software rule is simply "CPWAIT before the barrier you rely on."

---

## Phases

Ordering principle: **baseline → spec → architectural state → engine → convert the
motivating kernel → convert the cheap rest → consolidate.** The engine lands fully
tested but unused (benches provably undisturbed) before any kernel converts.

### Phase 0 — Baseline capture (no code)

Record the `bench_compare` baseline ref (clean tree, committed). Capture all-suite
`--json` outputs. Attribute `matmul_shared_cc`'s issue mix to staging (disassembly count
of the `mm_stage_*` bodies × pass counts) so Phase 4 can report the shift precisely.
Clear `tools/.bench_history.db` (dirty-cache collision precaution).

- **Gate:** baseline table checked into this plan; ref commit named.

#### Phase 0 result — COMPLETE (2026-07-25)

Baseline ref: **`8ea4dcc`** (the committed tanager Phase-C swizzle work; regression
116/116 verified on that tree before committing). Full workload capture (23/23 pass,
`RESULT` lines with `cycles` + `issued_instructions` per bench) saved at
`build/osprey_baseline/workloads_8ea4dcc.txt`; `tools/.bench_history.db` cleared.
Anchor rows: `matmul_shared_cc` 22,596 cycles / 11,238 issued (workload shape; the
default-shape issue-mix table in § Measured baseline stands at 15,823 / 11,235). The
Phase-3 gate diffs the `RESULT` lines of a fresh run against this capture; the Phase-4
perf gate runs `bench_compare --baseline 8ea4dcc`.

### Phase 1 — Spec (docs only)

Write the ISA section (encodings, descriptor math with the closed-form TILE address
function, legality/panic `0xB`, warp-uniformity), the copy-engine unit section (§4.x:
FIFO, counters, completion wire + the in-order RTL obligation, line buffers, priority
rationale), §5.3 second-requester arbitration (the id-range client contract, shared response-FIFO
head ownership, the deferred-fill head-of-line coupling as an accepted property,
cache-priority-on-request-slot rationale, DRAMSim3 capacity bound), §5.7 write-port
grant + single-port fallback + read-during-write extension + the ordering contract
above, parameter table rows, Appendix B counters. Replace the §10 "Asynchronous
global→SMEM writes — out of scope" row with a pointer to the new sections and the *new*
motivation (issue-bandwidth for epilog work + the MSHR wall, with the baseline
numbers). **Fold in the pre-existing §10/§5.7 drift fixes found during review** (the
stale "enforcement … planned, not implemented" row — cause `0xA` is implemented; the
stale `TODO(phase-B)` row; §5.7's "C1–C3 contract" → C1-only): same sections, same
commit.

- **Gate:** `doc-alignment-audit` over the touched sections reports no new
  misalignment. Encoding home finalized (custom-2 `0x4–0x6` unless the audit surfaces a
  conflict).

### Phase 2 — ISA + functional model (no timing behavior)

`isa.h` constants + `PANIC_COPY_DESC = 0xB`; decoder cases (+ reserved-slot tests
updated: custom-2 free set shrinks to `{0x7}`); `InstructionType::{COPY_SHAPE,
COPY_ASYNC, COPY_WAIT}`; `ExecUnit::COPY` (+ `NUM_REAL_EXEC_UNITS`,
issue/latency tables); functional model: per-warp shape array (TMEMBASE template, reset
in both loops), full copy at issue for CPASYNC (LINEAR + TILE via the shared closed-form
helper next to `isa::tensor_tile_row_addr`), warp-uniform list additions, legality
panics, TraceEvent capture fields; `gpu.h` intrinsics + shape-pack macro +
`kernel_cc_programming_model.md` section.

Tests (Catch2): decoder encodings incl. reserved-slot regression; functional semantics —
LINEAR copy, TILE copy proven equal to a reference built from `gpu_tile_swz` over a
row-major walk (per-tile bijection, the `tensor_layout_check.py` property restated in
C++), CPSHAPE snapshot semantics (reshape after CPASYNC doesn't retro-apply), every
panic cause, partial-mask panic.

- **Gate:** full regression green; **every bench byte-identical** (nothing issues the
  new ops; the timing model may not yet accept them — a kernel using them before Phase
  3 is a test-environment error, not a shipping state).

### Phase 3 — Timing-model copy engine (complete, unused)

Everything in § The copy engine above: the unit, scoreboard counter + scheduler arms +
CPWAIT gate + panic-flush compensation, the id-range share of the memory transport
(cache-side range-skip in `handle_responses()` step 3 + engine-side pop + the
`next_read_request_staged()` peek) + DRAMSim3 bound/default update, write-port grant
both sides, evaluate-order slots in both sweeps, drain predicates, stats, trace track,
config params, tooling registration (pipeline_order / diagram extractors / lint).

Tests: pure-unit CopyEngine fixture (the `test_tensor_stage_buffer.cpp` style — derived
cycle constants, no SharedMemoryUnit wired); write-port arbitration end-to-end (the
`test_smem_stream_arbitration.cpp` twin: engine-beats-SHST tie cycle, in-flight SHST
drains first, single-port fallback, SHLD unaffected); FIFO backpressure + CPWAIT
wait_group (the `test_tensor_backpressure` / `test_twait_wait_group` twins);
frozen-on-writeback-stall completion (the `test_tensor_stall_coincidence` twin);
memory-path routing (engine + cache miss same cycle: cache wins slot, both responses
route correctly by id range on both backends; a copy line queued behind a **deferred**
cache fill — the accepted head-of-line corner — drains correctly once the deferral
clears, and vice versa a copy head never blocks the ack drain); a synthetic kernel
(`tests/synthetic/`) doing CPASYNC → CPWAIT → SHLD readback → global store, validated
both modes.

- **Gate:** full regression green; **every existing bench cycle-count-identical to the
  Phase-0 baseline** (the engine is provably inert when unused — the additive-hardware
  proof, and it also demonstrates the DRAMSim3 FIFO-depth default change is
  behavior-neutral); `timing_naming_lint` and `signal_diagram_ast_snapshot` green.

### Phase 4 — Convert `matmul_shared` (the motivating kernel)

Replace the SIMT staging (`mm_stage_a` / `mm_stage_a_half` / `mm_stage_b` /
`mm_stage_a_auto` / `mm_stage_round0` — ~145 body lines, 11 `gpu_shst` sites) with
CPSHAPE-once + per-round CPASYNC descriptors + CPWAIT folded into the existing
two-barrier round structure (visibility barrier now orders "my copies complete" →
"everyone's copies visible"). Design decisions made here, not in advance: which warp(s)
issue descriptors (single-issuer vs distributed), descriptor granularity per round, and
the ragged-K tail mapping (L = 64 TILE rows — legal by construction). Cover all
supported `num_warps ∈ {1,2,3,4,8}`, `K mod 128 ∈ {0,64}`, and the `MM_MT16` build. The
SIMT staging path is retained behind a `DEFINES` toggle (`MM_SIMT_STAGE`) and registered
as a CTest variant — it is the permanent A/B oracle, and the `.S` references stay
untouched.

- **Gate (correctness):** `matmul_shared_cc` and the toggle variant bit-exact; GPT-2
  prefill (argmax 262, bit-exact logits) and the 32-step decode trace green — they
  exercise `matmul_shared` (and MT16) end-to-end.
- **Gate (kernel health):** `.div.s` spill profile inspected; hot round loop stays
  spill-free (`REQUIRE_SPILL_INTERLEAVE` build clean). Staging deletion should *reduce*
  pressure and code size (helps the 8 KB IMEM bound); confirm, don't assume.
- **Gate (perf):** `bench_compare` vs the Phase-0 ref — **acceptance is neutral-or-better
  cycles** (suite-wide regressions > ~1% need explanation), plus the structural
  deliverables reported: issued-instruction reduction in `matmul_shared_cc` (predicted:
  the ~8k staging-attributed issues collapse to tens of CPASYNCs), `mshr_stall_cycles`
  delta, `copy_*` counter sanity, and the dramsim3 variant re-measured.
- **Pause point:** any descriptor-expressiveness gap (a staging pattern the 2D shape +
  two modes cannot express without extra instructions) → stop, write up, decide. Do not
  add a mode.

### Phase 5 — Convert the flat-copy kernels; record the boundary

`fused_linear_activation`, `mlp_forward`, `gemv` (`copy_tile256`-style flat stagers —
near-mechanical LINEAR/TILE descriptors). `attention_head` / `attention_decode` /
`softmax_causal` **stay SIMT by design** (computed operands: Kᵀ transpose, P repack —
measured ~2% of `attention_head`; record this boundary in
`kernel_cc_programming_model.md` as the "when to use which path" rule). Each conversion
bit-exact; each also keeps its SIMT variant only if it costs one `DEFINES` toggle —
otherwise the suite-level oracle (Phase 4's toggle + `.S` references) is deemed
sufficient, per-kernel, recorded.

- **Gate:** per kernel, bit-exact + `bench_compare` non-regression; conversions that
  are deferred get an explicit table row here + `UNTESTED.md` entry (the
  `neatly-banking-tanager` breakage-discipline shape — nothing runs unvalidated, and
  nothing is silently half-converted).

#### Phase 5 result — ALL THREE CONVERSIONS DEFERRED; **pause point hit** (2026-07-25)

All three kernels were converted, measured, and **reverted**. The conversions were
correct (every bench self-validated bit-exact in every registered configuration), but
they lose on the perf gate for a single shared, structural reason, and one of them
uncovered a latent **deadlock** in the Phase-3 engine. Per the hardware pause rule this
is written up rather than worked around; no descriptor mode was added and no engine
change was made. Nothing from the conversion ships — `gemv_kernel.c`,
`fused_linear_activation_kernel.c` and `mlp_forward_kernel.c` are byte-identical to
their pre-Phase-5 state.

**The root cause: a pre-tiled source blob forces `L = 16`, the descriptor's worst case
on BOTH sides.** All three kernels stage weights from `tests/common/weight_tile_packer.h`
blobs that are *already* cut into row-major 256 B TMMA tiles. A k-tile's LO+HI pair is
512 contiguous source bytes landing in two consecutive 256 B tile slots, and the *only*
descriptor that reproduces those bytes is `{R = 32, L = 16, S = 16, TILE}` — verified
against the §2.7.2 address function (with `L = 16` the chunk term `(j>>4)·256` vanishes,
so source chunk `c` maps to within-tile row `c & 15` of tile slot `c >> 4`, which is
exactly what the two `copy_tile256` passes wrote, hoisted XOR key and all). No other
`(R, L)` works: for a contiguous source the descriptor sends chunk `r·(L/16) + jc` to
slot `(r>>4)·(L/16) + jc`, row `r & 15`, which equals the required `(c>>4, c&15)` **only**
at `L = 16`. Contorting the shape is impossible; re-packing the blob is out of scope
(the untouched `.S` reference kernels read the same bytes, and `weight_tile_packer.h` is
shared across benches). By contrast `matmul_shared` stages a *plain row-major matrix*,
which is why it gets `L = 128` and hits both sweet spots.

At `L = 16` the engine is penalised twice, independently:

1. **8× line-read amplification.** The row walker issues covering line reads **per row,
   with no reuse across rows** (§4.6.2). With `S = L = 16`, eight consecutive rows sit in
   one 128 B line, so each line is fetched 8×. Measured `copy_line_reads ==
   copy_rows_written` exactly (4,096 / 4,096 on `gemv_cc`), and `external_memory_reads`
   524 → 4,106.
2. **1/8 write-port utilisation.** A row is one port-owned cycle regardless of width
   (§4.6.2), so a 16 B row writes 4 words into a 32-bank machine. `gemv_cc` spends 4,096
   engine write cycles moving what 768 `SHST`s moved in ~1,536 — and the grant is a
   single serialised resource across all 8 warps.

**Measured (default config, `--json`, fixed backend; before = current `main`):**

| Bench | cycles before → after | issued | `external_memory_reads` | `copy_line_reads` / `copy_rows_written` | `copy_write_port_blocked_shst_cycles` |
|---|---|---|---|---|---|
| `gemv_cc` | 6,849 → **11,019 (+61%)** | 3,112 → 2,326 (−25%) | 524 → 4,106 (**7.8×**) | 4,096 / 4,096 | 278 |
| `fused_linear_activation_cc` | 3,802 → **5,863 (+54%)** | 1,913 → 1,512 (−21%) | 266 → 2,057 (**7.7×**) | 2,048 / 2,048 | 164 |
| `mlp_forward_cc` | 24,440 → 24,109 (−1.4%) | 17,470 → 16,336 (−6.5%) | 881 → 2,750 (**3.1×**) | 2,304 / 2,304 | 47 |

The structural deliverable *did* land — issue counts and `SHST`s fell exactly as
predicted (`gemv_cc` LDST instructions 1,416 → 392, `shared_mem_stores` 768 → 256) — but
the engine-side cost swamps it. `mlp_forward_cc` looks neutral only because it is
ALU/epilog-bound (13.8k ALU ops dominate); it still carries the same 3.1× DRAM
amplification and would surface it on a bandwidth-limited backend. Deferring it too
keeps one root cause, one decision, and one future re-conversion.

**BLOCKER — DRAMSim3 deadlocks on two concurrent reads to the same line.**
`gemv_cc --memory-backend=dramsim3` **hangs** (2,000,000-cycle timeout, all 8 warps
`at_rest rest=wait_cpwait`). `DRAMSim3Memory::read_chunk_to_mshr_` is an
`unordered_map<chunk_byte_addr, id>` (`dramsim3_memory.cpp:266`, consumed in
`on_read_complete`, `:376-385`): a second in-flight read of the same chunk **overwrites**
the first id, so one of the two requesters never receives its response and its
`read_assembly_` slot stays `active` forever. The map was safe under the cache's MSHR
merging (never two MSHRs for one line); the copy engine is an independent requester with
no such invariant and, at `S = L = 16`, routinely has 8 concurrent reads of the *same*
line. This is a **latent Phase-3 bug, not a Phase-5 one** — and the initial assessment
that reverting the kernels "returns it to unreachable" was **wrong**: the shipped
`matmul_shared` conversion reaches it at `K = 64` (stride-64 ragged-tail rows, two per
line), verified by running `matmul_shared_cc_bench --k=64 --memory-backend=dramsim3`
against the Phase-4 tree — watchdog timeout, warps parked at `wait_cpwait`.
**FIXED in this same phase's commit**: `read_chunk_to_mshr_` became a chunk → waiter-list
map and duplicate in-flight reads merge memory-side (one DRAM transaction, every waiter
satisfied at completion — a real controller's read-merge queue). The K=64 repro passes;
default-shape dramsim3 timing is unchanged (the merge never fires without duplicates);
a targeted regression test straddling the cache/engine id ranges landed in
`test_dramsim3_memory.cpp`, and the interim `UNTESTED.md` entry was retired with it.

**Deferral table.**

| Kernel | Staging site | Status | Why |
|---|---|---|---|
| `gemv_kernel.c` | B weight LO/HI pair (`copy_tile256` ×2) | **deferred** | Pre-tiled blob forces `L = 16`; +61% cycles, 7.8× DRAM reads |
| `gemv_kernel.c` | A tile (`gemv_stage_a`) | **SIMT by design** | Computed operand: mostly-zero tile with a 16 B broadcast into row 0; the format cannot write the zeros |
| `fused_linear_activation_kernel.c` | B weight LO/HI pair | **deferred** | Same root cause; +54% cycles, 7.7× DRAM reads |
| `fused_linear_activation_kernel.c` | A tile (`fla_stage_a`) | **SIMT by design** | Same as gemv's A tile |
| `mlp_forward_kernel.c` | Per-k-tile B weight pair | **deferred** | Same root cause; cycle-neutral but 3.1× DRAM reads, and grouped with the other two for one decision |
| `mlp_forward_kernel.c` | Phase-A embedding gather | **SIMT by design** | Data-dependent gather through `token_ids` — an explicit descriptor non-goal |
| `mlp_forward_kernel.c` | Requant-pack scatter/repack | **SIMT by design** | Cross-lane transpose of TMEM readback; no global source at all |
| `attention_head` / `attention_decode` / `softmax_causal` | Kᵀ transpose staging, P repack | **SIMT by design** (unchanged, was never in scope) | Computed operands; the Kᵀ repack measured ~2% of `attention_head` |

**Options for the user (no work done on any of them).**

- **(A) Give the row walker cross-row line reuse.** Satisfy a row from a line already in
  flight or resident in the ≤ `copy_engine_max_inflight` line buffers — in RTL 8 address
  comparators, in the model a small tag check before `set_next_read_request`. Fixes
  penalty 1 outright (`gemv_cc` 4,096 → ~512 line reads, i.e. parity with the SIMT
  path's DRAM traffic). **Provably inert for `matmul_shared`**, whose rows are ≥ 128 B
  apart and never share a line, so the Phase-3/4 numbers are untouched. Does *not* fix
  penalty 2: `gemv_cc` would still floor at ~4,096 engine write cycles, so the expected
  outcome is roughly break-even, not a win. Requires §4.6.2 spec text and a targeted test.
- **(B) Widen the engine write path.** Let one port-owned cycle drain several ready rows
  when their destination words are bank-disjoint (at `L = 16` under the TILE swizzle,
  8 consecutive rows of one tile occupy 8 distinct bank quads — provably conflict-free).
  Fixes penalty 2. Larger microarchitecture change; changes §4.6.2's "one row per
  port-owned cycle" contract and would need re-validating against `matmul_shared`.
- **(C) Re-pack the weight blob** so a descriptor row spans 8 tile slots (`L = 128`).
  Fixes both penalties and makes these kernels look like `matmul_shared`, but changes
  `weight_tile_packer.h` — i.e. the DRAM bytes the untouched `.S` reference kernels read.
  Explicitly conflicts with the "`.S` references stay parity canaries" non-goal.
- **(D) Accept the boundary as drawn.** Leave all three SIMT permanently. The descriptor
  format wants a row-major source with `L ≥ 128 B`; a source already pre-tiled into
  256 B tiles is simply outside it. Costs nothing, and is what the tree currently is.

**(A) + a same-line-safe DRAMSim3 map is the minimum needed to make ANY of these three
convertible**, and even then the expected result is neutral rather than a win. Options
(B) and (C) are what would turn them into wins.

Docs updated in this phase regardless of the deferral: the "when to use which path"
boundary rule in `resources/kernel_cc_programming_model.md` (now including the
`L`-width rule and the pre-tiled-source anti-pattern, with the attention kernels as the
canonical SIMT-side examples) and a factual no-cross-row-line-reuse note in spec §4.6.2.
The DRAMSim3 hazard was fixed in-phase (above), so no `UNTESTED.md` entry survives.

### Phase 6 — Consolidation, docs, commit

#### Phase 6 result — COMPLETE (2026-07-26)

`consolidation-reviewer` over `8ea4dcc..HEAD`: 0 blockers surviving triage. Applied in
the Phase-6 commit: shared `isa::pack_copy_shape`/`unpack_copy_shape` (8 hand-rolled
sites converted; the packing layout stays independently pinned by
`copy_engine_smoke_kernel.S`'s literal encodings + byte checks, recorded in the isa.h
comment); the three CP test encoders promoted into `rv32_encode.h` (local clones and
hand-rolled ADDI/BLT/SETRPC deleted); `CopyOp::pc/raw_instruction/issue_cycle` kept with
the TensorOp-parity justification comment; a TILE-address agreement check added to
`copy_engine_smoke_bench` (the isa.h "cannot drift" claim is now test-enforced); the
plan's own Phase-5 record corrected (the DRAMSim3 deadlock was reachable and FIXED
in-range, not left latent); orchestrator docs (README, onboarding incl. a stale
pre-wait_group TWAIT bullet, AGENTS.md blurb + structure, fpga_resource_budget copy-
engine row ≈2 M10K → total ≈190/557).

**Deferred hygiene (logged, non-blocking):** extract a shared `copy_test_support.h`
fixture header for the four `test_copy_*.cpp` files; collapse the scheduler's
TENSOR/COPY FIFO-gate near-clones and the TWAIT/CPWAIT/TMEMBASE issue-consumed arms
behind small helpers; reduce the six-way restatement of the §2.7 legality list to
one normative copy (spec §2.7) + pointers; pre-existing `trace_and_perf_counters.md`
gemv divergence-counter example drift (measures 128/8 today vs documented 64/4 —
predates this effort).

`consolidation-reviewer` over the full range (expected finds: dead staging helpers,
duplicated descriptor math between functional model and tests). Doc obligations table
below walked in full. `fpga_resource_budget.md` gains a copy-engine row
(sequencer + `copy_engine_max_inflight` × 128 B line buffers + one arbiter cell —
geometry estimate). `AGENTS.md` blurb + Project Structure, `README.md` capability line,
`onboarding.md` if workflow-visible.

---

## Documentation obligations (trigger table)

| Change | Doc |
|---|---|
| New ISA (3 instructions, panic `0xB`, descriptor semantics), new unit, §5.3/§5.7 arbitration, §10 rows (incl. the pre-existing stale-row fixes) | `resources/gpu_architectural_spec.md` |
| New source files (`copy_engine.*`), `TimingModel`/scheduler/scoreboard/memory-interface changes | `resources/perf_sim_arch.md` |
| New `Stats` counters, new hardware trace track, new `WarpRestReason`/`SchedulerIssueOutcome` values | `resources/trace_and_perf_counters.md` |
| Kernel-author-facing: intrinsics, descriptor contract, CPWAIT/barrier idiom, SIMT-vs-engine boundary rule | `resources/kernel_cc_programming_model.md` |
| New config params | spec parameter table + `perf_sim_arch.md` SimConfig list |
| New cross-stage accessors/edges | `timing_discipline.md` per-boundary inventory + lint + diagram snapshot |
| Capability visible to users | `README.md`, `resources/onboarding.md` |
| Resource estimate | `resources/fpga_resource_budget.md` |
| Deferred conversions / untested toggles | `UNTESTED.md` + Phase-5 table |
| Structure/blurb | `AGENTS.md` |

---

## Risks

1. **The Phase-3 cycle-identical gate is the load-bearing safety property.** The engine
   touches the memory interface structs, the DRAMSim3 FIFO default, the scheduler scan
   loop, and the `SharedMemoryUnit` pop gate — four places where an "inert" change can
   leak timing. If the gate fails, the leak is a bug to fix, not a tolerance to widen.
2. **Deadlock surface.** The shared response FIFO must keep draining: the engine's pop
   of a copy-range head is unconditional (pure bookkeeping — the SMEM write happens
   later under the grant, which it wins by priority), the cache's range-skip adds no
   early return before the ack drain, and the engine stops requesting when its id-range
   slots are full — so no dependency cycle exists through the ack-drain invariant, and
   FIFO occupancy stays bounded by `num_mshrs + copy_engine_max_inflight`. The one
   coupling is the accepted head-of-line corner (copy lines behind a deferred cache
   fill), which delays but cannot wedge. Phase 1 writes this argument down; Phase 3
   tests the nasty corners (deferred fill ahead of a copy line; engine response pending
   + SHST mid-serialization + writeback stall frozen).
3. **Silent-wrong-data hazards move from layout to synchronization.** A missing CPWAIT
   or barrier produces wrong numbers, not a fault (same class as the Phase-3 risk in
   `neatly-banking-tanager`). Containment is the same: every converted kernel validates
   against goldens, and the strongest oracles (prefill logits, decode trace) sit
   directly on `matmul_shared`.
4. **Priority inversion worry (bounded).** Engine-wins-write-ports could starve `SHST`
   in kernels that mix heavy engine traffic with SIMT stores. Structurally bounded (one
   cycle per row, DRAM-paced), and converted kernels remove exactly the `SHST`s that
   used to compete; `copy_write_port_blocked_shst_cycles` watches the residual
   (attention repacks are the case to check in Phase 5).
5. **Counter-width and FIFO-sizing couplings.** `uint8_t outstanding_copy` ↔
   `copy_fifo_depth ≤ 255` (validate, the tensor precedent); DRAMSim3 reserved capacity
   must include the engine or a full request FIFO can stall cache writes in a new way
   (validate + the Phase-3 dramsim3 bench check).
6. **Descriptor format lock-in.** The 2D shape becomes ISA. The TILE closed form is
   deliberately the shipping §2.2 layout, and LINEAR is generic — but if Phase 4/5 hits
   an expressiveness wall, the pause rule applies; the fallback is always the preserved
   SIMT path, never an ad-hoc mode.
7. **The payoff is deferred by design.** Issue headroom without warp
   specialization/TMEMST buys little at today's shapes (user-accepted). The risk is
   narrative, not technical: Phase 4's report must present the structural metrics
   (issue mix, MSHR relief, staging-warp independence) so the neutral cycle number
   isn't misread as failure.

## Explicit non-goals

- **Transpose / im2col / gather descriptor modes.** Computed operands stay SIMT.
- **Warp specialization and `TMEMST` / epilog overlap.** Enabled by this work,
  delivered by a separate effort.
- **A coherence fence** between same-launch SIMT global stores and engine reads.
- **SMEM→global, SMEM→SMEM, or TMEM-involved copies.**
- **Multicast** (one descriptor filling both parities or multiple regions).
- **Converting the `.S` reference kernels** — they remain SIMT-staging parity canaries.
- **Widening the array feed rate or any change to the staging buffer / §2.2 swizzle.**
  The engine consumes the shipping layout as-is; that is the point.
