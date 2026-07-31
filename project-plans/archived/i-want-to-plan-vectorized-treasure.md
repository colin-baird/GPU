# Shared Memory (Scratchpad) — Implementation Plan

## Context

The simulator today has no shared memory; the spec lists "Shared memory / scratchpad"
as a **Phase 1 Exclusion** (§10). We want a first-pass NVIDIA-style **32-bank scratchpad**
so SIMT kernels (tiled matmul, softmax staging) can stage data on-chip instead of going
through the L1/DRAM path. The motivating behavior is **bank-conflict-driven variable
latency**: a warp's 32 word accesses cost as many cycles as the most-loaded bank.

This plan adds GPR↔scratchpad load/store instructions that flow through the existing
**address generation unit (AGU / `LdStUnit`)** — exactly like global LD/ST — then hit a new
shared-memory backend through a **second decoupling FIFO**, mirroring the existing
addr-gen-FIFO → coalescing → cache structure but with no MSHR/external memory (the
scratchpad is on-chip BRAM).

### Decisions locked with the user
- **Scope: per-SM**, one scratchpad shared by all resident warps (enables inter-warp
  exchange; cross-warp races are the program's responsibility — same caveat global memory
  already has).
- **Access width: word-only (32-bit)**, 4-byte aligned. Bank = `(byte_addr >> 2) & 31`;
  consecutive words fall in consecutive banks.
- **GPR-only** (no accumulator-file involvement this pass).
- **No synchronization primitive** this pass (barrier hardware stays excluded).

### Recommended design choices (resolved during planning)
- **Reuse `ExecUnit::LDST`** for the new instructions rather than adding a 7th `ExecUnit`
  value. A new enum value would ripple through `NUM_REAL_EXEC_UNITS`, every per-unit stats
  array, the latency tables, and every `switch(ExecUnit)` — ~8 files. Reuse makes the
  scheduler issue gate, structural hazard, scoreboard, and opcoll self-select work
  unmodified. Verified cost: a single contained change in the writeback arbiter (below).
- **Dedicated custom opcodes** `custom-2`/`custom-3`, encoded as verbatim RV32I I-type
  load / S-type store, so AGU address math and immediate decode are reused with zero new
  logic.
- **Backend is a single self-contained execution unit** (`SharedMemoryUnit`) that both
  serializes bank conflicts *and* holds/presents the load writeback. Because it processes
  one warp fully before popping the next and the 32-lane result is known up front (the
  functional model precomputes it), a single in-flight result register suffices — no
  separate per-warp gather-buffer file is needed (simpler than the cache's gather buffer).

## Architecture / data flow

```
scheduler ──issue(ExecUnit::LDST)──▶ opcoll ──▶ LdStUnit (AGU, unchanged addr gen)
                                                      │  push by trace flag
                              ┌───────────────────────┴───────────────────────┐
                  is_load/is_store                              is_shared_load/is_shared_store
                              ▼                                                 ▼
                  addr_gen_fifo_ (existing)                       shared_mem_fifo_ (NEW, on TimingModel)
                              ▼                                                 ▼
                  CoalescingUnit ─▶ L1Cache ─▶ gather buffer        SharedMemoryUnit (NEW)
                                                       │              · bank-conflict serialize
                                                       │              · read/write SharedMemory store
                                                       ▼              · hold 32-lane load result
                                              WritebackArbiter ◀───────────────┘
                                              (two LDST-typed sources now)
```

Both FIFOs are `RegFifo<AddrGenFIFOEntry>` owned by `TimingModel` and committed in the
existing ungated `commit_cross_stage_fifos()` pass. The AGU stays a single address
datapath (one `pending_entry_`); only the **push target** is selected by op type, so a
global and a shared LD/ST can never be mid-address-generation simultaneously
(`unit_busy_[LDST]` spacing is inherited for free).

## Bank-conflict model (the core timing behavior)

Given 32 per-lane **byte** addresses, derive word `= addr>>2`, bank `= word & (banks-1)`.
Serialization is **bank-parallel and broadcast-aware** (mirrors `CoalescingUnit`'s
leader-election residual-mask loop, keyed on bank instead of line):

- Each processing cycle, service **one distinct word per bank** (up to `banks` words in
  parallel). Lanes reading the **same word** are merged into one access (broadcast),
  regardless of bank. Lanes whose bank is already claimed this cycle but whose word differs
  stay residual → next cycle.
- **Cycles = `max over banks of (distinct words mapping to that bank)`.** Conflict-free /
  fully-broadcast = 1 cycle; all-lanes-same-bank-distinct-words = 32 cycles.
- Total unit occupancy = `shared_mem_bram_latency_cycles + bank_conflict_degree`.

A pure helper `bank_conflict_degree(addresses)` (analog of `unique_line_count` in
`coalescing_unit.cpp`) is the single source of truth shared by the per-cycle drain, the
conflict histogram, and the "conflict-free" trace flag — so they cannot drift.

## ISA encoding

| Instr  | Opcode (custom) | Format | Semantics |
|--------|-----------------|--------|-----------|
| `SHLD` | `0b1011011` (custom-2, 0x5B) | I-type, `funct3=0x2` | `rd ← shmem[rs1 + imm_i]` |
| `SHST` | `0b1111011` (custom-3, 0x7B) | S-type, `funct3=0x2` | `shmem[rs1 + imm_s] ← rs2` |

Effective address is a **byte** address (`rs1 + imm`), 4-byte aligned — identical to global
LD/ST, so `evt.mem_addresses` stays a byte address and the AGU is untouched. Word/bank
derivation lives only in `SharedMemory` (functional) and `SharedMemoryUnit` (timing).
Non-`0x2` funct3 decodes as illegal (reserved for future sub-word widths).

## File-by-file implementation

Ordered so each step builds cleanly:

1. **`sim/include/gpu_sim/types.h`** — add `InstructionType::SHARED_LOAD`, `SHARED_STORE`.
   Do **not** add an `ExecUnit` value; `NUM_REAL_EXEC_UNITS` stays 6.
2. **`sim/include/gpu_sim/isa.h`** — add `OP_SHLD`, `OP_SHST`, `FUNCT3_SHW = 0x2`. Update
   the custom-opcode comment block.
3. **`sim/src/decoder.cpp`** — two new `case`s mirroring `OP_LOAD`/`OP_STORE`: set
   `type`, `target_unit = ExecUnit::LDST`, `has_rd` (true for load / false for store),
   `num_src_regs` (1 / 2), `imm = imm_i`/`imm_s`. Guard `funct3 != FUNCT3_SHW → INVALID`.
4. **`sim/include/gpu_sim/trace_event.h`** — add `bool is_shared_load = false;` and
   `bool is_shared_store = false;`. These (not `is_load`/`is_store`) drive AGU routing, so a
   shared op is invisible to the global coalescer.
5. **`sim/include/gpu_sim/functional/memory.h`** — new `SharedMemory` class: word-indexed
   `std::vector<uint32_t>`, byte-addressed `read32`/`write32` (OOB-tolerant, clamp like
   `LookupTable` — no fault path defined), `num_words()`, bulk `data()` for tests. Single
   per-SM instance; starts zeroed (scratch, no kernel-arg seed).
6. **`functional/functional_model.{h,cpp}`** — add `SharedMemory shared_mem_` member +
   accessor, zero it on reset/init, and two `execute()` cases routing to
   `shared_mem_.read32/write32` and populating `evt.results`/`evt.store_data`/
   `evt.mem_addresses`/the new flags. **Do not add `SHARED_LOAD` to the writeback-exclusion
   list** at `functional_model.cpp:262-265` — the existing `has_rd` path then writes the
   GPRF exactly as global `LOAD` does (verified: `LOAD` is absent from that list today).
7. **`config.{h,cpp}`** (+ JSON/CLI) — add `shared_mem_size_words` (default 4096 = 16 KB),
   `shared_mem_fifo_depth` (default 4), `shared_mem_banks` (default 32, power-of-two),
   `shared_mem_bram_latency_cycles` (default 1). `validate()`: each `>= 1` (FIFO depth 0
   deadlocks), banks power-of-two and `<= WARP_SIZE`.
8. **`stats.h`** (+ `report`/`report_json`) — add `shared_mem_loads`, `shared_mem_stores`,
   `shared_mem_bank_conflicts` (defined as `Σ(degree-1)` extra cycles),
   `shared_mem_conflict_histogram[WARP_SIZE]` (index N-1 = accesses of degree N, mirrors
   `unique_lines_histogram`). Scheduler shared-FIFO-full stalls fold into the existing LDST
   counter for now (split later only if analysis needs it).
9. **`timing/ldst_unit.{h,cpp}`** — add a `shared_mem_fifo_` back-pointer + setter; at the
   push point, select target FIFO by `pending_entry_.next().trace.is_shared_*`; gate the
   shared push on `!next_writeback_stall()` identically to today. Expose
   `current_shared_fifo_size()`/`current_shared_fifo_capacity()`. Keep `fifo_total_pushes_`
   as a combined either-FIFO push count.
10. **`timing/shared_memory_unit.{h,cpp}`** (NEW) — `ExecutionUnit` + `RegisteredStage`,
    `get_type() == ExecUnit::LDST`. Pops `shared_mem_fifo_`; runs the residual-mask
    bank-parallel drain (helper `bank_conflict_degree`); counts down
    `bram_latency + degree`; for a load, holds the 32-lane `evt.results` and presents
    `current_has_result()`/`consume_result()` (drop x0-dest, mirroring `loads_dropped_x0`);
    for a store, just occupies the cycles then releases. Single in-flight (does not pop the
    next entry until its result is consumed — same hold-on-stall discipline as other units).
    Records `shared_mem_*` stats + histogram on pop. Model on `coalescing_unit.cpp`.
11. **`timing/writeback_arbiter.cpp`** — **highest-risk change.** Replace the single
    last-wins `ldst` capture (lines 78-84) with a **deterministic single-winner pick among
    all LDST-typed sources** (e.g. fixed priority global-gather > shared, loser holds and
    re-presents next cycle since `consume_result()` is a pure read). Preserve the
    `writeback_stall_` rule (a chosen load preempting a *due* fixed/divide writeback still
    freezes). `count_fixed_with_result()`/`first_fixed_with_result()` already exclude LDST,
    so the binding-bitmap asserts (lines 99-102) are unaffected. Add an invariant comment:
    at most one LDST source retires per cycle; the other defers one cycle (bounded — each is
    independently rate-limited by its own backend). Add a dedicated test (below).
12. **`timing/warp_scheduler.cpp`** — in the LDST issue branch, select which FIFO's
    size/capacity to gate against by `decoded.type` (shared vs global). The shared
    instructions already enter this branch via `target_unit == LDST`; `unit_busy_[LDST]`
    spacing is shared. The issued-but-not-pushed term stays a conservative single counter
    (can only over-count → never overflows a FIFO); document the conservatism.
13. **`timing/timing_model.{h,cpp}`** — add `RegFifo<AddrGenFIFOEntry> shared_mem_fifo_`;
    construct `SharedMemoryUnit`; wire both FIFOs into `LdStUnit`, register the unit as a
    `wb_arbiter_->add_source(...)`; insert its `seed_next()`/`evaluate()` in the back-to-front
    sweep near `coalescing_->evaluate()` and its `commit()` near the other units (honoring
    writeback-stall gating per `timing_discipline.md`); add `shared_mem_fifo_.commit()` to
    `commit_cross_stage_fifos()`; add a "Shared Memory" hardware trace track + snapshot
    fields mirroring the coalescer.
14. **Tests + docs** (below).

## Highest-risk areas

- **Writeback arbiter two-LDST-source handling (step 11).** The only arbitration invariant
  that changes. Verified the bitmap asserts are insulated; the work is a deterministic pick
  + proving the loser holds (not drops). Cover with a targeted test.
- **Dual-FIFO occupancy gate (step 12).** The conservative single issued-counter must never
  let either FIFO overflow — document or split counters if exactness is wanted.
- **Functional GPRF-write routing (step 6).** A stray exclusion-list entry would silently
  drop shared-load results. Verified the correct behavior is to leave `SHARED_LOAD` off the
  list.
- **Sweep placement / stall gating of `SharedMemoryUnit` (step 13).** As a load writeback
  source it must follow the same writeback-stall freeze discipline as the other units; get
  the seed/evaluate/commit ordering right per `timing_discipline.md`.

## Documentation obligations (project trigger table)

- **`resources/gpu_architectural_spec.md`**: new ISA subsection (e.g. §2.4 "Shared Memory
  Access" — encoding, word-only, GPR-only, byte-addressed) and new memory subsection (e.g.
  §5.7 "Shared Memory / Scratchpad" — per-SM scope, 32-bank mapping, second decoupling FIFO,
  bank-conflict serialization, fixed BRAM latency, no sync). **Remove** the "Shared memory"
  row from §10 Phase 1 Exclusions but **keep barrier/sync explicitly excluded**. The §2.2.1
  / §7.1 "accumulator↔shared-memory move once shared memory lands" notes stay accurate (those
  remain a future custom-0 feature, distinct from these custom-2/3 GPR ops).
- **`resources/perf_sim_arch.md`**: add `shared_memory_unit.{h,cpp}`, the `SharedMemory`
  class, and the second cross-stage FIFO.
- **`resources/trace_and_perf_counters.md`**: document the new `Stats` counters/histogram
  and the shared-mem trace track.
- **`resources/timing_discipline.md`**: add `shared_mem_fifo_` to the cross-stage-FIFO
  inventory and `SharedMemoryUnit` to the evaluate-sweep ordering.
- **`README.md` / `resources/onboarding.md`**: shared memory is user-visible (new
  instructions + config knobs) — add a short note and the new config fields.
- **`UNTESTED.md`**: only if any step ships without targeted coverage.

## Verification

Build: `cmake -B build && cmake --build build -j8`.

**Catch2 unit tests** (mirror `coalescing_unit`/`divide_unit` test style — isolated stage,
nullptr-tolerant back-pointers, direct FIFO drive):
- `bank_conflict_degree` purity: all-same-word → 1; stride-1 words (each lane own bank) →
  1; stride-32 words (all one bank, distinct) → 32; k-way for k∈{2,4,8,16,32}; mixed
  broadcast+conflict.
- `SharedMemoryUnit` occupancy = `bram_latency + degree` for degree∈{1,2,4,8,16,32}; stats
  + histogram increment correctly; x0-dest load dropped without writeback.
- **Arbiter two-LDST-source test**: global gather + shared result ready same cycle → exactly
  one retires, the other retires next cycle (no double-retire, correct scoreboard clears);
  a due fixed/divide writeback still triggers `next_writeback_stall()` when either load takes
  the port.

**Integration kernels** (full `TimingModel`, assembled into instruction memory):
- Store-then-load same warp → GPRF gets the value (functional correctness).
- Cross-warp visibility: warp 0 `SHST`s, warp 1 `SHLD`s the same word and reads it —
  proves per-SM scope.
- Conflict latency end-to-end: 32-way-conflict kernel vs conflict-free kernel; cycle delta
  ≈ `31 × num_accesses` (+ BRAM latency).
- Mixed global + shared kernel: both FIFOs and both writeback paths coexist; addr-gen
  spacing serializes them.

**Regression + benchmarks**: full suite via
`bash ./tests/run_workload_benchmarks.sh --build-dir build`; A/B with
`python3 tools/bench_compare.py --baseline <ref>` to confirm no regression on existing
workloads (shared-mem path is opt-in via the new instructions, so global-memory benchmarks
should be unchanged). Clear `tools/.bench_history.db` before A/B on the uncommitted tree.
