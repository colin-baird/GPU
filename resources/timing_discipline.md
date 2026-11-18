# Cross-Stage Signaling Discipline (Timing Model)

## Purpose

The cycle-accurate timing model in `sim/` uses a two-phase `evaluate()` /
`commit()` pattern intended to mimic synchronous-logic hardware: every stage's
`evaluate()` should compute a *new* state (`next_*`) from the *committed*
state (`current_*`), and `commit()` flips `next_* → current_*` at the cycle
boundary. When stages instead read mutable members that other stages write
mid-evaluate, correctness silently depends on the order in which `tick()`
calls those stages — and that fragility produces real bugs. The recently
fixed fetch/decode reorder (commit `0383f04`) is the canonical example: the
fetch stage read `output_consumed_` before decode mutated it, capping
frontend throughput at 1 instr per 2 cycles. This document classifies every
cross-stage signal in the timing model so that future stages can be added
(or reordered) without re-discovering hazards of this kind.

## Tick discipline

Each non-panic tick of `TimingModel::tick()` runs three steps in this
fixed order. Each step is a loop over a declared `constexpr` array of
`TickStage` entries in `sim/src/timing/timing_model.cpp` — `kNormalSeed`,
`kNormalEvaluate` and `kNormalCommit` (the panic branch's are `kPanicSeed`,
`kPanicEvaluate` and `kPanicCommit`) — with the rationale for a position
beside the entry; `seed_stage()`, `evaluate_stage()` and `commit_stage()`
map an entry to its step, and an entry with no step in that phase throws.
The summary below is the contract every new stage must respect.

0. **seed phase.** Every stage with cross-cycle carry-forward state
   runs `seed_next()` — `next_* = current_*` for each double-buffered
   field — so `evaluate()` is a pure function of committed state and a
   frozen cycle (skipped `commit()`) re-runs identically. This covers
   `scoreboard`, `branch_tracker`, `scheduler`, `opcoll`, the seven canonical
   units (`ALU`/`MULTIPLY`/`TENSOR`/`COPY`/`DIVIDE`/`SFU`/`LDST`) plus the
   `SharedMemoryUnit`, `decode`, `gather_file`, `coalescing`, `panic`, and
   each `WarpState`'s `seed_next()`. Cross-stage `RegFifo` peers do not seed (their `seed()`
   is a no-op by design).

1. **evaluate phase (back-to-front sweep).** The sweep runs
   in *reverse* dataflow order so every combinational-backward producer
   runs before its consumer, and every REGISTERED forward edge reads
   committed (`current_*`) state. Order:
   `wb_arbiter -> gather_file -> {cache.evaluate -> mem_if.evaluate_fabric
   -> mem_if.evaluate_dram -> cache.drain_write_buffer} -> coalescing ->
   copy_engine -> tensor -> shared_mem_unit -> alu/mul/div/sfu/ldst ->
   opcoll -> [ECALL retirement off opcoll's committed output] -> fetch ->
   decode -> scheduler`.
   Two amendments to a literal back-to-front tail:
   - **`fetch.evaluate()` runs before `scheduler.evaluate()`** — a
     documented ordering carve-out. The scheduler's `evaluate()` does an
     `instr_buffer.pop()`, a committed-state mutation; `fetch`'s
     `will_be_full` check deliberately reads *committed* instruction-buffer
     occupancy and must not see the scheduler's same-cycle pop. Running
     the scheduler first would create a combinational-forward edge into
     `fetch`. Running `fetch` first preserves the conservative committed
     read.
   - **the execution units evaluate before `fetch`/`decode`/`scheduler`**
     — required so the ALU's combinational-backward branch redirect is
     asserted before the frontend reads it.
   The `cache.evaluate -> mem_if.evaluate_fabric -> mem_if.evaluate_dram
   -> cache.drain_write_buffer` quadruple is kept contiguous as one
   ordering unit (the memory-ordering carve-out; the fabric/DRAM CDC
   split is DRAMSim3-specific and a no-op for `FixedLatencyMemory`).
   The ECALL-retirement step between `opcoll` and `fetch` reads
   `opcoll_->current_output()` and stages `warps_[w].active_.set_next(false)`
   plus drives the `deactivation_request_` Wire consumed same-cycle by
   `fetch.evaluate()`.

2. **commit phase.** Every stage flips `next_* -> current_*`, **except**
   the freeze domain (the seven canonical units `ALU`/`MULTIPLY`/
   `TENSOR`/`COPY`/`DIVIDE`/`SFU`/`LDST`, `opcoll`, `scheduler`) which self-gate
   `commit()` on the sample of `WritebackArbiter::current_writeback_stalled()`
   each took at the top of its `evaluate()` — a frozen stage skips the flip
   and holds. The stall is REGISTERED backward: the arbiter computed it last
   cycle and every member consumes the committed value, so the whole domain
   freezes and thaws on the same edge. **The `SharedMemoryUnit` is exempt from
   this freeze** (its BRAM read pipeline is independent of the GPRF write
   port; row 16 / row 20) and commits every cycle. The stages are
   independent at commit time, so order is for traceability only:
   `fetch, decode, scheduler, opcoll, units, coalescing, cache, mem_if,
   wb_arbiter, gather_file, panic, per-warp warp.commit /
   instr_buffer.commit(flush_bit), [panic-flush counter compensation, when
   armed], scoreboard, branch_tracker`,
   followed by `commit_cross_stage_fifos()` (a single ungated pass that
   applies `addr_gen_fifo_`, `shared_mem_fifo_`, `mem_responses_`, `mem_write_acks_`, and
   `dramsim3_request_fifo_` pop-then-push atomically), and the optional
   panic-flush cascade if armed at top-of-tick.

`PipelineStage` (`sim/include/gpu_sim/timing/pipeline_stage.h`)
formally exposes `evaluate`, `commit`, `reset` as part of the
discipline contract. Pipelined stages add their own `seed_next()`
method (not a virtual on `PipelineStage` — `TimingModel::seed_stage()`
calls each one by name for its seed-array entry).
REGISTERED back-pressure signals are `const` accessors that read only
the producer's own committed (`current_*`) state, stable across the
evaluate phase. COMBINATIONAL back-pressure signals are transient
`next_*()` accessors asserted by the downstream stage and read backward
by the upstream one within the cycle (the back-to-front sweep guarantees
the producer runs first). `ExecutionUnit` is a separate hierarchy (units
produce results consumed by `WritebackArbiter` rather than participating
in the unified evaluate/commit fan-in) and shares the same convention.

The **panic-branch tick** in `TimingModel::tick()` follows a parallel
but reduced sequence: a smaller seed set (`gather_file`, `coalescing`,
warps, `panic`, `scoreboard`), cache/mem_if evaluates plus `discard_writeback_results()`
(a gather-buffer drain only), but no `scheduler`/`opcoll`/`fetch`/`decode` —
and no `wb_arbiter` — evaluates; cross-stage FIFO commit
still runs; the controller's `evaluate()` advances the panic FSM and
returns early when `panic_->is_done()` latches. See the `kPanic*` arrays
in `sim/src/timing/timing_model.cpp` for the contrast.

## Signal classifications

Every cross-stage signal in the timing model is classified along **two
independent axes**.

### Cycle axis — when is the read sampled?

Two values, mechanically distinguishable by the accessor's name prefix:

#### REGISTERED (`current_*`)

The producer writes its `next_*` slot during `evaluate()`. `commit()`
latches `next_* → current_*`. The consumer reads the producer's
`current_*` only — never `next_*`. Result: a guaranteed 1-cycle handshake,
independent of `tick()` ordering.

```
cycle N    : producer.evaluate()  -> writes producer.next_X
           : consumer.evaluate()  -> reads producer.current_X (still old)
           : producer.commit()    -> next_X → current_X
cycle N+1  : consumer.evaluate()  -> reads producer.current_X (now new)
```

This is the default for any state whose effect should reach the consumer
on a later cycle: PCs, scoreboard bits, `branch_in_flight`, opcoll
busy/cycles, execution-unit `result_buffer_`, `instr_buffer` entries,
back-pressure `current_busy()` signals.

Accessors that return committed state are named `current_<noun>()` or
`current_<adjective>()` per the postfix design language below.

#### COMBINATIONAL backward control (`next_*`)

The COMBINATIONAL classification is **backward control only** — there
are no combinational-forward data edges in the timing model. A `next_*`
cross-module read is a *back-pressure or control* signal: a downstream
stage asserts a freshly-computed transient during its own `evaluate()`,
and an *upstream* stage reads it the same cycle to decide whether to
advance, hold, or flush. The back-to-front evaluate sweep guarantees
the downstream producer runs before the upstream consumer.

```
cycle N    : downstream.evaluate()  -> asserts downstream.next_X (transient)
           : upstream.evaluate()    -> reads downstream.next_X this cycle
                                      (sweep runs downstream first)
```

A COMBINATIONAL edge requires a comment at the call site identifying the
producer, the consumer, and the tick-order dependency. The
COMBINATIONAL-backward edges in the model are:

- `WritebackArbiter::next_busy()` — read by `PanicController` via the
  wired drained-query callable, and post-commit by
  `TimingModel::pipeline_drained()` / `execution_units_drained()` (row 14).
  Its body ORs a `Wire<bool> busy_` term (driven at the end of
  `WritebackArbiter::evaluate()` when a winner is picked) with a post-commit
  scan of each source's `current_has_result()`. The Wire term is what makes
  this COMBINATIONAL-backward and is load-bearing: a source's
  `current_has_result()` read *after commit* can be true for a result the
  source produced this cycle that the arbiter could not consume until next
  tick — so a committed-state scan alone would report "drained" one cycle
  early. The same-cycle `busy_` Wire closes that gap (see
  `writeback_arbiter.cpp` `next_busy()`).
- `L1Cache::next_stalled()`, `next_stall_reason()`, and `next_cmd_stall_reason()`
  — read by **trace-only** consumers post-commit for stall classification
  (rows 9, 10). **Not** read by `CoalescingUnit`: the coalescing handshake is
  `next_cmd_ready()` (next bullet). `timing_model.cpp` notes these sibling
  Wires are retained for trace classification, not consulted by coalescing.
- `L1Cache::next_cmd_ready()` — the cache's per-cycle command-port
  admission Wire; read by `CoalescingUnit::evaluate()` as a same-cycle
  ack. Note that `next_cmd_ready()` uses an asserted=admitted polarity
  rather than asserted=blocking — see the polarity section below for the
  exception.
- `ExternalMemoryInterface::next_request_stall()` — read by `L1Cache`
  (row 15).
- `ALUUnit::next_redirect()` — read by `FetchStage`, which registers it
  once at the front end's boundary and applies it the next cycle;
  `DecodeStage` reads the registered copy (rows 1, 5, 12).

A combinational-*forward* `next_*` read — a downstream stage's `next_*`
read by an upstream-of-it consumer along the data direction — is
**forbidden**: it collapses a cycle of pipeline depth. The
`tools/lint_timing_naming.py` cross-module pass checks every
`other->next_*()` read against the real evaluation order — the
`TickStage` evaluate arrays in `timing_model.cpp` and the member each
`evaluate_stage()` case calls (`tools/pipeline_order.py`): in every
sweep that runs both modules the producer's first step must come before
the reader's, and a read no sweep can order fails too. Accepted reads
sit in its `ORDER_EXCEPTIONS` table, each with a reason; a row that
matches no read also fails. In strict mode the lint fails if the AST
layer cannot run; `--skip-cross-module` is an explicit local opt-out for
header-only checks. `tools/test_lint_timing_naming.py` (ctest
`timing_naming_lint_selftest`) tests the order check itself.

Accessors that return a transient backward signal are named
`next_<noun>()` or `next_<adjective>()`.

### Direction axis — what does the edge mean architecturally?

The direction axis is *implied* by the cycle axis. A REGISTERED
(`current_*`) edge carries forward data along the dataflow direction; a
COMBINATIONAL (`next_*`) edge carries backward control against it. The
axis remains useful as diagram metadata (it sets the rendered edge
style) but it is not an independent classification.

- **forward-data** — REGISTERED. The consumer reads committed payload
  flowing upstream→downstream. Examples: fetch → decode
  `current_output()`, opcoll → unit `current_output()`, unit →
  wb_arbiter `current_has_result()`.
- **back-pressure / control** — either REGISTERED (a stall the consumer
  reads from committed state, whether that state is the consumer's own —
  `OperandCollector::current_busy()` — or the producer's registered verdict
  from last cycle — `WritebackArbiter::current_writeback_stalled()`) or
  COMBINATIONAL (a transient asserted this cycle and read backward, e.g.
  `L1Cache::next_stalled()`, `ALUUnit::next_redirect()`).

Worked example (REGISTERED back-pressure): `OperandCollector` exposes
`current_busy()`, a `const` accessor reading only its own committed
`current_busy_` slot. The scheduler does not read it for *issue gating*
— issue availability is predicted scheduler-side; `current_busy()`
survives only for the panic-drain query and post-commit observers.

Worked example (REGISTERED back-pressure, producer-side verdict):
`WritebackArbiter::current_writeback_stalled()` reads a `PulseReg<bool>`
(`writeback_stalled_`) the arbiter committed at the end of the *previous*
cycle. The stall *equation* — either LDST-typed source (the gather buffer
or the `SharedMemoryUnit`) preempting a fixed-latency or due-divide
writeback — stays a private `Wire<bool>` inside the arbiter's `evaluate()`;
what crosses the stage boundary is the register, so the freeze lands one
cycle after the collision. Each member of the freeze domain samples the
accessor **once, at the top of its `evaluate()`**, into a member and gates
its `commit()` on that sample; sampling at one point keeps every member on
the same rank, which is what makes the domain freeze and thaw as one. The
lag is covered at the writeback faces by a **skid rank**: each fixed-latency
unit's `skid_buffer_` (`Reg<WritebackEntry>`) copies `result_buffer_` on
every unfrozen edge, and `current_has_result()` / `consume_result()` return
the skid entry while the registered stall is high and the result entry while
it is low — so a result that matured during the lag cycle is not lost and no
issue-to-writeback offset changes. The `SharedMemoryUnit` is exempt — it
never reads this signal (row 20).

Worked example (COMBINATIONAL backward): `ALUUnit::next_redirect()` is a
single-slot transient, reset at the top of the ALU's `evaluate()` and driven
in the same `evaluate()` in which a branch resolves. The execution units are
sequenced before the frontend in the evaluate sweep, so `FetchStage` reads
this cycle's fresh value and stages it into its boundary register; the flush
lands the next cycle from that REGISTERED copy, which `DecodeStage` reads too
(rows 1, 5, 12). The transient's reach is therefore one stage — the register
that captures it — and no combinational cone runs from the resolve into the
instruction image's address.

## State primitives (`reg.h`)

The classifications above are *encoded* by four typed primitives in
`sim/include/gpu_sim/timing/reg.h`. They make the discipline structural:
a same-cycle-visible mutation cannot be written by accident.

| Classification | Primitive | Encoding |
|----------------|-----------|----------|
| REGISTERED (`current_*`) | `Reg<T>` | `current()` committed read; `set_next()`/`next_mut()` stage; `commit()` latches; `seed()` re-establishes `next_ = current_`. `initialize(value)` (used in constructors/reset paths) writes BOTH slots — semantically `set_next(value); commit();` without an evaluate boundary, for sized containers (`Reg<std::vector<...>>`) or non-default seeds. Both latches **skip their copy when no write was staged this cycle** (see "The dirty-flag skip" below) |
| REGISTERED FIFO | `RegFifo<T>` | `current()` committed deque; `stage_push()` / `stage_pop()` stage intents; `commit()` applies pop-then-push; `seed()` is a no-op. Multi-push via a `staged_pushes_` deque and multi-pop via a `pops_` counter cover cross-clock-domain consumers that need >1 push or >1 pop per cycle. `pushes_staged()` / `pops_staged()` peek the staged counts; optional single-enqueue-port arbitration via `port_claimed()` / `claim_port()` — first claimer this cycle wins, the flag clears at `commit()` |
| **MEMORYLESS PULSE** | `PulseReg<T>` | `current()` last cycle's latched pulse (T{} when no driver); `set_next()`/`next_mut()` stage; `commit()` latches **and resets `next_` to T{}**; `seed()` defaults `next_` to T{} too. `initialize(value)` is also provided for completeness. Producer must drive every cycle it wants a value to latch; silence latches T{} |
| COMBINATIONAL backward (`next_*`) | `Wire<T>` | `drive()` asserts; `value()` reads; `reset()` restores the constructor-supplied default (or `T{}`). No committed twin, no `commit()`. The parameterized default is used at e.g. `L1Cache::fill_installed_set_{-1}` where `reset()` restores `-1` rather than `0` |

### The dirty-flag skip

`Reg<T>` carries a `dirty_` flag set by `set_next()` / `next_mut()` and
cleared by `seed()` / `commit()` / `reset()` / `initialize()`, maintaining one
invariant:

> `dirty_ == false` ⇒ `next_` is value-equal to `current_`.

Both latches early-out when clean, so a register nothing wrote this cycle
copies nothing. This is a pure simulator optimization with no hardware
meaning — the modeled behavior, and every simulated cycle count, is
unchanged. It matters because the copies are not cheap in aggregate: measured
on `gpt2_block_cc_real`, the model performs **173 seed/commit calls per
simulated cycle** and, before the skip, moved **24.9 KB per cycle**. Three
one-entry `Reg<AddrGenFIFOEntry>` slots (~816 B each, embedding a 32-lane
`TraceEvent`) plus the MSHR vector — all written on under 4% of cycles — were
a third of that traffic on their own.

Two rules follow for anyone writing a stage:

1. **A read-only walk of the staged value uses `next()`, not `next_mut()`.**
   `next_mut()` hands out a mutable reference and must arm the flag
   unconditionally, so a mutable scan pins its register dirty every cycle.
2. **Self-seeding is spelled `X.seed()`, never `X.set_next(X.current())`.**
   The two are semantically identical, but the second arms the flag and
   defeats the skip. `L1Cache` (which has no `seed_next()` and self-seeds its
   carry-forward registers at the top of `evaluate()`) and
   `FetchStage::evaluate()`'s REGISTERED hold both use `seed()` for this
   reason; spelled the other way they cost ~15 GB of pointless copying on one
   GPT-2 block.

One deliberate non-application: the fixed-latency units (ALU, MULTIPLY, SFU)
open `evaluate()` with an unconditional `result_buffer_.set_next(WritebackEntry{})`,
which arms the register every cycle. It is NOT guarded on
`result_buffer_.next().valid`, because those units set `wb.valid = writes_back`
while populating every other field regardless — an op with `rd == 0` leaves the
slot invalid but fully populated, so a guard keyed on `valid` would stop
scrubbing fields that the unconditional write currently clears. The write is
serving as those units' seed (the ALU has no `seed_next()` at all), and making
it skippable means restructuring the fill path to leave the slot either
all-default or fully valid. Measured worth: ~1.4 GB per GPT-2 block, about 6%
of the post-skip copy traffic — not enough to justify the change. The right
long-term home for these slots is `PulseReg<T>`, whose semantics they are
hand-rolling.

The invariant is checkable rather than merely asserted by review: configure
with `-DGPU_SIM_REG_VERIFY=ON` (plus assertions enabled) and every clean
`seed()`/`commit()` compares the two slots and aborts on a mismatch. Running
the regression suite under that build is what licenses the skip after any
change to `Reg<T>` or to a staging call site. `-DGPU_SIM_REG_STATS=ON` adds
the complementary per-register census (call counts, armed fraction, bytes
moved, and armed-but-value-unchanged commits) printed at exit — the tool for
finding the next rule-1 or rule-2 violation. Both options are OFF by default
and compile out entirely.

A class owning registers derives `RegisteredStage` and enrolls each
primitive once in its constructor body, in one of two groups:
`register_state(&r1, &r2, ...)` for the gated group and
`register_state(Ungated{}, &r3, ...)` for state that must latch even on
a frozen cycle. `seed_all()` / `reset_all()` drive both groups, so a
newly added field cannot be forgotten. A `commit()`-gated stall wraps
the **whole** `commit_all()`, which latches the gated group: a frozen
stage freezes those registers together, and the unconditional
`seed_all()` (run in `tick()`'s seed phase) keeps the frozen
re-evaluation idempotent. `commit_ungated()` latches the ungated group;
the owner calls it every cycle ahead of the freeze gate (the ALU's
reconvergence walks and redirect slots, the tensor unit's
completion-decrement latch, the divide's completion-slot valid, the
scheduler's producer samples). The writeback stall's freeze is driven from the
sample of `current_writeback_stalled()` taken at the top of the stage's
`evaluate()`, so the gate reads one value per cycle for the whole stage.

`Reg::current()` is the only cross-stage / cross-cycle read.
`Reg::next()` is an *intra-stage* staged read (a producer reading back a
value it staged earlier this `evaluate()`); a cross-module `next()` read
is the forbidden combinational-forward edge and is lint-enforced.

**`Reg::current_mut()` does not exist.** A register's Q does not change
between clock edges, so a mid-cycle write to the committed slot has no
synthesis analog. The five patterns that would need `current_mut()` are
encoded directly: redirect-flush via combinational `Wire`-gated reads
at the consumer, post-commit consumed-marks via co-staged push +
pending-clear, memoryless-consumer slots via `PulseReg<T>` (whose
`commit()` resets `next_` to T{}), deferred-claim dual-writes via
`Wire<bitset>` OR-mixed with the committed flag, and test-hook
dual-writes via explicit `seed_all()` calls before arming the staged
slot. The lint enforces that `current_mut(` cannot reappear.

The legitimate dual-write is `Reg::initialize(value)` (and
`PulseReg::initialize(value)`), used in constructor and `reset()` paths
that need both slots seeded — semantically `set_next(value); commit();`
without an evaluate boundary. Use it to size a `Reg<std::vector<...>>`
or seed a non-default value before any evaluate runs; it is *not* a
backdoor for mid-cycle writes.

### Cross-stage state owned by TimingModel

State whose producer and consumer live in different stages lives on
`TimingModel` (a peer of both, not a member of either), borrowing the
`WarpState[]` ownership precedent. Each touching stage holds a typed
back-pointer wired at construction (nullptr-tolerant for test fixtures).
Two primitive shapes are in use:

**Cross-stage `RegFifo<T>` (commit-disciplined queues).** Sites:
`addr_gen_fifo_` (LdStUnit ⇄ CoalescingUnit),
`shared_mem_fifo_` (LdStUnit ⇄ SharedMemoryUnit),
`mem_responses_` / `mem_write_acks_` (mem_if ⇄ cache),
`dramsim3_request_fifo_` (fabric ⇄ DRAM clock stages).

- The producer conditions `stage_push()` on the appropriate backward
  stall in its `evaluate()` — the literal simulator translation of the
  RTL `wr_en && !stall` AND-gate. For the memory-side FIFOs that is a
  `Wire`. The `LdStUnit`'s pushes have **no** stall term: the LDST unit is
  outside the writeback freeze domain (spec §4.7), and admission was
  settled before the walk, so a finished entry pushes unconditionally.
  The consumer calls `stage_pop()` unconditionally (modulo its own pop
  decision).
- `TimingModel::commit_cross_stage_fifos()` runs a single ungated
  `commit()` pass after every per-stage `commit_all()` and applies
  pop-then-push atomically on each FIFO.
- On a frozen cycle: producer's pipeline registers freeze
  (`commit_all()` early-returns), producer's evaluate skips
  `stage_push`, consumer's `stage_pop` still applies — the FIFO
  shrinks; the held push lands on the resumed cycle. Matches RTL
  exactly.

**Cross-stage `Wire<T>` (mid-tick control signals).** Sites:
`deactivation_request_` (TimingModel's ECALL retirement step →
`FetchStage::evaluate()` eligibility mask),
`instr_buffer_flush_request_` (FetchStage's `apply_redirect()` →
per-warp `InstructionBuffer::commit(flush_bit)` invoked from
`TimingModel::tick()`'s commit phase), and `panic_issue_inhibit_`
(TimingModel's top-of-tick panic observation → `WarpScheduler::evaluate()`
issue suppression, defect D2 / spec §4.8). All three are reset at
top-of-tick, driven mid-tick by the producer, consumed later in the same
tick. None participates in `commit_cross_stage_fifos()` — Wires have no
commit. Per-boundary inventory rows below document each consumer.

### Wire-reset convention

Three reset-placement conventions are in use for `Wire<T>`. Each Wire's
declaration comment names which convention it follows:

| Convention | When | Sites |
|------------|------|-------|
| **Top-of-tick** (in `TimingModel::tick()`'s seed phase) | Cross-stage same-tick signals whose producer drives mid-tick and whose consumer reads later in the same tick. The wire's role is one full tick; the next tick reseeds before any driver runs | `deactivation_request_`, `instr_buffer_flush_request_`, `panic_issue_inhibit_` |
| **Top-of-evaluate** (producer's `evaluate()` reset) | Cross-stage same-cycle backward stalls driven by a single producer's evaluate and consumed back-to-front the same cycle | `next_redirect_` (`ALUUnit::evaluate()` top-reset); cache stall Wires; `request_stall_` on each `ExternalMemoryInterface` backend (reset at top of `evaluate_fabric()`, driven at its end — `MemPortLink`'s at the end of its `evaluate_dram()`, row 32); `DRAMSim3Memory::next_port_claimed_` (intra-cycle outbound fabric-port arbitration: reset at the top of `advance_fabric_port()`, driven by whichever of the burst continuation / queued-command issue / same-cycle direct submit takes the port — consumed later in the same `evaluate_fabric()` by `submit_read`/`submit_write`, so it is top-of-evaluate, unlike `LoadGatherBufferFile`'s end-of-commit wire of the same name); `WritebackArbiter::busy_` (the Wire behind `next_busy()`, reset at top of evaluate, driven when a winner is picked) |
| **End-of-commit** (owner's `commit()` tail reset) | Intra-class same-tick staging slots driven during the owner's `evaluate()` or arbitration step and consumed at the owner's `commit()` | `next_port_claimed_`, `next_release_` (LoadGatherBufferFile); `push_staged_this_cycle_` (LdStUnit); the execution-units' `busy_this_cycle_` / `accepted_this_cycle_` (ALUUnit uses a single `processed_this_cycle_` Wire); `DivideUnit::next_drain_` (driven by the arbiter's `consume_result()` when DIVIDE wins the port — a pure read staging the completion-slot clear, which `DivideUnit::commit()` applies **before** its freeze gate and before resetting the wire; the completion-slot clear is the one piece of divide state outside the freeze, because a held due divide can be granted the port on a frozen cycle and a gated clear would re-present the same result and drain it twice) |

The writeback stall is **not** in this table: it is a registered
back-pressure edge, not a Wire crossing a stage boundary. Its *equation*
survives as an arbiter-private `Wire<bool>` — reset at the top of
`WritebackArbiter::evaluate()`, driven when an LDST-typed source preempts a
due writeback, and read back at the end of the same `evaluate()` to stage
`writeback_stalled_` — so it never leaves the class that drives it
(the arbitration event is observable only as the
`fixed_writeback_preempted_cycles` counter; nothing gates on the Wire).

The key distinguishing question is **the wire's role across time**: a
wire whose producer and consumer are *different stages* within one tick
resets at top-of-tick (the next tick is when the producer reseeds). A
wire whose producer and consumer are the *same owner* (driven during
its `evaluate()`/arbitration and consumed at its `commit()`) resets at
end-of-commit because the wire's role ends at that cycle's commit
boundary. Cross-stage same-cycle stalls reset at the producer's
evaluate-top because the producer is sole driver and any upstream read
must see this cycle's freshly-driven value.

### Setter nullptr-tolerance convention

Every back-pointer setter on a stage class (`set_addr_gen_fifo`,
`set_response_queues`, `set_request_fifo`, `set_deactivation_request`,
`set_instr_buffer_flush_request`, …) follows this convention:
**nullptr → no-op behavior at the primary consume site; never a fallback
to a legacy non-faithful path.** A test fixture that omits the setter
sees the primary consume call become a no-op (e.g.
`current_has_response()` returns false; the eligibility mask becomes
zero; the flush wire becomes inert). Payload accessors guarded by a
sibling REGISTERED predicate (e.g. `LdStUnit::current_fifo_front()`
guarded by `current_fifo_empty()`) require the guard to be honored
rather than being self-no-op — the guarding accessor handles
nullptr-tolerance for the pair. Fixtures that exercise redirect-flush
behavior wire the Wire explicitly and drive the per-warp
`instr_buffer.commit(flush_bit)` themselves.

### Sim-instrumentation and other deliberate non-state members

The strict-compliance lint recognizes five annotation forms that exempt
a plain field from primitive-wrapping:

- `// sim-instrumentation` — observational counter with no
  clocked-hardware analog (e.g. `DRAMSim3Memory`'s `fabric_cycle_` and
  `max_response_queue_` / `max_write_ack_queue_` peak counters;
  `TimingModel::cycle_` and `trace_metadata_written_`;
  `ChromeTraceWriter`'s file-handle bookkeeping fields). Fields that
  drive cycle-level scheduling (rather than observability) must be
  wrapped as `Reg<T>` and are not eligible for this annotation.
- `// test-only-override` — test-fixture hook (e.g.
  `FetchStage::redirect_override_`, the various `*_override_` flags).
- `// back-pointer` — wiring to another component, nullptr-tolerant
  per the setter convention above.
- `// config` — set once at construction, never mutated thereafter.
- `// timing-naming-allow: <reason>` — explicit per-field escape with
  a justification (used for `TimingModel::warps_`, the cross-stage
  RegFifo declarations themselves, and a handful of other genuine
  exceptions).

Every plain field in `sim/include/gpu_sim/timing/*.h` must carry one
of these annotations OR be a primitive, reference, or const-qualified.
Legacy annotation forms (`// staging`, `// scratch`, `// internal
scheduling`) are explicitly rejected.

**Scope-gate admission.** The lint's `_class_holds_timing_state()`
admits a class to the strict-taxonomy rule by any of three clauses:
(1) it derives `RegisteredStage`, (2) it holds at least one primitive
(`Reg<T>` / `RegFifo<T>` / `PulseReg<T>` / `Wire<T>`) member, OR (3) it
is declared with the `class` keyword AND its header lives under
`sim/include/gpu_sim/timing/`. Clause (3) closes a bootstrap paradox:
a fully-unmigrated class with no primitives AND no `RegisteredStage`
derivation would otherwise be invisible to the rule designed to force
its migration. `struct`-declared types in the timing dir
(`MemoryRequest`, `BufferEntry`, `MSHREntry`, `GatherClaimRequest`, the
various trace snapshots, etc.) are POD value containers by project
convention and are skipped by clause (3); a `struct` that grows
clocked-hardware state should be promoted to a `class` (and ideally
derive `RegisteredStage`) before falling under the rule.

**`InstructionBuffer::commit(bool flush_request)`** is the only
parameter-taking `commit()` in the timing model — a deliberate
ergonomic exception because `InstructionBuffer` is not a
`RegisteredStage` (the per-warp commit lifecycle is driven directly
from `TimingModel::tick()`). The parameter threads the per-warp flush
bit through the buffer commit without requiring the buffer to read
the wire itself.

## Postfix design language

After the cycle prefix, every cross-stage accessor falls into one of
three grammatical shapes. The shape is derived from what the accessor
returns.

| Shape | Returns | Postfix grammar | Examples |
|-------|---------|-----------------|----------|
| **State predicate** | `bool` | `<prefix>_<adjective>` | `current_busy()`, `next_stalled()`, `current_in_flight(w)`, `current_pending(w, r)`, `current_fifo_empty()` |
| **Possession predicate** | `bool` | `<prefix>_has_<noun>` | `current_has_result()`, `current_has_response()` |
| **Payload accessor** | non-`bool` (`std::optional<T>`, payload struct, scalar id) | `<prefix>_<noun>` | `current_output()`, `current_pending_warp()`, `next_redirect()`, `current_fifo_front()` |

Rules:

1. **State predicates** describe a *condition* the producer is in.
   Use a bare adjective phrase, no `is_*` / `has_*` filler. Multi-word
   adjectives (`in_flight`, `fifo_empty`) split on underscores.
2. **Possession predicates** describe whether the producer *holds* a
   thing. Use the `has_<noun>` form because the question is about
   ownership, not state. Reserve this shape for accessors that are a
   precondition for a follow-up read of the actual thing
   (`if (current_has_result()) entry = consume_result();`).
3. **Payload accessors** return the thing itself. Bare noun. The
   prefix already conveys cycle discipline; the noun describes what's
   inside.
4. **Scope is carried by parameters, not name suffixes.**
   `current_busy(WarpId w)` instead of `current_busy_for_warp(w)`;
   `current_pending(WarpId w, RegIndex r)` instead of
   `current_pending_for_warp_register(w, r)`. The parameter list
   already names the scope axes.

## Polarity guidance: asserted = blocking is the default

Most state predicates are written so that asserted (`true`) means the
*condition that prevents forward progress* is in effect. The reader
writes `if (predicate) skip;` to bail out without negation. Pick this
polarity by default — it composes well with the back-to-front sweep and
the `commit()`-gated stall, where consumers are skipping on assertion.

| Predicate | True means |
|-----------|------------|
| `current_busy()` | producer cannot accept more work this cycle |
| `current_in_flight(w)` | warp `w`'s branch shadow blocks issue |
| `current_pending(w, r)` | warp `w`'s register `r` is reserved (scoreboard hit) |
| `next_stalled()` | producer is stalling its consumer this cycle |
| `next_busy()` | arbiter or any source has uncommitted work |
| `current_fifo_empty()` | producer's FIFO is empty (consumer cannot pop) |

**Mixed polarities are allowed where they read more naturally.** The
default-blocking polarity is guidance, not a rule that eliminates
inverse pairs. Two documented carve-outs in code today:

- `L1Cache::next_cmd_ready()` — the cache's per-cycle command-port
  admission signal. Asserted means "the cache accepted this tick's
  cmd", i.e. *not* blocking. It coexists with `L1Cache::next_stalled()`
  (asserted = stalling) on the same class because the two predicates
  describe different conditions: per-cmd admission (a valid/ready
  handshake on the input boundary) vs. stage-level back-pressure (a
  classification used for trace and aggregate diagnostics).
  `CoalescingUnit::evaluate()` reads `next_cmd_ready()` as the ack of a
  same-cycle command attempt; reading the negation of `next_stalled()`
  would mix two different conditions.
- `WritebackArbiter::current_was_frozen_last_cycle()` — a history bit,
  not a forward-blocking signal. Asserted means "yes, the edge that ended
  the previous cycle was frozen", i.e. one rank behind
  `current_writeback_stalled()`. The consumer reads it as
  `if (!history) fire_once`, which is the natural inversion for a
  "fire once per event" gate.

When introducing a new predicate, default to asserted=blocking unless
the consumer's local reading is clearer with a different polarity. If
you pick a non-default polarity, name the predicate so that the
asserted meaning is unambiguous from the call site (e.g. `_ready`,
`_admitted`, `_drained`).

Possession predicates have their own rule because they describe
ownership, not blocking: `current_has_result()` returns `true` when
the result is available. This reads naturally as "if-then-consume"
rather than "if-blocked-then-skip". The two polarities don't conflict
because the shapes are different (state adjective vs. `has_<noun>`).

## Four-category signal taxonomy

A `commit()`-gated stall (the writeback stall, row 16 — REGISTERED
backward, so the freeze lands the cycle after the arbiter computed it)
freezes a stage by skipping its `next_*→current_*` flip. For that to be
correct, every piece of state the stage carries must fall into one of four
categories, each handled differently.

1. **Boundary I/O registers.** A stage's double-buffered inputs and
   outputs — `current_output_`/`next_output_` and the like. Frozen by
   the `commit()`-gate: a frozen stage skips the flip and the held
   value is retained. Recomputed by `evaluate()` from committed state.
   A pipe slot that `evaluate()` unconditionally re-stages every tick is
   category 1, not category 2: the ALU's `ex0_*`/`ex1_*`/`ex2_*` slots
   restage from the single-tick accept wire and the prior slot's committed
   value on every `evaluate()`, so a frozen cycle's skipped commit leaves the
   committed values for an identical re-evaluation and nothing needs
   `seed_next()` — `ALUUnit::seed_next()` is an empty body.
   `PulseReg<T>`-backed command slots (cache `load_cmd_` / `store_cmd_`,
   memory backend `read_request_` / `write_request_`, gather
   `claim_request_`) are also category 1: they are the consumer's
   boundary input register, with the silence-defaults-to-T{} variant
   that lets a non-driving producer leave the slot inert.

2. **Internal multi-cycle carry-forward state.** State that genuinely
   spans cycle boundaries: the iterative units' busy flags and latency
   countdowns, the multiply pipeline deque, in-flight payloads. Explicitly
   `seed_next()`'d (`next_* = current_*` at the top of the tick) so a
   re-runnable `evaluate()` re-establishes its precondition; frozen by
   the `commit()`-gate. `DecodeStage::pending_` is also category 2 — its
   `evaluate()` reads last cycle's committed value to decide whether to
   pull a new fetch output, so it is explicitly double-buffered with its
   own `seed_next()`.

3. **Non-hardware simulation artifacts.** `Stats` counters. Not
   double-buffered — there is no hardware register behind them. Applied
   as a `commit()`-phase side effect (a stage computes a per-cycle
   scratch flag in `evaluate()`, e.g. `processed_this_cycle_`, and
   increments the counter in `commit()`), so a re-evaluated frozen cycle
   counts exactly once. `Stats` increments must never sit in `evaluate()`
   or `accept()` **unless** gated by a dedup mechanism that exactly
   captures "this evaluate is a re-run of last cycle's evaluate." Two
   documented exceptions:

   - **`WarpScheduler`.** `evaluate()` early-returns on a frozen cycle
     (the registered writeback stall, row 16), so its body never runs on a
     frozen cycle and its increments stay in `evaluate()`. The early-return
     is the dedup.
   - **`ALUUnit` branch-resolution counters** (`branch_predictions`,
     `branch_mispredictions`, `branch_flushes`). Guarded by the writeback
     arbiter's REGISTERED `current_was_frozen_last_cycle()` — a
     `Reg<bool>` one rank behind `writeback_stalled_`, flipped ungated by
     the arbiter's commit (row 17). The freeze gates both the scheduler's
     commit and opcoll's commit, so "the previous edge was frozen" exactly
     identifies "opcoll is publishing the same op as last cycle"; the
     increments fire on the first evaluate of a resolved branch and skip
     repeat evaluations. The category-4 dedup mechanism extends into
     category 3 here without risking double counts.

4. **Deliberately-ungated control state.** *Currently empty.* When a
   dedup of once-per-event side-effects across a multi-cycle freeze is
   needed, the canonical encoding is a REGISTERED backward edge from
   the gating arbiter rather than a producer-side ungated bit. The
   working example is the ALU's branch-resolution dedup: the writeback
   arbiter exposes `current_was_frozen_last_cycle()` (a `Reg<bool>` one
   rank behind the registered stall, flipped by the arbiter's ungated
   commit), and the ALU reads it in `evaluate()` to identify
   repeat-evaluations of opcoll-held branches. The freeze gates both the
   scheduler's commit and opcoll's commit, so "the previous edge was
   frozen" exactly identifies "opcoll is publishing the same op as last
   cycle" — no false positives, no producer-side ungated bit. Keying the
   dedup on the *stall* rank instead of this one would fire the
   side-effects on the last cycle of a hold rather than the first. See
   per-boundary inventory row 17. Future ungated-control-state needs
   should first attempt this REGISTERED-backward shape before reaching
   for category-4.

## Per-stage scheduler scoreboard

The warp scheduler does not poll downstream availability signals; it
maintains scheduler-side bookkeeping (the "issue scoreboard"). In the
prior shape the scheduler read `opcoll_->current_busy()` and each
`unit->current_busy()`
to decide eligibility; that is a *backward* read, legitimate on the cycle
axis, but it coupled issue to the live state of five-plus consumers. The
bookkeeping replaces it with state the scheduler owns and updates from
its own issue history — with no operand-collector item among it, because
the gather is uniformly single-cycle and the collector therefore imposes
no per-issue cooldown (spec §4.3/§4.4; row 3 records that its
`current_busy()` is not read across the boundary at all):

- **`unit_busy_[]`** — per-unit structural-hazard countdowns, armed at
  issue, decremented once per non-frozen cycle. Non-zero for `MULTIPLY` and
  the iterative `SFU` (both runtime drain/occupancy spacings —
  `multiply_iteration_latency_` / `sfu_iteration_latency_`), `LDST` (the
  runtime addr-gen accept
  cadence), and `DIVIDE` (the `kDivideTravelWindow` = 5 evaluate→accept
  travel window, after which the DIV gate hands off to the divide unit's
  backward busy signal — `DIVIDE` is variable-latency, so its countdown
  covers only that window). Each is armed at the SELECT rank with its
  spacing minus one, because the spacing counts from the evaluation one cycle
  earlier. Category-2 carry-forward state.
- **`writeback_bitmap_` + `bitmap_head_`** — the binding fixed-latency
  writeback schedule. The bitmap is runtime-sized from the configured
  fixed-latency offsets (notably `SimConfig::multiply_pipeline_stages`).
  A fixed-latency writeback op reserves the slot at
  `bitmap_head_ + issue_to_writeback_offset`; the gate refuses a
  colliding reservation. `bitmap_head_` advances one slot per non-frozen
  cycle.
- **`ldst_issued_total_`** — a monotonic count for the event-driven LDST
  FIFO-occupancy gate; the in-transit population is the difference
  against the FIFO's committed push counter.
- **`rr_pointer_`** — the round-robin warp pointer; advances one slot
  per non-frozen cycle. Listed here because it is frozen in lockstep
  with the three bookkeeping items above on a frozen cycle.

The writeback stall (row 16) **freezes this bookkeeping**: on a frozen
cycle the scheduler early-returns from `evaluate()`, so `bitmap_head_`
does not advance, `rr_pointer_` does not advance, no countdown
decrements, and no reservation is made or cleared — the modelled issue
stage stays in lockstep with the rest of the freeze domain, and logical
(bitmap) time is exactly the count of unfrozen cycles. The scheduler
retains a `LdStUnit*` (to read the REGISTERED FIFO-occupancy accessors)
and a `WritebackArbiter*` (to read the registered stall at the top of its
`evaluate()`); it reads no other execution unit. A load-preempted
fixed-latency result is held by the producing unit's writeback ranks, so
the scheduler does not poll any unit's result buffer.

## Reference implementation

`Scoreboard` (`sim/include/gpu_sim/timing/scoreboard.h`) is the canonical
example of the REGISTERED pattern expressed via the `reg.h` primitives:
the whole per-warp bit array lives in a single `Reg<ScoreboardBits>`,
the class derives `RegisteredStage` and enrolls that register via
`register_state(&bits_)`, and `seed_next()` / `commit()` / `reset()`
delegate to `seed_all()` / `commit_all()` / `reset_all()`.

```cpp
struct ScoreboardBits {
    bool pending[MAX_WARPS][NUM_REGS] = {};
};

class Scoreboard : public RegisteredStage {
public:
    Scoreboard() { register_state(&bits_); reset(); }

    void reset() { reset_all(); }

    bool current_pending(WarpId warp, RegIndex reg) const {
        if (reg == 0) return false;
        return bits_.current().pending[warp][reg];
    }
    void set_pending(WarpId warp, RegIndex reg) {
        if (reg == 0) return;
        bits_.next_mut().pending[warp][reg] = true;
    }
    void clear_pending(WarpId warp, RegIndex reg) {
        if (reg == 0) return;
        bits_.next_mut().pending[warp][reg] = false;
    }

    void seed_next() { seed_all(); }
    void commit()    { commit_all(); }

private:
    Reg<ScoreboardBits> bits_;
};
```

Key invariants:

- All cross-cycle / cross-stage reads use `Reg::current()`.
- All staged writes use `Reg::set_next()` / `Reg::next_mut()`.
- `seed_next()` (via `seed_all()`) re-establishes `next_ = current_` at
  the top of every cycle so a frozen re-evaluated cycle is idempotent.
- `commit()` (via `commit_all()`) is the sole operation that flips state.

Other shapes the primitives cover: `Reg<std::optional<…>>` for payload
slots (`FetchStage::output_`, `DecodeStage::pending_`,
`WarpScheduler::output_`); `Reg<std::array<…, MAX_WARPS>>` for per-warp
arrays (`BranchShadowTracker::shadow_`); `Reg<std::deque<…>>` for
pipelined stages (`MultiplyUnit::pipeline_`). Commit-disciplined FIFOs
whose push and pop live in *one* owning stage use `RegFifo<T>`;
combinational backward signals use `Wire<T>`. Hand-rolling a raw
`current_*` / `next_*` field pair is a lint error
(`tools/lint_timing_naming.py`).

## New module checklist

A contributor adding a new timing module must satisfy each of:

1. **Cluster assignment and evaluation order.** Add the new class to
   `MODULE_CLUSTER` in `tools/diagram_extract_ast.py`, to the `MODULES`
   list in `tools/diagram_extract_md.py` (its list order is the markdown
   extractor's render order), and to `MODULE_ORDER` in
   `tools/pipeline_order.py`, in dataflow order within its cluster —
   `MODULE_ORDER` is only the layout order and the lint's set of known
   modules. Where the module evaluates is taken from the code: add its
   stage to the `TickStage` arrays in `timing_model.cpp` and an
   `evaluate_stage()` case that calls a member declared in
   `timing_model.h`, which is what the lint's cross-module order check
   reads.
2. **Cycle prefix on every public const accessor.** Each cross-stage
   const accessor returning `bool`, `std::optional<…>`, or a payload
   reference must be named `current_<…>()` (REGISTERED) or
   `next_<…>()` (COMBINATIONAL). Lifecycle hooks (`evaluate`, `commit`,
   `reset`, `flush`, `seed_next`, `accept`, `consume_result`,
   `add_source`, `set_*`) are exempt.
3. **Postfix shape per the design language.** State predicate (bare
   adjective), possession predicate (`has_<noun>`), or payload
   accessor (bare noun).
4. **Asserted=blocking polarity** for every state predicate.
5. **REGISTERED state must be `private`.** Expose only via
   `current_*()` / `next_*()` accessors; no public bare fields.
6. **An entry in the per-boundary inventory below** with the
   classification on each axis.

`tools/lint_timing_naming.py` enforces rules 2–5 mechanically.

## Per-boundary inventory

The table below catalogs every cross-stage edge currently observed in the
timing model. The "Cycle" column is REGISTERED or COMBINATIONAL (or a
documented mixed pair for boundaries that span multiple signals). The
"Direction" column is forward-data or back-pressure.

| # | Producer | Consumer | Payload | Cycle | Direction | Tick-order constraint | Notes |
|---|---|---|---|---|---|---|---|
| 1 | `DecodeStage::current_busy()` (`const` accessor reading `pending_.valid`) plus the natural complement `FetchStage::current_output()` / `current_output_live()` / `current_redirect()` (REGISTERED accessors over `output_`, the doom windows and the boundary register `redirect_q_`) read by `DecodeStage::evaluate` | `FetchStage::evaluate` (reads decode busy) and `DecodeStage::evaluate` (reads fetch's committed output, its live mask, and the registered redirect standing this cycle) | `bool` decode-busy signal + REGISTERED fetch payload + REGISTERED redirect copy | **REGISTERED** for all | back-pressure (decode→fetch busy) + forward-data (fetch→decode output, live mask, redirect) | tick order: `fetch_.evaluate` -> `decode_.evaluate` (so the value fetch reads is committed-state stable; decode reads the prior cycle's `current_output_` and the redirect fetch registered last cycle) | The redirect decode drops its rank/pending entries on is the SAME committed copy fetch applies its flush from, so the two stages cannot disagree about which cycle the flush is. |
| 2 | `DecodeStage::current_pending_warp()` and `current_rank_warp()` | `FetchStage::evaluate` (direct accessor reads) | optional warp id of decode's pending entry and of its rank occupant — the two decode-side terms of spec §4.2's `inflight_to_W` | **REGISTERED** | back-pressure | same tick order as row 1; fetch holds a `DecodeStage*` wired by `TimingModel` | The third term, fetch's own committed output slot, counts whether or not its word is doomed. |
| 3 | `OperandCollector::current_busy()` (`const` accessor reading `busy_.current()`) | panic-drain query only (`execution_units_drained()`, row 14) — **not read by `WarpScheduler`** | `bool` opcoll-busy flag | **REGISTERED** | back-pressure | The scheduler does not poll `opcoll_->current_busy()` for issue gating; the operand collector is a uniform single-cycle gather with no issue-side occupancy gate, so there is nothing to predict. `current_busy()` survives only for the panic-drain query (row 14). | — |
| 4 | `LdStUnit::current_fifo_size()` / `current_fifo_total_pushes()` (REGISTERED committed-state accessors); `DivideUnit::current_busy()` (REGISTERED committed-state accessor); each other `ExecutionUnit::current_busy()` | `WarpScheduler::evaluate` reads the LdSt FIFO accessors for the event-driven LDST FIFO-occupancy issue gate, and `DivideUnit::current_busy()` for the DIV issue gate; the per-unit `current_busy()` poll of the fixed-latency units (ALU/MUL/SFU) is **not read by the scheduler** (panic-drain query only, row 14) | LDST FIFO-occupancy counters / DIVIDE busy bit / per-unit busy bit | **REGISTERED** | back-pressure | The scheduler predicts fixed-latency unit availability internally via the `unit_busy_[]` spacing countdowns and the binding writeback bitmap, so it does not poll ALU/MUL/SFU `current_busy()`. Two surviving scheduler→unit cross-stage reads remain: the REGISTERED LDST FIFO-occupancy accounting, and the REGISTERED `DivideUnit::current_busy()` — DIVIDE is variable-latency (its radix-2 early-out resolves data-dependently, group by group) AND drain-gated, so its occupancy cannot be predicted by a compile-time countdown. `current_busy()` reports FULL occupancy — compute, the completion PUSH stage, and the buffered result awaiting its writeback drain (no completion overlap, spec §4.6) — so the scheduler can issue a new divide only after the previous result has left through the port. The scheduler arms an evaluate->accept travel window in `unit_busy_[DIVIDE]` (`kDivideTravelWindow` = 5, covering the evaluations before `busy_` is observable) and then polls the backward busy wire; the busy fall is honored by the evaluation that reads it low, one cycle before the pick. **Every producer total the FIFO gates subtract against is read one cycle behind:** `WarpScheduler::prod_prev_` samples `current_fifo_total_pushes()`, `SharedMemoryUnit::current_completions_total()`, `TensorUnit::current_fifo_pushes()` and `CopyEngine::current_fifo_pushes()` each cycle (frozen or not), and the in-transit terms use last cycle's sample — the registered change detector of the in-transit running counters (spec §4.3). The global gate also adds `LdStUnit::current_fifo_entries_opening()` (REGISTERED: the entries between their first beat push and their meta push). The fixed-latency units' `current_busy()` survives only for the panic-drain query (row 14). | — |
| 5 | `WarpScheduler::evaluate` writes `branch_tracker_.note_branch_issued(w)` (next_) when it issues a `BRANCH`/`JAL`/`JALR` **or a `JOIN`** (JOIN enters the shadow like a branch — it may redirect on `JOIN_SWITCH`, §2.6/§4.2; `SETRPC` does **not**, it is a plain ALU op); `ALUUnit::evaluate` writes `note_resolved_correctly(w)` (next_) on a correct prediction — a uniform correct branch, or a `JOIN_MERGE`/`JOIN_NOP` (branch/JOIN resolution lives in the ALU), deferred to the final pop of the warp's drain walk for a merge of two or more entries; `FetchStage::evaluate` writes `note_redirect_applied(w)` (next_) on the cycle it applies a REGISTERED redirect (a mispredict, a divergent branch, a `JOIN_SWITCH`, or the reconvergence stack's walk redirect) — one cycle after the ALU asserted it | `WarpScheduler::evaluate` reads `branch_tracker_.current_in_flight(w)` (current_) | per-warp branch-shadow bit | **REGISTERED** per-warp shadow bit array held in a single `Reg<std::array<bool, MAX_WARPS>>` inside `BranchShadowTracker` | forward-data (writers publish, scheduler reads) | tick-order: `branch_tracker_.seed_next` -> writers in evaluates -> commits -> `branch_tracker_.commit` | The tracker's commit is un-gated by the writeback stall, so a clear driven on a frozen cycle lands on that cycle. |
| 6 | `OperandCollector::accept()` writes only the staged (`next_`) slots of `busy_`/`instr_` (each a `Reg<T>`) | `OperandCollector::evaluate` (reads `next_*` after the prior commit, so equal to committed values until accept overrides) and `OperandCollector::current_busy()` (reads `busy_.current()`) | opcoll busy/instr | **REGISTERED** next/current | (internal) | `accept()` only mutates `next_*`; `commit()` flips next/current for busy, instr, and output | — |
| 7 | each of `ALUUnit`/`MultiplyUnit`/`DivideUnit`/`SfuUnit` produces a result into its double-buffered `next_result_buffer_`; `LoadGatherBufferFile` is a further writeback source registered via `wb_arbiter_->add_source` and carries load results from the cache fill path. Its edge is REGISTERED **and pipelined**: a buffer's completion is a registered level, the round-robin pick occupies a cycle of its own, and the value store's two-cycle read follows, so `current_has_result()` rises `LSU_GATHER_WB_REQUEST_CYCLES` after the completing fill (spec §5.2.1) and `consume_result()` reads a winner picked cycles earlier rather than scanning. Only one request is in flight, so simultaneous completions serialize behind the held one. `TMEMRD` (TMEM row -> GPR) runs on the `ALUUnit` as an ordinary fixed-latency GPRF writeback. **The `TensorUnit` is NOT registered as a writeback source** — the tensor orchestrator is the sole TMEM writer and writes TMEM directly (off-arbiter, §4.6.1/§4.7), so `TMMA`/`TMEMLD`/`TMEMZ` present nothing at the arbiter. **`LdStUnit` is NOT registered as a writeback source** — load results traverse `LdStUnit → addr_gen_fifo → CoalescingUnit → L1Cache → LoadGatherBufferFile → WritebackArbiter`, not through `LdStUnit::current_has_result()` (which always returns false). The opcoll→unit edge is the pull model: each unit's `evaluate()` reads `opcoll_->current_output()` and self-selects by `target_unit`; the scheduler→opcoll edge is the same pull model | `WritebackArbiter::evaluate` reads each source's `current_has_result()` (committed); `consume_result()` is a **pure read** that mutates nothing. Each fixed-latency unit presents **two ranks**: `result_buffer_` and the `skid_buffer_` behind it (a `Reg<WritebackEntry>` copied from `result_buffer_` on every unfrozen edge). `current_has_result()` / `consume_result()` return the skid entry while `wb_arbiter_->current_writeback_stalled()` is high and the result entry while it is low, so a result maturing during the registered stall's one-cycle lag is shadowed rather than lost (row 16). `DivideUnit` has no skid rank — its single completion slot holds | per-unit `pending_input_`, `pipeline_`/iterative counters, `result_buffer_` + `skid_buffer_` (all `next_*`/`current_*` double-buffered) | **REGISTERED** on every edge of the issue/execute path: `scheduler→opcoll`, `opcoll→unit`, `unit→wb_arbiter`. Each registered edge adds one cycle of pipeline depth — see `compute_issue_to_writeback_offset()` in `execution_unit.h`; the scheduler passes the configured multiply depth so the bitmap remains exact for non-default `multiply_pipeline_stages` | forward-data | every unit's `commit()` flips `next_*→current_*` for all double-buffered fields (gated by the registered writeback stall, row 16 — the skid rank's copy therefore happens on exactly the unfrozen edges); `accept()` writes only `next_*`; `consume_result()` mutates nothing | — |
| 8 | `WritebackArbiter::evaluate` writes scoreboard via `scoreboard_.clear_pending()` — from its **committed** `entry_` (last cycle's winner, the hardware's registered `cmt_*` pulse), so a grant at `G` is staged as a clear during `G+1` and committed at its end (releases destinations); `WarpScheduler::select_rank` writes via `scoreboard_.set_pending()` at the pick (claims destinations) | the scheduler's ELIG rank reads scoreboard via `current_pending()` (current_) for issue gating — a clear is visible to the evaluation at `G+2` | scoreboard pending bits | **REGISTERED**, two ranks on the clear side (the arbiter's committed decision, then the scoreboard's latch) | forward-data | `Scoreboard` exposes `next_*`/`current_*`, so `set_pending` / `clear_pending` only write `next_`. **The scoreboard's `commit()` is UN-GATED** — it flips on every cycle, frozen or not — which is the same posture as the writeback arbiter that writes into it (row 16: the arbiter keeps taking the port and clearing through a freeze). That posture is what rows 22/26/28/29 depend on: every outstanding-counter decrement delivered on a frozen cycle is committed on that cycle. The set side cannot collide with it, because issue is frozen by the same stall. | — |
| 9 | `CoalescingUnit::evaluate` reads `ldst_.current_fifo_front()` (REGISTERED, show-ahead) at its start gate and `cache_.current_attempt_outcome()` (REGISTERED, row 28) to retire the senior slot's in-flight attempt, then calls `gather_file_.claim()` on the entry's last unload beat and `cache_.set_next_load_cmd()`/`set_next_store_cmd()` for the slot that will hold the seat next cycle; reads `cache_.next_cmd_ready()` as the same-cycle ack of the presented command (if not ready, the slot's presentation registers are untouched and the identical command re-stages next cycle — the cache holding a valid, not a lost election); reads `gather_file_.current_busy(warp)` as a per-warp back-pressure gate on the FIFO's meta head BEFORE the entry is pulled. FIFO pop is staged on the cross-stage `addr_gen_fifo_` `RegFifo` via `stage_pop()` on that same last unload beat and applied at `TimingModel::commit_cross_stage_fifos()`. | LdStUnit FIFO, gather buffer file, cache | REGISTERED FIFO + command-style mutations + COMBINATIONAL cmd-ready ack + REG+Wire gather-busy hybrid read | mixed (per-edge): see Notes | back-pressure (cache→coalescing cmd-ready, gather→coalescing busy) + forward-data (coalescing→ldst/gather/cache commands) | LdSt FIFO producer (`LdStUnit::evaluate`) and consumer (`CoalescingUnit::evaluate`) touch back vs front respectively, so commit order is irrelevant; reads during evaluate see stable cycle-start state. `cache.evaluate()` runs before `coalescing.evaluate()` so the COMBINATIONAL `next_cmd_ready()` read sees this cycle's fresh value. `gather_file.evaluate()` runs at sweep-position #2, before coalescing, but a claim it applies this tick lands in the STAGED buffers only, so coalescing sees the busy level a cycle later — the registered publication §5.2.1 states. The coalescing unit's own start gate carries an explicit same-warp term that covers the lag: the only claim that can sit inside the window belongs to a slot it still occupies. | LdSt FIFO is REGISTERED: producer stages a push unconditionally when a finished entry stands on its push face (admission was settled before the walk, and `LdStUnit` is outside the writeback freeze domain — spec §4.7); consumer stages a pop unconditionally on its own pop decision. command-style mutations into gather/cache remain documented "internal-subsystem-mutating commands"; the gather-buffer write-port boundary arbitrates via REGISTERED state owned by `LoadGatherBufferFile` (row 11). The `cache.next_cmd_ready()` read is a COMBINATIONAL same-tick edge driven at the end of `cache.evaluate()` when the cmd was processed (asserted=admitted polarity per the polarity guidance — see signal classifications above). `next_stalled()` / `next_stall_reason()` are sibling COMBINATIONAL Wires on the cache, retained for trace classification and tests but not consulted by coalescing's handshake. The `gather_file.current_busy()` accessor is plainly **REGISTERED**: `buffers_.current()[warp].busy`, nothing forwarded. `LdStUnit`'s own FIFO admission gate is likewise a REGISTERED backward read, moved to BEFORE the beat walk (spec §5.1) so the push face is guaranteed-accept; it counts the entry standing in `push_slot_` alongside the queue's committed depth, because an entry is outstanding from its first beat push rather than from its meta push. |
| 10 | `L1Cache` external observable surface: REGISTERED scratch (`pending_fill_`, four `last_*_event_` slots), the REGISTERED tag array (`tags_`), the REGISTERED controller ranks introduced by the RTL realignment (`client_act_`, `client_hold_left_`, `miss_act_`, `pending_applies_`, `pending_release_`, `writer_row_`, `writer_block_left_`, `read_queue_`, `read_screen_valid_`, `read_screen_match_`), and the REGISTERED occupancy countdown `line_port_beats_left_` — all flipped by `commit()`, accessors return `current_*`. COMBINATIONAL same-tick (`stalled_`, `stall_reason_`, `fill_installed_set_`, `staged_write_line_`, `read_holds_port_`, `fill_taken_`) — single slot, reset at top of `evaluate` (`fill_installed_set_` / `staged_write_line_` / `read_holds_port_` / `fill_taken_` again at `commit()` to bound their lifetime to one tick); `stalled_`/`stall_reason_` are trace-only — read post-commit by `record_cycle_trace` (and by tests), **not** consulted by coalescing's handshake (row 9). The MSHR file and the write buffer are REGISTERED structures: the MSHR file is `MSHRFile`'s own `entries_` double-buffer (flipped by `mshrs_.commit()`, driven from `L1Cache::commit()`); the write buffer is a single-enqueue-port `RegFifo` mutated only by `commit()`. No L1Cache internal hardware state remains direct-mutated. | `TimingModel::record_cycle_trace` (post-commit, REGISTERED reads); `CoalescingUnit::evaluate` (same-tick, COMBINATIONAL `next_cmd_ready` read — row 9); cache itself; cache test expectations | mixed boundary discipline | mixed: REGISTERED for trace/scratch/tags/controller ranks; COMBINATIONAL for the stall, fill-conflict, staged-write, read-face and fill-taken scratch | back-pressure (cache→coalescing stall) + forward-data (cache→trace) | `record_cycle_trace` runs after `cache.commit()` so REGISTERED reads see committed state via `current_*`. `coalescing.evaluate` runs after `cache.evaluate` so its COMBINATIONAL `next_cmd_ready()` read (row 9) sees this cycle's fresh value; the trace-only `next_stalled()`/`next_stall_reason()` are read post-commit. | The tag array is a REGISTERED forward pair: lookups read `tags_.current()`, an install writes `tags_.next_mut()`, `commit()` flips. This declares the same-cycle install/lookup arbitration as a contract — **fill priority** (an install is never blocked by a command) plus an **all-command one-cycle retry** (a load or store presented on the cycle an install COMPLETES into its set is rejected via `fill_installed_set_` and re-staged by coalescing's valid/ready handshake). The controller ranks are what make the §5.3 schedule structural rather than a latency constant: `client_act_` holds the one command in flight between its registered disposition and its grant, `miss_act_` does the same for a disposition that only allocates — the MSHR file acts on it `L1_ACT_LATENCY_CYCLES` after the accept, on the rank a hit's act rides, and nothing is allocated on the accept cycle, `client_hold_left_` carries the cadence past that grant, `pending_applies_` holds each granted crossing's effect for the array's own trail (`BEATS+3` for a gather or an install's completion, `BEATS+4` for a write-through record), `pending_release_` presents an MSHR release one cycle after its drain's grant, and `writer_row_`/`writer_block_left_` model the data array's row-qualified store turnaround. `read_queue_` plus the registered `read_screen_valid_`/`read_screen_match_` pair are the transport's read-ordering screen: every read head spends exactly one warm-up cycle while its any-match verdict against the write buffer is computed. Stall flags stay single-slot COMBINATIONAL because pipelining would cost a cycle of backpressure latency every stall transition (~5% on `embedding_gather`) without a hardware payoff at this cache scale. The MSHR file is REGISTERED: `allocate`/`free` and the chain-link write target `entries_.next_mut()` while readers scan `entries_.current()`, so a slot freed this cycle is reusable only next cycle and a just-freed chain tail stays visible to a same-cycle `find_chain_tail`; `MSHREntry::draining` is what stops an entry draining twice inside the window between its drain's grant and its release becoming visible. |
| 11 | `LoadGatherBufferFile::try_write` writes only `next_port_claimed_` (single shared flag, not per-buffer; models §5.3 "one line-to-gather-buffer extraction per cycle"). Every gather write funnels through `L1Cache::apply_line_port_results`, which lands at most one deferred effect per cycle. | `LoadGatherBufferFile::try_write` reads the live `next_port_claimed_` (combinational first-writer-wins) | intra-cycle write-port arbitration | **COMBINATIONAL** | (internal arbitration) | tick order: `gather_file.commit` clears the flag at end-of-cycle; the first writer in tick N+1 sees `next_port_claimed_ == false` and wins. FILL > secondary drain > HIT is **not** encoded here: it is applied at the array command rank's load inside `L1Cache::evaluate` (`grant_fill_install()` then `drain_chain_head()` then `grant_client_act()`), and the effects those grants schedule land on distinct cycles because grants are at least one operation's beats apart and every trail is fixed. | The claim survives as a single-port invariant guard rather than as live arbitration; with one grant per cycle and a fixed trail, two applies can never contend, so `gather_buffer_port_conflict_cycles` and the write buffer's `write_buffer_port_conflict_cycles` are permanently zero. |
| 12 | `ALUUnit::evaluate` asserts `next_redirect_{valid, warp_id, target_pc}` on a mispredicted branch, a **divergent branch** (`DIVERGE_PUSH` — always, to the fall-through, regardless of static prediction, because the mask narrowed, §2.6/§4.2), a **`JOIN_SWITCH`** (to the parked group's `other_pc`) — or, on a cycle its own resolve claims nothing, from the lowest-indexed pending per-warp **redirect slot** a switch-ending drain walk loaded (§2.6). The payload is **unchanged** — every redirect is mechanically "flush + set PC," so no new redirect *kind* and no mask field on the wire are needed (the mask stays functional-owned). | `FetchStage::evaluate` reads `alu->next_redirect()` at the top of its own `evaluate()` and stages it into the front end's boundary register `redirect_q_`; the flush, the PC write, the shadow clear and decode's staging-slot drops are applied from that REGISTERED copy the **next** cycle (row 1), and the doom window it opens (`redirect_q_` then `redirect_q2_`) masks the two words the redirected warp may still fetch | flush request and redirect target PC | **COMBINATIONAL backward** transient (`RedirectRequest`) into fetch, REGISTERED from there on. Single slot, reset at the top of `ALUUnit::evaluate()`, no `current_*` twin, no `commit()` flip. Asserted exactly once per branch/JOIN via the arbiter's REGISTERED `current_was_frozen_last_cycle()` dedup signal (see row 17), even across a multi-cycle writeback stall; the slot grant is not freeze-gated | back-pressure / control (downstream ALU asserts, upstream frontend reads) | tick-order: the back-to-front sweep runs `ALUUnit::evaluate` before `FetchStage::evaluate`, so fetch registers this cycle's fresh transient | Spec §4.2 misprediction step 1: one register, exactly once, on the consumer side. |
| 13 | Panic-flush cascade `scheduler/opcoll/gather_file/wb_arbiter->flush()` invoked at the commit-phase boundary when `pending_panic_flush_` is armed. The panic is armed by the top-of-tick `FunctionalModel::is_panicked()` observation (spec §4.8): EVERY fault — divergence (0x3–0x6) or EBREAK (issue-consumed by the scheduler like BARRIER, r31-lane-0 cause) — registers inside `FunctionalModel::execute()` at issue, so there is NO decode-stage fault side-channel | `TimingModel::tick()` (observes `is_panicked()` at top of cycle to call `panic_->trigger_functional` and arm `pending_panic_flush_`); scheduler/opcoll/gather buffer/writeback arbiter (consume `flush()` at commit-phase) | machine flush | **REGISTERED** per-stage `flush()` at commit-phase | forward-data (PanicController→cascade targets) | tick order: a fault latched during cycle N's scheduler issue is observed at the top of cycle N+1, which calls trigger_functional / arms pending_panic_flush_ / drives panic_issue_inhibit_ (row 23); the commit-phase of cycle N+1 invokes flush() on each panic-flush target | — |
| 14 | `PanicController::set_drained_query` wires a callable that the controller invokes inside `evaluate()`; the callable composes `execution_units_drained()` from `OperandCollector::current_busy`, each unit's `current_busy` + `current_has_result`/`current_fifo_empty`, and `WritebackArbiter::next_busy` — the first set are const accessors over committed state, the last is COMBINATIONAL backward backed by `Wire<bool> busy_` driven at the end of `WritebackArbiter::evaluate()`. wb_arbiter is sweep-position #1 and the panic controller's evaluate runs strictly downstream, so the backward read is legal. | `PanicController::evaluate()` (case 2 drain step) | drained bit | mixed: **REGISTERED** for the unit / opcoll terms + **COMBINATIONAL backward** (`Wire<bool>`) for `wb_arbiter_->next_busy()` | back-pressure (controller polls accessors on each unit) | controller queries drained_query_ inside its own evaluate(); committed-state reads + one Wire-backed backward-combinational `next_busy()` read | — |
| 15 | `L1Cache` stages requests via `mem_if_.set_next_read_request()` / `set_next_write_request()` (REGISTERED forward); the write-buffer drain checks `mem_if_.next_request_stall()` before staging (COMBINATIONAL backward, backed by `Wire<bool> request_stall_` on each backend — see "Wire-reset convention" above). `mem_if.commit()` flips `next_*_request_` → `current_*_request_`; `mem_if.evaluate()` drains `current_` into the backend's admission path (`FixedLatencyMemory`: `in_flight_`; `DRAMSim3Memory`: the fabric-port sequencer, which issues or queues the command per the §5.6 beat/arbitration discipline — one-cycle read commands, `chunks_per_line`-cycle write bursts, reads over writes — and streams fills back over inbound beats before the response queue push). `L1Cache::handle_responses` reads `mem_if_.current_has_response()` (`next_has_response()` retained as alias) at top of `cache.evaluate`. Write completions arrive on a **second REGISTERED forward response edge** — the write-ack channel (`current_has_write_ack` / `current_write_ack_front` / `stage_write_ack_pop` / `write_ack_count`) — separate from the read-fill queue. `handle_responses` drains it unconditionally, ≤1 ack/cycle, *before* the deferred-fill early return, retire-and-discard: the channel carries no cache-side accounting and exists as the durability signal kernel completion waits on (§5.6.1), so its drain stays unconditional regardless of fill deferral. The write-ack queue's depth is bounded by the backend's outstanding-write bound (on DRAMSim3, `write_buffer_depth` plus the write-commit window plus `chunks_per_line`). The synchronous `submit_read` / `submit_write` API is retained as the test-direct path used by `test_dramsim3_memory` and `test_timing_components`. | `ExternalMemoryInterface` (FixedLatencyMemory and DRAMSim3Memory implementations) and `L1Cache` (consumes `current_has_response`) | REGISTERED forward request slots + COMBINATIONAL backward stall (`Wire<bool>`) + REGISTERED response queue (read combinationally one cycle late) | REGISTERED forward + COMBINATIONAL backward stall (mirrors the cache↔coalescing handshake shape) | back-pressure (mem_if→cache write-region stall) + forward-data (cache→mem_if requests, mem_if→cache responses) | tick order is `cache.evaluate -> mem_if.evaluate_fabric -> mem_if.evaluate_dram -> cache.drain_write_buffer`. A request staged in cycle N (cache.evaluate) is committed at end of cycle N (mem_if.commit) and admitted to in_flight_ at the top of cycle N+1's mem_if.evaluate (1 cycle of REGISTERED admission). Responses produced by mem_if.evaluate in cycle N are dequeued by cache.handle_responses at the top of cycle N+1 (cache reads via current_has_response — committed-state read since mem_if.commit ran end of N; the `next_has_response()` alias predates the rename and reads the same slot). The stall wire follows the **top-of-evaluate** Wire-reset convention: `DRAMSim3Memory::evaluate_fabric()` resets `request_stall_` at its top, then at the END of `evaluate_fabric()` (after any same-cycle `submit_write` has staged its chunks) drives `true` when the staged write-chunk count + `chunks_per_line` exceeds `write_region_capacity_`. `cache.drain_write_buffer` runs later in the same memory-ordering carve-out unit and reads `mem_if_.next_request_stall()` (a one-line forwarder to `request_stall_.value()`) the same tick — the literal RTL `wr_en && !stall` AND-gate translation. `FixedLatencyMemory` owns its own `Wire<bool> request_stall_` which is never driven (default `false`) because its in_flight_ deque is unbounded — same observable behavior as the prior unconditional `return false`, now expressed through the canonical primitive. | — |

| 16 | `WritebackArbiter::evaluate` resets the private stall-equation `Wire` at its top, then asserts it when a load (**either** LDST-typed source — the gather buffer OR the `SharedMemoryUnit`) takes the GPRF writeback port while a due reserved-slot writeback (a ready fixed unit on the *selected* face, or a divide whose reserved slot is this cycle) must hold — the ONLY writeback-stall source now that the accumulator port is gone (`TMMA`/`TMEMLD`/`TMEMZ` never present at the arbiter, §4.6.1/§4.7). The equation is **registered**: the arbiter stages it into `PulseReg<bool> writeback_stalled_` at the end of `evaluate()` and its ungated `commit()` flips it, so `current_writeback_stalled()` is the previous cycle's verdict and the freeze lands **one cycle after the collision**. The whole domain freezes uniformly for that cycle (no dropped issue, no writeback-bitmap drift — `bitmap_head_` freezes in lockstep, and logical time is the count of unfrozen cycles). The one-cycle lag is covered at the writeback faces by the per-unit skid rank (row 7). LDST-vs-LDST contention (gather + shared both presenting the same cycle) does **not** assert the stall — the loser-holds mechanic absorbs it without freezing the pipeline (§4.7 priority lattice tier 1 vs tier 2). | the **freeze domain**: the six canonical execution units (`ALU`/`MULTIPLY`/`TENSOR`/`COPY`/`DIVIDE`/`SFU`) and `OperandCollector` sample `wb_arbiter_->current_writeback_stalled()` **once at the top of their `evaluate()`** into a member and gate `commit()` on that sample (skip the `next_*→current_*` flip); **`LdStUnit` is outside the domain** — it samples the same level but reads it ONLY at its dispatch-side `accept()` (the RTL shim's consume-once gate: a presentation the frozen operand collector holds is taken on the last cycle of the hold, when the stall is low), while its address walk, FIFO pushes, push counter and `commit()` advance on frozen cycles like any other (spec §4.7); the `CopyEngine` additionally uses the same sample to gate the whole of `evaluate()` (a frozen cycle stages nothing at all, rows 24/26); the `TensorUnit` consumes the same registered level (its `commit()` early-returns on it, pausing its stream slots / FIFO / logical clock / SMEM grant, §4.6.1) even though it never presents at the arbiter; `WarpScheduler` reads it at the top of `evaluate()` (early-return — issues nothing, advances no issue bookkeeping, HOLDS the op already in `current_output_`) and also gates `commit()`. A pulse a unit already registered stands and is consumed on a frozen cycle exactly once. The LDST winner stays exempt (it drains via its `next_release_` wire while the domain is frozen, so a global load still retires), and **`DivideUnit`'s completion-slot clear is exempt too**: a held due divide can be granted the port on a frozen cycle, and gating the clear would re-present the result and drain it twice. **`SharedMemoryUnit` is structurally exempt** (see row 20): it does NOT gate `commit()` on the stall at all. Its internal advancement (bank-conflict drain countdown, idle pops on `shared_mem_fifo_`, x0-drop accounting) is independent of the writeback port — the BRAM read pipeline is physically separate from the GPRF write port — and its only hold signal is the loser-holds mechanic against the gather buffer (driven by whether its `consume_result()` was called this cycle, via the `next_release_` wire). | writeback-stall freeze | **REGISTERED** (`PulseReg<bool>` committed at cycle end; the equation Wire never leaves the arbiter) | **back-pressure / control** | tick-order: none required on the stall itself — consumers read committed state, so the arbiter's sweep position does not affect what they see (it stays position #1 for `next_busy()` and the boundary-trace window, row 14). A frozen cycle re-evaluates identically next tick because every gated stage's `evaluate()` is a pure function of committed state (`seed_next()` re-establishes `next_*==current_*`) | — |

| 17 | `WritebackArbiter::commit` (ungated) stages `was_frozen_last_cycle_.set_next(writeback_stalled_.current())` — one rank behind the registered stall of row 16 — and flips it. On the next cycle, `was_frozen_last_cycle_.current()` means "the edge that ended the previous cycle was frozen". | `ALUUnit::evaluate` reads `wb_arbiter_->current_was_frozen_last_cycle()` to dedup repeat-evaluations of opcoll-held branches — once-per-branch side-effects (predictor update, tracker note, redirect drive, the staging of the branch and JOIN stats that `ALUUnit::commit()` adds) fire iff the previous edge was not frozen, i.e. on the **first** cycle the op is presented at the resolve stage. | freeze-history bit | **REGISTERED** on the cycle axis (committed-state read of `was_frozen_last_cycle_.current()`), backward in dataflow direction (the ALU is downstream of the arbiter). | back-pressure / dedup control | tick order: none required — both the stall and the history bit are committed values. The rank matters, though: keying the dedup on `current_writeback_stalled()` instead would fire the side-effects on the **last** cycle of a hold rather than the first. The bit exactly tracks "this cycle is a repeat-evaluation of last cycle's op" — the freeze gates both the scheduler's commit AND opcoll's commit, so a frozen previous edge implies opcoll's `current_output_` is unchanged and the ALU is re-processing the same op. |

| 18 | `TimingModel::tick()` ECALL-retirement step (the `EcallRetire` entry of the evaluate sweep) drives `Wire<std::array<bool, MAX_WARPS>> deactivation_request_` after reading `opcoll_->current_output()` between `opcoll.evaluate` and `fetch.evaluate` in the sweep | `FetchStage::evaluate` reads it via the nullptr-tolerant back-pointer and registers it once at the front end's boundary (`deact_q_`, then the echo `deact_q2_`): the retiring warp stays in the fetch scan through this cycle and the next, and any word it wins in either is doomed at its arrival (spec §6.5) | per-warp deactivation mask | **COMBINATIONAL** (single Wire slot, reset top-of-tick, driven mid-tick), REGISTERED from fetch on | back-pressure / control | tick order: opcoll.evaluate → ECALL retirement (drives the wire) → fetch.evaluate (registers it same-cycle). The wire is owned by `TimingModel`, reset in the seed phase, drive sites only in the ECALL-retirement block. Setter nullptr-tolerance: a fetch fixture without the back-pointer sees an all-false mask. | The scheduler's residency (`active_`) drops the cycle after the dispatch; fetch's view one cycle later still, so the two copies agree exactly as the RTL's two residency planes do. |

| 19 | `FetchStage::apply_redirect()` (called from `FetchStage::evaluate` on the cycle the REGISTERED redirect `redirect_q_` stands) drives `Wire<std::array<bool, MAX_WARPS>> instr_buffer_flush_request_` for the redirected warp | each per-warp `InstructionBuffer::commit(flush_bit)` invoked from `TimingModel::tick()`'s commit phase reads its bit from the wire and discards staged contents | per-warp instr-buffer flush request | **COMBINATIONAL** same-tick flush bit (single Wire slot, reset top-of-tick, driven mid-tick by fetch, consumed at commit boundary) | back-pressure / control | tick order: fetch.evaluate drives → commit phase: each warp's instr_buffer.commit(flush_bit) reads the bit. The wire is owned by `TimingModel`. Setter nullptr-tolerance: a fixture without the back-pointer sees no flush requests. | — |

| 20 | `LdStUnit::evaluate` stages a push on the cross-stage `shared_mem_fifo_` `RegFifo<AddrGenFIFOEntry>` (unconditionally — admission was settled before the walk and `LdStUnit` is outside the writeback freeze domain, spec §4.7) when address generation completes for a `SHARED_LOAD`/`SHARED_STORE`; `SharedMemoryUnit::evaluate` reads `shared_mem_fifo_.current_front()` (REGISTERED) and stages a `stage_pop()` on its pop decision. The FIFO is committed in `TimingModel::commit_cross_stage_fifos()` (ungated). `SharedMemoryUnit` produces a 32-lane `SHLD` -> GPRF load writeback into its `result_buffer_` (`Reg<WritebackEntry>`); `WritebackArbiter::evaluate` reads `current_has_result()` and routes through the deterministic single-winner pick across LDST-typed sources (the global gather-buffer file wins by registration order under the §4.7 tier 1 vs tier 2 priority). There is no accumulator path — the SHLDA machinery is deleted, nothing retargeted; the streamer's SMEM ownership handshake with the `TensorUnit` is row 21. **`SharedMemoryUnit` is structurally exempt from the writeback-stall freeze** (row 16): its `commit()` does NOT read the registered stall at all, because the BRAM read pipeline is physically independent of the GPRF write port — the bank-conflict drain countdown, idle FIFO pops, and x0-drop accounting all advance every cycle regardless of stalls asserted by other LDST contention. The unit holds a result for exactly one reason: the **loser-holds mechanic** against the gather buffer (when the arbiter picks the gather buffer as the LDST winner, it never calls `consume_result()` on the `SharedMemoryUnit`, so the `next_release_` wire stays de-asserted, the `commit()` skips the result-release block, and `result_buffer_` re-presents next cycle until a gather-uncontested cycle lets it drain); a reserved `SHLD` result (row 30) is presented at natural completion like any other. The pop side has one admission term of its own: an entry is poppable at push + 2 at the earliest (`head_armed_`, spec §5.7). `PanicController` reads `SharedMemoryUnit::current_busy()` / `current_has_result()` via the wired drained_query_ callable composing `execution_units_drained()`. | `SharedMemoryUnit::evaluate` (FIFO consumer); `WritebackArbiter::evaluate` (LDST single-winner pick); `PanicController` drained query | second cross-stage AGU FIFO + unit→arbiter result edge + loser-holds back-edge via `next_release_` | REGISTERED FIFO (second `RegFifo<AddrGenFIFOEntry>` peer of `LdStUnit` / `SharedMemoryUnit`) + REGISTERED unit→arbiter `current_has_result` + REGISTERED unit `current_busy` / `current_has_result` to PanicController + COMBINATIONAL backward `next_release_` wire driven by `consume_result()` (loser-holds mechanic — NOT the global writeback-stall) | forward-data on the FIFO and the unit→arbiter result edge; back-pressure on the per-source `next_release_` wire (loser-holds against gather buffer only) | tick order: producer `LdStUnit::evaluate()` stages the push -> consumer `SharedMemoryUnit::evaluate()` pops it next cycle. if the arbiter picks the gather buffer as the LDST winner, the `SharedMemoryUnit::consume_result()` is not called and `next_release_` stays de-asserted — the held result re-presents on the next gather-uncontested cycle. The shared-memory FIFO mirrors `addr_gen_fifo_`'s ownership and commit discipline -- ungated cross-stage commit pass, not enrolled in either stage's `commit_all()`. | — |

| 21 | The `TensorUnit` orchestrator's cross-stage edges (spec §4.6.1/§5.7). **(a) SMEM-streamer ownership handshake with `SharedMemoryUnit`, REGISTERED both directions plus one COMBINATIONAL backward acquire wire:** `TensorUnit::evaluate` reads `shared_mem_unit_->current_stream_port_busy()` (committed; under dual-port banks a read-port occupant — an in-flight `SHLD` or a held load result — and under single-port banks any in-flight access, spec §5.7) before asserting its `smem_owned_` grant (`Reg<bool>`), and `SharedMemoryUnit::evaluate` reads `tensor_unit_`'s committed grant — ORed with the streamer's same-cycle `next_smem_acquire()` `Wire<bool>`, asserted on the evaluate of the cycle the grant is staged — before popping a new `SHLD` (single-port: any entry) from `shared_mem_fifo_`; under the default dual-port banks a `SHST` at the FIFO head pops regardless of the grant (write ports are outside it). The wire closes the same-cycle acquisition tie the two committed reads alone would leave open (both sides seeing the read ports free and claiming them together); the tie resolves in the streamer's favor, and the streamer holds the read ports with absolute priority once granted. What it requests the grant *for* is now the operand staging buffer's FILL (plus `TMEMLD` bursts), not the array stream — the array reads the buffer — so the grant is asserted for a few cycles per tile and released between fills rather than held across a run of tiles (spec §4.6.1/§5.7). The handshake shape is unchanged; only the request condition (`compute_needs_smem_request()`) is. Inside a held grant the fill is an **addressed per-cycle read**: one aligned bank-row read per fill cycle, the B tile's rows then the A tile's, ascending within each phase (spec §4.6.1), recovered from committed `FillEntry`/`TensorOp` state by the pure query `compute_fill_read()` — the read address is a wire-level fact of the streamer's address generator on this edge, not an extra modelled edge (no `Reg`/`Wire`, no timing effect; it is captured by the boundary trace's `SMEM_EVENT read fill_read=1` sub-stream). **(b) Scheduler tensor-FIFO occupancy gate, REGISTERED:** `WarpScheduler::evaluate` reads `TensorUnit::current_fifo_size()`/`current_fifo_pushes()`/`current_fifo_capacity()` (committed) and combines them with its own `tensor_issued_total_` in-flight count — a direct clone of the LdSt FIFO-occupancy gate (row order aside, no unit-busy poll, no travel window). | `SharedMemoryUnit::evaluate` (reads the grant + acquire wire); `TensorUnit::evaluate` (reads shared stream-port busy); `WarpScheduler::evaluate` (reads FIFO occupancy) | REGISTERED `Reg<bool>` grant + COMBINATIONAL `next_smem_acquire()` `Wire<bool>` + committed busy read + committed FIFO-size/pushes accessors | **REGISTERED** on the grant, busy, and occupancy edges; **COMBINATIONAL backward** on the acquire wire | back-pressure (grant / acquire / busy / occupancy are all control/back-pressure) | tick order: `TensorUnit::evaluate` (the acquire wire's producer) runs BEFORE `SharedMemoryUnit::evaluate` (its consumer) in the sweep — the standard producer-before-consumer ordering for a backward `Wire`; the remaining edges are committed-state reads and order-independent; the arbiter stays sweep-position #1 as before | — |
| 22 | `TensorUnit::commit` drives a backward per-warp counter-decrement into the scoreboard: on a completion (the FIFO head's TMMA last output row, or a TMEMLD/TMEMZ row write, committing) it calls `scoreboard_->decrement_outstanding_tensor(warp)`; the matching increment is `WarpScheduler::evaluate`'s `increment_outstanding_tensor(warp)` at TMMA/TMEMLD/TMEMZ issue. Completions serialize through the single FIFO head (≤1/cycle). **The decrement is NOT gated by the writeback stall (row 16).** The unit's own stream slots / FIFO / logical clock do freeze on a frozen cycle, so no *new* completion is generated there; but delivery of the decrement is outside the freeze, because its consumer — the scoreboard — commits un-gated (row 8). A completion's decrement therefore fires on the cycle that completion occurs, frozen or not, is consumed exactly once, and is never deferred into a later cycle; no increment can collide with it, since issue is frozen by the same stall (spec §4.6.1/§8). Modeled on the gather buffer's `next_release_` / DivideUnit's `next_drain_` staged-backward precedent. | `Scoreboard` (the `outstanding_tensor_[warp]` counter, read back by `WarpScheduler` for the TWAIT gate) | staged backward per-warp counter decrement | **REGISTERED** (the counter is `Reg`-disciplined double-buffered scoreboard state; the decrement is staged into `next_` and committed at the cycle boundary) | back-pressure / control | tick order: `tensor_.commit` runs in the commit phase and stages the decrement; the scoreboard commit flips it so `WarpScheduler` observes the cleared counter next cycle — the standard scoreboard-clear-visible-next-cycle discipline | — |
| 23 | `TimingModel::tick()`'s top-of-tick panic observation drives `Wire<bool> panic_issue_inhibit_` on the cycle it observes `FunctionalModel::is_panicked()` and calls `panic_->trigger_functional` (defect D2 of the fault-registration contract, spec §4.8) | `WarpScheduler::evaluate` reads it via the nullptr-tolerant back-pointer at the top of `evaluate()` and issues nothing that cycle, closing the boundary-cycle commit window in which one more instruction from another warp would otherwise functionally execute before the flush cascade | panic issue-inhibit | **COMBINATIONAL** (single Wire slot, reset top-of-tick, driven mid-tick) | back-pressure / control | tick order: the top-of-tick panic observation drives the wire before the frontend evaluates, so `scheduler.evaluate` reads this cycle's fresh value. The wire is owned by `TimingModel`, reset in the seed phase. Setter nullptr-tolerance: a scheduler fixture without the back-pointer is never inhibited. | — |
| 24 | The `CopyEngine`'s share of the external-memory transport as an **id-range client** (spec §5.3.4). **(a) Request slot, cache priority:** there is exactly one registered read-request slot per cycle; `CopyEngine::evaluate` reads `mem_if_->next_read_request_staged()` (a COMBINATIONAL same-cycle peek at the `PulseReg<PendingMemoryRequest>`'s staged `valid`) and calls `mem_if_->set_next_read_request(line_addr, num_mshrs + slot)` only when it reads false — the L1 takes the slot whenever it wants it, the engine takes only what is left. **(b) Response FIFO, disjoint head ownership:** both clients read the same committed `mem_responses_` `RegFifo<MemoryResponse>`; `L1Cache::handle_responses` leaves a head whose `mshr_id >= num_mshrs` un-popped, and `CopyEngine::evaluate` — sequenced later in the same sweep — reads `mem_if_->current_has_response()` / `current_response_front()` and calls `stage_response_pop()` for exactly those. Pops are mutually exclusive by the range check, ≤1 staged per cycle by construction. Both engine-side actions are gated on `!wb_arbiter_->current_writeback_stalled()` (the top-of-evaluate freeze, the literal RTL `wr_en && !stall` AND-gate) because the FIFO and the request slot commit **ungated**, outside this unit's gated `commit_all()`. | `CopyEngine::evaluate` (both reads and both writes); `L1Cache::handle_responses` (the range skip) | shared read-request slot + shared response-FIFO head | **COMBINATIONAL** on the `next_read_request_staged()` peek; **REGISTERED** on the request write, the committed response reads, and the staged pop | back-pressure on the slot peek; forward-data on the request and the response | tick order: the `{cache.evaluate → mem_if.evaluate_fabric → mem_if.evaluate_dram → cache.drain_write_buffer}` block runs BEFORE `copy_engine_.evaluate()`, so the slot's state and the cycle's committed responses are both final when the engine reads them | Deadlock-free: the engine's pop is unconditional bookkeeping and it stops requesting when its id-range slots are full, so FIFO occupancy stays bounded by `num_mshrs + copy_engine_max_inflight`. The one accepted coupling is head-of-line: a copy line queued behind a **deferred** cache fill waits out the deferral window (spec §5.3.4) |
| 25 | The `CopyEngine`'s scratchpad **write-port** grant and issue-side backpressure (spec §4.6.2/§5.7) — the mirror image of row 21 with the roles swapped. **(a) Write-port ownership handshake with `SharedMemoryUnit`, REGISTERED both directions plus one COMBINATIONAL backward acquire wire:** `CopyEngine::evaluate` reads `shared_mem_unit_->current_write_port_busy()` (committed; under dual-port banks a store mid-drain, under single-port banks any in-flight access) before asserting its `smem_write_owned_` grant (`Reg<bool>`), and `SharedMemoryUnit::evaluate` reads that committed grant — ORed with the engine's same-cycle `next_smem_write_acquire()` `Wire<bool>` — before popping a **`SHST`** from `shared_mem_fifo_` (single-port: any entry); under the default dual-port banks a `SHLD` at the head pops regardless (read ports are outside this grant). The wire closes the same-cycle acquisition tie the two committed reads alone would leave open; it resolves in the engine's favor (absolute priority), and the engine holds the grant across back-to-back ready rows. **(b) Single-port fallback ordering:** with `shared_mem_dual_port = false` there is one shared port per bank and one owner at a time, ordered streamer > engine > SIMT, so `CopyEngine::evaluate` additionally reads `tensor_unit_->current_smem_owned()` (committed) before acquiring. **(c) Scheduler copy-FIFO occupancy gate, REGISTERED:** `WarpScheduler::evaluate` reads `CopyEngine::current_fifo_size()` / `current_fifo_pushes()` / `current_fifo_capacity()` (committed) and combines them with its own `copy_issued_total_` in-flight count — a direct clone of the row-21(b) tensor gate. | `SharedMemoryUnit::evaluate` (reads the grant + acquire wire); `CopyEngine::evaluate` (reads shared write-port busy and, single-port only, the streamer grant); `WarpScheduler::evaluate` (reads FIFO occupancy) | REGISTERED `Reg<bool>` grant + COMBINATIONAL `next_smem_write_acquire()` `Wire<bool>` + committed busy / streamer-grant reads + committed FIFO-size/pushes accessors | **REGISTERED** on the grant, the two busy reads, and the occupancy edges; **COMBINATIONAL backward** on the acquire wire | back-pressure (grant / acquire / busy / occupancy are all control/back-pressure) | tick order: `CopyEngine::evaluate` (the acquire wire's producer) runs BEFORE `SharedMemoryUnit::evaluate` (its consumer) and before `TensorUnit::evaluate`; the remaining edges are committed-state reads and order-independent | `copy_write_port_blocked_shst_cycles` counts the cycles a head `SHST` is withheld — the priority-inversion watch counter |
| 26 | `CopyEngine::commit` drives a backward per-warp counter-decrement into the scoreboard: when a descriptor's **last scratchpad write** commits it calls `scoreboard_->decrement_outstanding_copy(warp)`; the matching increment is `WarpScheduler::evaluate`'s `increment_outstanding_copy(warp)` at `CPASYNC` issue. Completions serialize through the single command-FIFO head (≤1/cycle) and are strictly in arrival order — load-bearing for `CPWAIT imm > 0` (spec §4.6.2's RTL obligation). **The decrement is NOT gated by the writeback stall (row 16)** — the exact peer of row 22: the engine's row walker and FIFO freeze (no *new* completion is generated on a frozen cycle), while delivery of the decrement sits outside the freeze because the scoreboard commits un-gated (row 8). A completion's decrement fires on the cycle that completion occurs, frozen or not, and is consumed exactly once. The shipped RTL (`copy_engine.sv`'s `comp_valid_q`) is un-gated for the same reason. | `Scoreboard` (the `outstanding_copy[warp]` counter, read back by `WarpScheduler` for the `CPWAIT` scan-time gate) | staged backward per-warp counter decrement | **REGISTERED** (the counter is `Reg`-disciplined double-buffered scoreboard state; the decrement is staged into `next_` and committed at the cycle boundary) | back-pressure / control | tick order: `copy_engine_.commit` runs in the commit phase and stages the decrement; the scoreboard commit flips it so `WarpScheduler` observes the decremented counter next cycle | The panic flush compensates a `CPASYNC` squashed in the issue→accept travel window (`TimingModel::tick`), so a leaked count cannot defeat the drain's quiescence check |
| 27 | `L1Cache` publishes an accepted attempt's outcome into `attempt_outcome_` (a `PulseReg<CacheAttemptOutcome>`): `commit_miss_alloc()` drives ALLOCATED off the allocate, `grant_client_act()` drives GRANTED off the array grant | `CoalescingUnit::evaluate` (the sole consumer today) reads `current_attempt_outcome()` to retire its senior slot's attempt — any producer that holds a command for the length of its attempt may | disposition class + warp id + is-store + the command's own `issue_cycle` | **REGISTERED** forward, one-cycle pulse | forward-data (cache→producer) | the producer reads the committed slot, so it observes the outcome on the cycle after the event that retired the attempt; no tick-order constraint beyond the producer running after `cache.commit()` or in a later tick | The RTL form is `lsu_l1`'s registered response channel (`attempt_retire = grant_hit \|\| alloc_valid`, spec §5.3). The two classes land on **different** cycles — GRANTED at the grant+1, ALLOCATED at the allocate+1, which is one cycle earlier — so a consumer that assumed a uniform span would charge every miss a cycle it does not owe. Wrapped as a `PulseReg` because the outcome is an event: `PulseReg::commit()` resets the staged slot after the flip, so it is valid for exactly one cycle per accepted attempt. **The channel needs no addressing**: only the coalescing unit's SENIOR slot owns the client face and its valid falls the cycle after acceptance, so at most one attempt is ever outstanding and a valid outcome can only be naming that slot's entry — the consumer selects on nothing and treats the warp id / issue cycle as a cross-check. The same property is why a waiting attempt is handled for free: an allocate held MSHR_FULL or a grant that loses the network simply publishes later, and the consumer retires then. |
| 28 | `LoadGatherBufferFile` drives the backward per-warp **outstanding-LSU** decrement into the scoreboard: `commit()` calls `scoreboard_->decrement_outstanding_lsu(warp)` when a completed buffer's writeback is released, and `evaluate()` calls it on the §5.2.1 `x0` drop — the two ways a load's entry ends. The matching increment is `WarpScheduler::evaluate`'s `increment_outstanding_lsu(warp)` at the issue of a global memory op (§4.3). **Neither decrement is gated by the writeback stall (row 16)**, on the same contract as rows 22/26: the scoreboard commits un-gated (row 8), so a completion's decrement lands on the cycle it occurs, frozen or not, and exactly once. | `Scoreboard` (the `outstanding_lsu[warp]` counter, read back by the issue stage for the per-warp memory gate) | staged backward per-warp counter decrement | **REGISTERED** (the counter is `Reg`-disciplined double-buffered scoreboard state; the decrement is staged into `next_` and committed at the cycle boundary) | back-pressure / control | tick order: `gather_file_.commit` runs ahead of `scoreboard_.commit` in the commit phase, so the scoreboard flip carries this cycle's decrement and `WarpScheduler` observes the freed budget on the NEXT cycle — the registered clear §4.3 specifies, one cycle later than a same-tick probe would give | The panic flush resets the gather file without decrementing; the counters gate nothing after a panic (the scheduler never evaluates on the panic branch). RTL counterpart: the two calls are TWO SEPARATE FACES, because the release and the drop are not observable at one place in hardware — `gdec_valid`/`gdec_warp` is the writeback release, folded at the composition as `wbr_valid_q && wbr_accept` (the grant IS the event; `lsu_gather_file` publishes no release pin), while `gxd_valid_q`/`gxd_warp_q` is a registered one-cycle pulse the gather file raises on the `x0` drop, which never presents and so is invisible to that fold. The scoreboard sums both arms alongside row 29's, and neither is freeze-gated on either side |
| 29 | `CoalescingUnit::evaluate` drives the peer decrement for the entries that produce no gather writeback: `scoreboard_->decrement_outstanding_lsu(warp)` on §5.2's ENTRY-RETIRE event — a store entry's final retire (or a fully inactive store closing at its unload), and a fully inactive LOAD, which never claims a buffer. The exact peer of row 28, and the only completion a store entry has. **Not gated by the writeback stall (row 16)** — same contract: the scoreboard's un-gated commit (row 8) takes the decrement on the cycle the entry retires, frozen or not, exactly once. | `Scoreboard` (the `outstanding_lsu[warp]` counter) | staged backward per-warp counter decrement | **REGISTERED** (staged into `next_`, committed at the cycle boundary) | back-pressure / control | tick order: `coalescing_->commit` and `scoreboard_.commit` both run in the commit phase with the scoreboard last, so the decrement is visible to `WarpScheduler` on the next cycle | RTL counterpart: `lsu_coalescer`'s `eret_valid_q` / `eret_warp_q` entry-retire pulse, which publishes the same three edges (a store's final retire, and a seed-empty unload of either direction) |
| 30 | The SHLD reserved-writeback pair (spec §4.3/§4.7/§5.7), REGISTERED both directions. **(a) Shared-path occupancy, `SharedMemoryUnit` → `WarpScheduler`:** `WarpScheduler::evaluate` reads `SharedMemoryUnit::current_completions_total()` (committed monotonic count of completion events — a consumed `SHLD` writeback, an `x0` drop, a finished `SHST`) and subtracts it from its own `smem_issued_total_`; the difference is the shared path's whole population, read by the shared-FIFO occupancy gate (against the shared FIFO's capacity — the shared path's counterpart of the global-path accounting in row 4, spec §4.3) and, as a zero test, by the path-empty precondition of the SHLD reserved-writeback gate — the twin of the LDST/tensor/copy FIFO-occupancy accounting (rows 4/21/25). **(b) Store-path quiescence, `SharedMemoryUnit` → `WarpScheduler`:** `WarpScheduler::evaluate` reads `SharedMemoryUnit::current_store_path_quiescent()` (committed: nothing queued, no store in service, no store record still landing) twice — sampled into `sq_q_` every cycle (frozen or not) and ANDed as last cycle's value into the §4.9 barrier release at the SELECT rank, and read live at the ELIG rank, ANDed with the same in-transit pair (the completion total one cycle back), into the §5.7 shared-store RAW gate that holds a `TMMA`/`TMEMLD` out of issue. **(c) Deadline clock, `WarpScheduler` → `SharedMemoryUnit`:** `SharedMemoryUnit::evaluate` reads `WarpScheduler::current_logical_cycle()` (the committed stall-gated logical counter — the clock every reserved-`SHLD` deadline is stamped in) when a load completes, only to classify the completion as in / before / after its reserved slot; nothing is held to the deadline — the unit presents every completion at natural completion. | `WarpScheduler::evaluate` (occupancy and quiescence reads); `SharedMemoryUnit::evaluate` (deadline-clock read) | monotonic completion count + quiescence predicate + logical-cycle counter (deadline classification) | **REGISTERED** (all are committed-state accessor reads) | back-pressure / control (occupancy and quiescence gate issue and the barrier release; the clock read is instrumentation) | order-independent: every edge is a committed-state read; the deadline itself rides `AddrGenFIFOEntry.smem_wb_deadline` through the row-20 FIFO path, stamped at issue | `smem_wb_reserved` / `smem_wb_reserved_hits` / `smem_wb_reserved_early` / `smem_wb_reserved_late` / `smem_wb_reserve_deferral_cycles` / `smem_writeback_preempt_cycles` instrument the reservation; `smem_store_drain_stall_cycles` and `barrier_smem_drain_hold_cycles` the two quiescence consumers |
| 31 | The issue stage's own three ranks (spec §4.3): `WarpScheduler::elig_rank` writes the per-warp `IssueVerdict` array `verdict_` (next_) at cycle `E`; `WarpScheduler::select_rank` reads `verdict_.current()` at `E+1`, picks, and writes the record into `act_` (next_); `WarpScheduler::act_rank` reads `act_.current()` at `E+2` and writes `output_` (next_) — the issue face, read downstream through the row-7 pull at `E+3` | `WarpScheduler::select_rank` (verdicts), `WarpScheduler::act_rank` (the picked record); the row-13 flush cascade's counter compensation also reads `current_act_output()` as one of the three pick→accept slots | per-warp verdicts, the picked `IssueOutput`, the issue face | **REGISTERED** at every rank; the pick's stage-owned effects (scoreboard set, counters, countdowns, bitmap, issued totals, shadow, barrier arrival) are staged at the pick and read by the ELIG rank that runs after it in the same `evaluate()` — the intra-stage staged self-read that stands in for the hardware's depth-2 bypass | forward-data (intra-stage) | all three ranks freeze together under the row-16 stall (the gated `commit_all()`); the SELECT rank's live terms (`active_`, the barrier planes, the branch shadow, the `TMEMRD` parity query at lookahead 3) are read at the pick, every other gate one rank earlier — which is why a producer-freed gate (a scoreboard clear, a counter decrement, a FIFO take, the divide's busy fall, a buffer filling) is honored by the evaluation after the cycle it lands | the `WarpScheduler` diagnostics and stall counters are attributed at the SELECT cycle |
| 32 | The multi-SM composition's seam (spec §6.8), outside any one SM's sweep: `MemPortLink` (each SM's port in a multi-SM machine) and `MultiSmMachine` (the control-plane end) | the link's downstream port (the splitter) and the SM it fronts; each SM's export face, the sync node and the SM's launch / grant / inhibit pins | commands, completions, the write stall; control-plane words | link: REGISTERED forward both ways + COMBINATIONAL backward stall; control plane: REGISTERED only | forward-data (commands, completions, launch, grant, exported planes) + back-pressure (the write stall, the inhibit) | the link's sweep is `evaluate_fabric` (responses, acceptance, the downstream's fabric half) then `evaluate_dram` (the downstream's DRAM half, the hand-off, the stop, the stall drive), inside row 15's memory-ordering quadruple; the machine reads every pipe's far end before stepping it, so a word stepped in cycle t is read in cycle t + depth | **(a) The memory link** is row 15's boundary with one more backend in front: its request slots are REGISTERED forward exactly as row 15's, it hands a command to its downstream's own REGISTERED request slots `soc_link_stages + 2` ticks after its slot commits, and it re-stages the downstream's committed completions onto the SM's response queue `soc_link_stages` ticks after they become visible. It reads the downstream's `next_write_request_stall(line)` in its own `evaluate_dram()`, after the downstream has evaluated — the position from which the SM's write drain reads a bare port's stall. Its `request_stall_` (the SM transport's burst hold OR the far end's stop as it stands at the SM's `waitrequest`) is reset at the top of `evaluate_fabric()` and driven at the end of `evaluate_dram()`, before the write drain; the stop is REGISTERED backward (the §4.7 form), computed off committed occupancy and consumed `soc_link_stages + 1` cycles later, the far FIFO's headroom its skid. **(b) The control-plane link:** `MultiSmMachine` carries every SM-to-control-plane signal — the launch pulse, the grant and the panic inhibit inbound; ready, drained, all-warps-inactive, DONE and the panic face outbound — through per-SM `CtrlPipe` chains of `soc_link_stages + 1` ranks, and the port seam's idle through one more `CtrlPipe` rank, all stepped once per machine cycle after every SM has ticked. |

### Intra-module same-tick wires (`L1Cache`)

These three wires never cross a module boundary — producer and consumer are
both inside `L1Cache`, ordered by its own `evaluate()`/`drain_write_buffer()`
sequence — so they sit outside the cross-stage table above (and outside the
diagram extractors), but they carry the same classification discipline:

| Producer | Consumer | Payload | Cycle | Direction | Ordering | Notes |
|---|---|---|---|---|---|---|
| `L1Cache::step_external_reads` drives `read_holds_port_` on any cycle a queued read owns the wrapper face — because it submitted, or because its screen verdict has not been computed yet | `L1Cache::drain_write_buffer`, which runs later in the sweep (after `mem_if.evaluate_dram()`) | one-bit "a read has the face this cycle" | **COMBINATIONAL** backward | back-pressure (read path→write drain) | `cache.evaluate()` (which ends with `step_external_reads()`) runs before `cache.drain_write_buffer()` in `TimingModel::tick()`'s memory-ordering quadruple, so the wire is driven before its consumer reads it | This is §5.6's "reads strictly over writes at the wrapper face, and a warming-up read is not overtaken". A write starts only when there is no read head at all, or the head present carries a *valid* verdict that says MATCH — letting a write in during a warm-up would grant the channel on the strength of a verdict that has not been computed. |
| `L1Cache::queue_write_through` drives `staged_write_line_` with the line address of the write-through record staged this cycle | `L1Cache::write_buffer_holds_line`, called from `step_external_reads` later in the same `evaluate()` | line address, or −1 | **COMBINATIONAL** same-tick | forward-data (compose tap→read screen) | `apply_line_port_results()` runs near the top of `cache.evaluate()`; `step_external_reads()` runs at the end of it | §5.3.2: the screen's equality covers the registered write slot as well as the queue entries, because the enqueue and the entry's appearance in the buffer are one event architecturally and only the registered forward edge separates them by a cycle. |
| `L1Cache::handle_responses` drives `fill_taken_` on the cycle it takes a fill off the response queue | `L1Cache::grant_fill_install`, called immediately after it in the same `evaluate()` | one-bit "the fill FSM took a line this cycle" | **COMBINATIONAL** same-tick | back-pressure (response consumption→fill arbitration) | `handle_responses()` runs before `grant_fill_install()` inside `cache.evaluate()` | The cycle the response is taken IS B — the fill FSM's descriptor read — so the arbitration countdown must start on the cycle after it, not on B itself. Without the wire the install would be granted at B+4 rather than the §5.3 schedule's B+5. |

If a future change adds a new cross-stage edge, append a row here with
its classification (cycle axis + direction axis).

`tools/render_signal_diagram.py` emits the whole-pipeline architecture
poster (Graphviz DOT + Mermaid + an editable `signal_diagram.drawio`
file, plus SVG/PNG with `--svg`) with modules grouped into Frontend &
Issue / Execute / Memory / Writeback / Control clusters and edges styled
by classification (cycle discipline as line style, direction as
overlay). The `.drawio` file carries the same layout but with draggable
boxes and orthogonal connectors for hand-editing in draw.io /
diagrams.net. The DOT poster is a fixed 2-D layout —
Frontend on the left, the Execute units as a vertical bank, Memory to
the right, Writeback below Memory, and Control as a band across the top
— pinned by hand-assigned coordinates (`MODULE_GRID`) and rendered with
Graphviz `neato`, not `dot`. The renderer drives off two extractors:

- **`--source=ast` (default).** The libclang extractor under
  `tools/diagram_extract_ast.py` walks the timing translation units in
  `build/compile_commands.json` (run `cmake -B build && cmake --build
  build` first). The C++ source is the source of truth, so the diagram
  picks up new modules and edges automatically. The extractor refuses to
  emit a graph if structural completeness checks fail: `TimingModel`'s
  required component fields must resolve, and a high-signal floor of core
  issue/execute, writeback, panic-drain, memory-handshake, and writeback-
  stall edges must be present. This catches partial libclang parses
  (for example, missing compiler resource headers that make
  `std::unique_ptr<T>` members opaque) before they can produce a
  plausible but incomplete diagram.
  If libclang cannot find builtin compiler headers in a local environment,
  set `CLANG_RESOURCE_DIR` to the matching clang resource directory; the
  devcontainer installs clang/libclang 18 and sets this to
  `/usr/lib/llvm-18/lib/clang/18`.
- **`--source=markdown`.** The legacy extractor under
  `tools/diagram_extract_md.py` parses the per-boundary inventory above.
  Retained as the cross-check view of the same data.

Run `python3 tools/render_signal_diagram.py --validate` to diff the two
extractors. Documented carve-outs live in
`render_signal_diagram.VALIDATE_ALLOW_LIST`; everything else fails the
diff. The snapshot test at `tests/test_signal_diagram.py` pins module
count, the AST extractor's no-error contract, and a hand-curated edge
floor; it is registered in CTest as `signal_diagram_ast_snapshot`.

## Forbidden patterns

The following are explicit violations of the discipline. Code review
should flag any of them when they appear in the timing model.

- **Plain mutable members read across stages mid-evaluate.** A bool/int
  written by stage A's `evaluate()` and read by stage B's `evaluate()` in
  the same tick. Use REGISTERED next/current with `current_*` accessor, or
  a COMBINATIONAL-backward `next_*` signal with a call-site comment.
- **Combinational-forward `next_*` reads.** A `next_*` cross-module read
  whose reader evaluates *before* the producer collapses a cycle of
  pipeline depth and makes correctness sweep-order-dependent. Forward
  data must be a REGISTERED `current_*` edge. No legitimate
  combinational-forward edge exists in the model;
  `tools/lint_timing_naming.py` checks every `other->next_*()` read
  against the real `TickStage` evaluate order and fails the build on one
  whose reader runs first, unless `ORDER_EXCEPTIONS` names it with a
  reason.
- **Pre-evaluate setters that latch live state from another stage.**
  Examples in flight: `set_opcoll_free`, `set_decode_pending_warp`,
  `set_units_drained`, `set_unit_ready_fn`. These hide ordering
  dependencies inside `tick()` and silently invert when the orchestrator
  reorders calls. Expose the signal as a `const current_*()` accessor on
  the consumer that reads only its own committed state.
- **`consume_*` calls that synchronously mutate the other stage's
  state.** `WritebackArbiter::consume_result` flipping
  `unit.result_buffer_.valid = false` is the canonical case. Mutate only
  the unit's `next_*` slot; `commit()` performs the flip.
- **Mid-tick mutations of committed state that bypass `commit()`.**
  `fetch_->redirect_warp`, `decode_->invalidate_warp`, the panic
  `reset()` cascade, and direct writes to `warps_[w].branch_in_flight`
  fall under this rule. Express the request as a REGISTERED signal and
  let each stage flush at its own commit.
- **REGISTERED accessor not prefixed `current_*`.** A `const` accessor
  returning a committed-state value must use the `current_*()` prefix.
  Names with `is_*` filler (`is_busy`, `is_pending`, `is_in_flight`)
  are violations — drop the filler and add the cycle prefix. The lint's
  `LIFECYCLE_METHODS` allowlist (`tools/lint_timing_naming.py`) carves
  out a small set of orchestrator/aggregate-status predicates that
  predate the rule and span genuine REGISTERED state: `is_active` /
  `is_done` on `PanicController`, and `is_idle` on
  `CoalescingUnit` / `L1Cache` / `ExternalMemoryInterface`. Treat
  these as named historical exceptions, not a license for new
  `is_*`-prefixed accessors.
- **COMBINATIONAL accessor not prefixed `next_*`.** A `const` accessor
  returning a live mid-tick value must use the `next_*()` prefix.
- **Predicate that doesn't follow the postfix design language.** No
  `is_*` filler on state predicates; reserve the `has_<noun>` form for
  possession predicates that precede a `consume_*` call. Inverse-polarity
  twins of an existing predicate (e.g. `ready_out` opposite `current_busy`)
  are still discouraged — default to asserted=blocking unless the
  local reading is clearer with a different polarity, and document the
  exception per the polarity guidance section above.
- **Cross-stage read inside a lambda body or free-function helper
  where the receiver is a parameter.** Hides the producer endpoint from
  static analysis. Inline the read at the call site or move it to a
  method on the producer module so libclang can resolve it.
- **REGISTERED state field exposed as `public`.** Must go through an
  accessor (`current_*()` / `next_*()`).

`tools/lint_timing_naming.py` enforces the prefix / postfix / polarity
/ field-shape rules mechanically. Enforcement is wired through the
`timing_naming_lint` CTest target — any finding fails the build. Use
`tools/lint_timing_naming.py --report-only` locally to inspect findings
without failing. Suppress a single finding with a per-line comment
`// timing-naming-allow: <reason>`.
