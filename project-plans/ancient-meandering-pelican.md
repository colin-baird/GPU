# Clean-Room Reference Traces for Timing-Model Fidelity

## Context

We want to judge the fidelity of the cycle-accurate timing model (`sim/timing/`)
against an **independently derived** reference, rather than against itself. The
plan is to hand-construct cycle-by-cycle expected traces for a set of boundary
scenarios **from the architectural spec alone**, deliberately without reading
the implementation, so the reference cannot inherit the simulator's bugs.

Three behaviors are the probe targets:

1. **Scoreboard conflicts** — RAW and WAW stalls, and the negative cases that
   must *not* stall (WAR, independent ops).
2. **Branch redirection** — correct prediction, misprediction flush, the
   JAL/JALR policy corners, and the once-per-branch side-effect dedup.
3. **Memory timing** — exercised both in isolation (coalescing → cache →
   memory interface → gather buffer) and, for two cases, through the full pipe
   so the load→scoreboard→gather-writeback interaction is covered.

The deliverable is a **reference document** of hand-calculated cycle tables with
spec citations and the exact contracted observables to check (per Appendix B).
Comparing it against the simulator is a separate, later step; this document is
the yardstick.

### Clean-room discipline (binding constraint on execution)

- Expected cycles are derived **only** from `resources/gpu_architectural_spec.md`
  and `resources/timing_discipline.md`. **No reading of `sim/src/` or
  `sim/include/`** while constructing the reference.
- Therefore **no Explore/Plan/implement subagents** are dispatched during
  authoring — their function is to read the codebase, which would contaminate
  the reference. This is an intentional deviation from the default plan-mode
  subagent workflow.
- Where the spec under-determines a sub-cycle boundary (e.g. whether the fixed
  memory latency counts from request-submit or from admission), the reference
  states the assumption explicitly and flags the ±1-cycle ambiguity as a point
  to *validate*, not to silently match. A divergence there is a finding, not an
  error in the reference.

## Fixed configuration (baseline for every cycle table)

Unless a scenario says otherwise, all numbers assume:

| Parameter | Value | Source |
|---|---|---|
| `num_warps` | **1** (primary); 2 only where cross-warp interaction is the probe | spec §3 |
| `multiply_pipeline_stages` (`STAGES`) | 3 | §4.6 |
| `DIVIDE_LATENCY` | 32 | §4.6 |
| `TLOOKUP_LATENCY` | 17 | §2.3, §4.6 |
| `external_memory_latency_cycles`, backend `fixed` | 17 | §5.6 |
| cache line | 128 B, direct-mapped, write-through/write-allocate | §5.3 |
| MSHRs | 4 | §5.3.1 |
| `num_ldst_units` | 8 → addr-gen latency `ceil(32/8) = 4` | §4.3, §5.1 |
| instruction-buffer depth | 3 | §4.2 |
| warp size | 32 lanes | §3 |

## Derived timing primitives (the heart of the reference — review these first)

Everything downstream is built from these. They are derived from §4.2–§4.7, §8,
and the tick/evaluate ordering in `timing_discipline.md`. **If a primitive is
wrong, every table built on it is wrong — these are the highest-leverage thing
to sanity-check.**

**P1 — First-issue cycle (clean single-warp launch).** Fetch I0 @1; decode +
buffer-push @2 (buffer occupant visible end of cycle 2); scheduler issues I0
@**3**. Steady state then delivers one instruction to the buffer per cycle, so
back-to-back independent ops issue @3, @4, @5, … (§4.2 steady-state diagram;
scheduler runs last in the sweep and pops the buffer).

**P2 — Issue → writeback offset.** For an op issued at cycle `T`, the writeback
arbiter *consumes* its result at:

```
arbiter_consume(T) = T + 2 + ExecLatency
   ExecLatency:  ALU/CSR = 1,  MUL = STAGES (3),  DIV = 32,  TLOOKUP = 17
   VDOT8 = MUL + 1 (extra operand-collector cycle)
```

This reproduces the spec's offset table (§4.7): ALU 3, MUL 5, DIV 34, TLOOKUP
19, VDOT8 6. Cycle positions: issue @T → operand-collect @T+1 → unit input @T+2
→ … → arbiter-consume per formula. (Three registered forward edges on
scheduler→opcoll→unit→arbiter; opcoll contributes the rest.)

**P3 — Scoreboard set/clear visibility (§4.7, §8).**
- `set_pending(rd)` is written by the scheduler at issue cycle `T`; committed
  end of `T`; visible to the scheduler's eligibility scan from `T+1`.
- `clear_pending(rd)` is written by the arbiter at `arbiter_consume(T)`;
  committed end of that cycle; visible from the **next** cycle.
- ⇒ A dependent (RAW or WAW) op becomes eligible at
  `clear_visible = arbiter_consume(T) + 1 = T + 3 + ExecLatency`, and issues
  then (single warp, nothing else competing).

**P4 — Branch resolution / redirect (§4.2, §4.3, rows 5/12/17).** Branch issued
@T sets `branch_in_flight` (visible @T+1); the ALU resolves it during its
execute evaluate @**T+2** and asserts the **combinational-backward** redirect,
read the *same cycle* by fetch/decode.
- **Correct prediction:** ALU clears the shadow @T+2 (REGISTERED → scheduler
  sees clear @T+3); no flush. Warp ineligible @T+1, @T+2; eligible @T+3.
- **Misprediction:** fetch applies the flush @T+2 (buffer flushed, PC ← actual
  target, in-flight fetch reg invalidated, shadow cleared at fetch so scheduler
  still sees it set through @T+2, cleared @T+3). Redirected fetch @T+3 → buffer
  @T+4 → issue @**T+5**. `branch_flushes += 1`.

**P5 — Memory edge accounting, `fixed` backend (§5.2–§5.3.3, rows 9/10/11/15).**
For a command staged by coalescing at cycle `C`:
- `C`   coalescing stages load/store cmd (registered cmd slot).
- `C+1` cache consumes cmd. **Hit:** extract into gather buffer same cycle.
  **Miss:** allocate primary MSHR, stage external read request.
- `C+2` memory interface admits the request; fixed-latency countdown (17) starts.
- `C+19` (= C+2+17) memory interface produces the response.
- `C+20` cache reads the response (registered response queue, 1 cycle late),
  installs the line, fill-extracts the 32 lanes into the gather buffer.
- `C+21` gather `filled_count == 32` → writeback request; arbiter (variable
  source, wins the port) commits the 32-lane writeback; scoreboard clears
  (visible `C+22`).

> Ambiguities to **validate, not assume away**: (a) does the 17-cycle latency
> count from submit (`C+1`) or admission (`C+2`)? (b) is the response read the
> same cycle it is produced or the next? Each shifts the miss latency by ±1.
> The reference fixes the choices above and marks them as the spot to compare.

## Scenario catalog

Legend — **Layer:** SW = single-warp full pipe, 2W = two-warp full pipe,
MEM = subsystem-direct (coalescing/cache/mem-if/gather driven from a known
addr-gen FIFO entry). **Fidelity:** *exact* = full cycle table; *spot* =
key-cycle observables only (full interleave too intricate to hand-calc reliably).

### Group A — Scoreboard conflicts

| ID | Layer | Sequence | Probes | Headline expected | Fidelity |
|----|-------|----------|--------|-------------------|----------|
| A1 | SW | `ADD x5,x1,x2` ; `ADD x6,x5,x3` | RAW, short producer | dep issues @7 (3-cycle stall) | exact |
| A2 | SW | `MUL x5,x1,x2` ; `ADD x6,x5,x3` | RAW, latency scales with producer | dep issues @9 | exact |
| A3 | SW | `DIV x5,x1,x2` ; `ADD x6,x5,x3` | RAW, longest producer | dep issues @38 | exact |
| A4 | SW | `DIV x5,x1,x2` ; `ADD x5,x3,x4` | **WAW** (asymmetric latency, §8) | 2nd writer stalls to @38, not @4 | exact |
| A5 | SW | `ADD x5,x1,x2` ; `ADD x1,x3,x4` | **WAR is not tracked** (negative) | 2nd issues @4, no stall | exact |
| A6 | SW | three independent `ADD`s | no false stalls (negative) | issue @3,@4,@5 | exact |
| A7 | 2W | both warps run A3's RAW chain | per-warp scoreboard + latency hiding | two DIVs overlap; total ≪ 2× single | spot |

### Group B — Branch redirection

| ID | Layer | Sequence | Probes | Headline expected | Fidelity |
|----|-------|----------|--------|-------------------|----------|
| B1 | SW | backward `BNE`, actually taken | correct backward-taken prediction | no flush; shadow window @T+1..T+2; next issue @T+3 | exact |
| B2 | SW | forward `BEQ`, actually taken | **mispredict flush** | `branch_flushes=1`; redirected issue @T+5 | exact |
| B3 | SW | `JAL` | predicted-taken, always correct; writes rd | no flush; shadow window | exact |
| B4 | SW | `JALR` | **always mispredicted** (fall-through pred) | `branch_flushes=1`; redirect to rs1+imm; issue @T+5 | exact |
| B5 | 2W | branch resolving on a writeback-stall cycle | once-per-branch dedup (row 17) | `branch_flushes=1` & `branch_mispredictions=1` despite stall (not 2) | spot |

### Group C — Memory timing (subsystem-direct)

| ID | Layer | Driver | Probes | Headline expected | Fidelity |
|----|-------|--------|--------|-------------------|----------|
| C1 | MEM | coalesced load, line resident | read hit, full-warp extract | gather writeback ≈ cmd+2; one extraction | exact |
| C2 | MEM | coalesced load, line absent | read miss → fill | writeback ≈ cmd+21; 1 external read | exact |
| C3 | MEM | load across 2 resident lines | **all-or-nothing fallback** → 32 serialized hits | gather fills 1 slot/cycle over 32 cycles | exact |
| C4a | MEM | serialized load, ≥2 lanes same missing line | **same-line MSHR merging** (load secondary) | external reads = unique lines; secondaries drain 1/cycle after primary fill | spot |
| C4b | MEM | store-miss to line L, then load L while outstanding | **RAW across miss** + chain + pin | load secondary reads post-store line; line pinned until write-ack | spot |
| C5 | MEM | store hit | write-through, no writeback, write-ack pin | no register writeback / no scoreboard clear; set pinned until ack | exact (cmd path), spot (ack) |
| C6 | MEM | serialized load, >4 distinct missing lines | **MSHR exhaustion** stall | 5th miss stalls `MSHR_FULL` until first fill (~17 cyc) | spot |
| C7 | MEM | fill coincident with hit extraction | **port arbitration** FILL>HIT | hit path stalls 1 cycle (`fill_conflict_retry`) | spot, optional |

### Group D — Memory through the full pipe

| ID | Layer | Sequence | Probes | Headline expected | Fidelity |
|----|-------|----------|--------|-------------------|----------|
| D1 | SW | `LW x5,0(x1)` (coalesced hit) ; `ADD x6,x5,x3` | load-use: scoreboard pending on issue, clears on gather writeback (variable, no fixed offset) | dep stalls until gather writeback commits | exact |
| D2 | 2W | a load and a fixed-latency op completing same cycle | **writeback stall** (load preempts fixed, §4.7 row 16) | `fixed_writeback_preempted_cycles ≥ 1`; total_cycles +1; pipeline frozen 1 cycle | spot |

## Worked examples (method validation — one per group)

**A1 (RAW, ALU→ALU), exact.** Producer `ADD x5` issues @3 (P1). `set_pending(x5)`
visible @4. `arbiter_consume = 3+2+1 = 6` (P2); `clear(x5)` visible @7 (P3).
Dependent `ADD x6,x5` is buffered @4 but sees x5 pending @4,@5,@6 → stalls;
issues @7. Its own writeback @10, clear @11. **Observables:** dep issue cycle 7;
RAW stall 3 cycles; `total_instructions_issued` reaches 2 by cycle 7; per-warp
RAW-stall counter = 3.

**B2 (mispredict), exact.** Forward `BEQ` issues @T, predicted not-taken; fetch
keeps fetching fall-through (wrong path), which is buffered but blocked from
issue by `branch_in_flight`. ALU resolves @T+2, asserts redirect; fetch flushes
the buffer and sets PC←target @T+2; scheduler sees shadow cleared @T+3.
Redirected fetch @T+3 → buffer @T+4 → first correct-path issue @T+5 (P4).
**Observables:** `branch_flushes=1`, `branch_mispredictions=1`; first redirected
issue at T+5; committed `CycleTraceSnapshot` shows the warp resting through the
refill window.

**C2 (coalesced miss), exact.** From coalescing cmd @C: miss detected @C+1
(primary MSHR + external read staged); admitted @C+2; response @C+19; line
install + fill-extract @C+20; gather writeback @C+21; scoreboard clear @C+22
(P5). **Observables:** `total_cycles` for the isolated transaction; external
read count = 1; cache miss counter = 1; gather writeback cycle. The two flagged
±1 boundaries are called out inline in the table.

## Deliverable: the reference document

- **File:** `resources/timing_reference_traces.md` (new doc; per CLAUDE.md, docs
  live in `resources/`). On creation, add a pointer to it under **Key
  References** in `.claude/CLAUDE.md` (the `AGENTS.md` symlink view updates
  automatically) — that is the only doc-sync obligation this triggers (no code
  changes, no spec/arch/trace-doc edits).
- **Structure:** (1) clean-room methodology + the fixed config; (2) the derived
  timing primitives P1–P5 with spec citations; (3) one section per group A–D,
  each scenario carrying the driver/sequence, the spec citations, a
  cycle-by-cycle table (or key-cycle list for *spot* items), and the explicit
  list of Appendix-B observables it pins; (4) an "ambiguities to validate"
  appendix collecting every ±1 boundary the reference had to choose.
- Every expected number is annotated with the primitive/section it comes from,
  so a reviewer can audit the derivation without rerunning it.

## Verification (how the reference gets used later — out of scope for this doc)

Each scenario names the contracted surface it asserts (spec Appendix B.1/B.2):
`total_cycles`, `total_instructions_issued`, `branch_flushes`, per-unit counts,
cache hit/miss + external-memory counters, `fixed_writeback_preempted_cycles`,
cited per-warp stall counters, committed `CycleTraceSnapshot` classifications,
and final architected register state. A follow-up task (separate approval) would
wire selected scenarios to the simulator and compare; mismatches are triaged as
either a sim bug or a reference ambiguity (the flagged ±1 boundaries first).

## Open points (will confirm before/while authoring)

- **First-issue cycle (P1)** assumes the buffer occupant is visible to the
  scheduler the cycle after decode. If the spec's steady-state diagram instead
  implies a one-cycle-later push, every absolute cycle shifts by +1 (the
  *relative* stalls are unaffected). Flagged as the first ambiguity.
- **A7/B5/D2** are *spot* by design; if you want any promoted to a full exact
  table I will attempt the full interleave for that one (higher hand-calc risk).
