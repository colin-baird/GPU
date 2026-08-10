# Timing-Model Fidelity: Clean-Room Reference Traces

**Status:** Reference (hand-calculated). **Source of truth for these traces:**
[`gpu_architectural_spec.md`](gpu_architectural_spec.md) and
[`timing_discipline.md`](timing_discipline.md) **only**.

## Purpose and method

These are hand-constructed, cycle-by-cycle expected traces for a set of boundary
scenarios, derived **exclusively from the architectural spec and the cross-stage
timing discipline** — deliberately *without* consulting the simulator source.
They form an **independent reference** for judging the fidelity of the timing
model (`sim/timing/`): the simulator is compared *against* these numbers, not
the other way round, so the reference cannot inherit a simulator bug.

**Clean-room rule.** Every expected cycle below is justified by a spec section
or a derived primitive (P1–P5). Where the spec under-determines a sub-cycle
boundary, the reference **fixes a choice and flags it** (see
[Ambiguities to validate](#ambiguities-to-validate)). A simulator divergence at
a flagged boundary is a *finding to triage*, not automatically a reference
error. Relative quantities (stall lengths, ordering, flush counts) are robust
even where an absolute cycle carries a ±1.

**Fidelity tags.** *exact* = full cycle table believed unambiguous given the
stated config. *spot* = key-cycle observables only; the full interleave is too
intricate to hand-calculate with confidence and the headline invariant is what
matters.

## Fixed configuration

Unless a scenario overrides it:

| Parameter | Value | Source |
|---|---|---|
| `num_warps` | 1 (primary); 2 where cross-warp interaction is the probe | §3 |
| `multiply_pipeline_stages` (`STAGES`) | 3 | §4.6 |
| `DIVIDE_LATENCY` (max compute iterations; early-out; decoupled compute/writeback) | 32 | §4.6 |
| `TLOOKUP_LATENCY` | 17 | §2.3, §4.6 |
| `external_memory_latency_cycles` (backend `fixed`) | 17 | §5.6 |
| cache line / policy | 128 B, direct-mapped, write-through + **no-write-allocate (write-around)**; read misses allocate, store misses allocate only as secondaries onto an in-flight same-line fill | §5.3 |
| MSHRs | 4 | §5.3.1 |
| `line_port_beat_lanes` | 32 with `l1_banked_line_port = false` — the degenerate one-beat configuration on the unconditional whole-line port (the shipped default is the banked quarter port at 8 lanes/beat; see the pin note below) | §5.3, §5.3.1 |
| `num_ldst_units` | 8 → addr-gen latency `ceil(32/8)=4` | §4.3, §5.1 |
| instruction-buffer depth | 3 | §4.2 |
| warp size | 32 lanes | §3 |

Registers `x1`–`x6` are preloaded kernel arguments and `x7`–`x31 = 0` at launch
(§6.3); none are scoreboard-pending at launch.

**Line-port pin.** Every trace here is derived at the degenerate one-beat
`line_port_beat_lanes = 32` against the unconditional whole-line port
(`l1_banked_line_port = false`), where each lane↔line crossing completes the
cycle it is granted — the single-cycle extraction the cache rows assume. That
pin is the *derivation basis*, and it remains so; it is no longer the shipped
configuration.

The shipped default is the **banked quarter port**: 8 lanes/beat against one
of the line's four 32-byte quarters, beats formed by §5.3's fixed phased walk,
so a crossing occupies the shared network for
`N = Σ_p max(1, quarters touched by phase p)` beats with `N ∈ [4, 16]`, its
effect landing on the final beat (a fill is always exactly 4). Against the
one-beat pin that shifts the affected primitives by `+(N−1)`: coalesced-hit
cmd→gather-raises becomes `N` cycles instead of 1 — 4 for the unit-stride
warps these traces use, more only when a lane phase straddles a quarter
boundary; a fill's extracted data (and the gather raise) lands 3 cycles after
the grant beat, while the tag install / MSHR release / pin clear stay at the
grant beat; a store hit's line compose delays its L1 update and write-buffer
push to the final beat; and the fully-scattered C3 shape serializes at one
grant per single-lane extraction, each costing the 4-beat floor. Because `N`
is request-dependent, those shifts are no longer a constant that could be
folded into a hand-derived table at all: the variable-`N` schedule is pinned
at unit level by `sim/tests/test_line_port_beats.cpp` (the charge, the grant
cadence, and the FILL > secondary drain > HIT regrant priority) and
`sim/tests/test_l1_bank_cost.cpp` (the walk's beat count itself) rather than
re-derived per trace. The traces stay at the one-beat pin so their hand
calculations remain exact.

---

## Derived timing primitives

These are the foundation. Audit them first — every table is built on them.

### P1 — First-issue cycle (clean single-warp launch)

Fetch I0 @1; decode + buffer-push @2 (buffer occupant committed at end of cycle
2); the warp scheduler issues I0 @**3**. The frontend then delivers one decoded
instruction to the buffer per cycle, so back-to-back **independent** ops issue
@3, @4, @5, … (§4.2 steady-state diagram; the scheduler runs last in the
evaluate sweep and pops the buffer head).

### P2 — Issue → writeback-arbiter-consume offset

For an op issued at cycle `T`:

```
arbiter_consume(T) = T + 2 + ExecLatency
    ExecLatency = 1 (ALU, CSR reads) | 17 (TLOOKUP)
        MUL: STAGES + (ceil(32/LANES) - 1). The multiply unit is
        num_multiply_lanes wide (spec sec 4.4, default 4); a warp drains
        through its front end in ceil(32/LANES) groups, the last entering the
        STAGES-deep pipeline (groups - 1) cycles after accept. Default
        STAGES=3, LANES=4 -> ExecLatency = 3 + 7 = 10. Consecutive MULs also
        issue at most once per ceil(32/LANES) = 8 cycles (spec sec 4.3).
    DIV is DECOUPLED compute/writeback (§4.6). Its COMPUTE count k (leading-
        zero-skip early-out) = clamp(max over lanes of (msb(|dividend|) + 1),
        1, 32), divisor-independent; dividend==0 -> 1; worst case (any
        32-significant-bit dividend, e.g. INT_MIN) = 32. The divide reserves a
        worst-case writeback slot at T + (DIVIDE_LATENCY + 2) = T + 34, but
        drains its completion FIFO OPPORTUNISTICALLY into any idle writeback
        cycle. With a SINGLE warp / idle port, the opportunistic drain lands at
        the first cycle the FIFO is non-empty = T + 2 + k (the same observable
        as a variable arbiter-consume), so for those traces ExecLatency = k.
        For the WORST case k=32 there is no opportunistic window: the result is
        DUE at its reserved slot the moment it appears, draining at T + 34
        (= T + 2 + 32), i.e. ExecLatency = 32 either way.
```

Cycle positions: issue @T → operand-collect @T+1 → unit input @T+2 → execute →
arbiter consumes the result per the formula. This reproduces the spec's offset
table (§4.7) exactly:

| Unit | Spec offset (§4.7) | `2 + ExecLatency` |
|---|---|---|
| ALU / CSR (also `TMEMRD`) | 3 | 2+1 |
| Multiply | STAGES+2 = 5 | 2+3 |
| Divide (reserved slot at issue+34; opportunistic early drain) | 34 (reserved); actual = 2 + k | 2 + k (worst 34) |
| TLOOKUP | 19 | 2+17 |

Three registered forward edges (`scheduler→opcoll→unit→arbiter`); the
operand-collector occupancy contributes the remainder (§4.7, timing_discipline
row 7). `TMMA`/`TMEMLD`/`TMEMZ` present **no** entry here — they are off-arbiter
(§4.6.1, §4.7) and their completion timing is governed entirely by the tensor
orchestrator's own schedule, not this table. See Group E below. `TMEMRD` is the
one TMEM-adjacent op that *does* retire through this table, as an ordinary
ALU-path op (§4.7) — see E2.

### P3 — Scoreboard set/clear visibility (§4.7, §8)

- `set_pending(rd)` — written by the scheduler at issue `T`, committed end of
  `T`, **visible to the scheduler's eligibility scan from `T+1`**.
- `clear_pending(rd)` — written by the arbiter at `arbiter_consume(T)`, committed
  end of that cycle, **visible from the next cycle** (double-buffered scoreboard,
  cleared on *commit*, not when the unit buffer becomes valid).
- ⇒ A dependent (RAW **or** WAW) op becomes eligible at
  `clear_visible = arbiter_consume(T) + 1 = T + 3 + ExecLatency`, and (single
  warp, nothing else competing) issues that cycle.

The scoreboard tracks **RAW** (source pending) and **WAW** (destination
pending). It does **not** track WAR (§8). `x0` is never tracked (§7).

### P4 — Branch resolution / redirect (§4.2, §4.3; rows 5/12/17)

Branch/JAL/JALR issued @T sets `branch_in_flight` (visible @T+1; warp ineligible
while set). The ALU resolves the branch during its execute evaluate @**T+2** and
asserts the **combinational-backward** `RedirectRequest` read the *same cycle*
by fetch and decode.

- **Correct prediction:** ALU clears the shadow @T+2 (REGISTERED → scheduler
  observes the clear @T+3). No flush. Warp ineligible @T+1, @T+2; eligible
  @**T+3**. `branch_flushes += 0`.
- **Misprediction:** fetch applies the flush @T+2 — instruction buffer flushed,
  PC ← actual next PC, in-flight fetch register invalidated, and the shadow bit
  cleared *by fetch* (so the scheduler still sees it set through @T+2, cleared
  @T+3). Redirected fetch @T+3 → buffer @T+4 → first correct-path issue @**T+5**.
  `branch_flushes += 1`, `branch_mispredictions += 1`.

Static policy (§4.2): backward conditional = taken; forward conditional =
not-taken; `JAL` = taken to `PC+imm` (always correct); `JALR` = predicted
fall-through `PC+4` (always mispredicted).

### P5 — Memory edge accounting, `fixed` backend (§5.2–§5.3.3; rows 9/10/11/15)

> **Corrected against the simulator** by the subsystem-direct harness
> (`sim/tests/test_reference_memory_traces.cpp`). The originally-hand-derived
> table over-counted the fill region by **one cycle**; the measured table is
> below, and the correction is explained under
> [Ambiguities — resolution](#ambiguities--resolution-against-the-simulator).

For a command staged by the coalescing unit at cycle `C` (`MEM_LATENCY = 17`):

| Cycle | Event | Measured |
|---|---|---|
| `C` | coalescing stages load/store cmd into the registered cmd slot (`next_cmd_ready` ack) | `t_cmd` |
| `C+1` | cache consumes cmd. **Hit:** extract lanes into the gather buffer **and** the gather raises `current_has_result` *this same cycle*. **Load miss:** allocate primary MSHR, **submit** external read — unless the §5.3.2 read-ordering screen holds the submission (C5c). A **store** miss is not on this row at all: under no-write-allocate it allocates nothing and submits nothing (C5b), except when it chains onto an in-flight same-line fill (C4b) | `t_miss`/`t_extread` |
| `C+2` | memory interface admits the request (the single registered submit→admit wrapper) | — |
| `C+19` | cache consumes the returned line and **fill-extracts** the 32 lanes into the gather buffer; `filled_count → 32` and the gather **raises its writeback request the same cycle** (`miss→fill = MEM_LATENCY + 1`; `fill→raise = 0`) | `t_fill = t_wb` |
| `C+20` | (full pipeline only) the writeback **arbiter** consumes the gather's request → 32-lane writeback commits; scoreboard clears (visible `C+21`). This `+1` is the gather→arbiter edge, absent from the isolation harness | — |

Net coalesced-**miss** subsystem latency, cmd→gather-raises-writeback =
**`MEM_LATENCY + 2`** (= 19 at 17); the full-pipeline register writeback is one
further cycle (arbiter). Coalesced-**hit**: cmd→gather-raises = **1** cycle
(`C` stage, `C+1` consume+extract+raise — all in one cache cycle). These replace
the earlier `C+20`/`C+21` hand estimates, which were each 1 cycle high.

---

## Group A — Scoreboard conflicts

### A1 — RAW, ALU → ALU *(exact)*

```
I0: ADD x5, x1, x2     # writes x5
I1: ADD x6, x5, x3     # reads x5  (RAW)
```

`ExecLatency(ALU)=1`. I0 issue @3; `set x5` visible @4; `arbiter_consume=3+2+1=6`;
`clear x5` visible @7. I1 buffered @4 but sees x5 pending @4,@5,@6 → stalls;
issues @7 (P3).

| Cycle | Fetch | Decode→buf | Issue | Opcoll | ALU exec | Arbiter | Scoreboard |
|---|---|---|---|---|---|---|---|
| 1 | I0 | — | — | — | — | — | — |
| 2 | I1 | I0 | — | — | — | — | — |
| 3 | — | I1 | **I0** | — | — | — | set x5 (vis 4) |
| 4 | — | — | — (I1 RAW-stall) | I0 | — | — | x5 pending |
| 5 | — | — | — (stall) | — | I0 | — | x5 pending |
| 6 | — | — | — (stall) | — | — | I0 → WB; clear x5 (vis 7) | |
| 7 | — | — | **I1** | — | — | — | set x6 (vis 8) |
| 8 | — | — | — | I1 | — | — | |
| 9 | — | — | — | — | I1 | — | |
| 10 | — | — | — | — | — | I1 → WB; clear x6 | |

**Observables:** I1 issue cycle = 7; RAW stall = 3 cycles; `total_instructions_issued`
= 2 by cycle 7. Committed `CycleTraceSnapshot`: warp rests on a scoreboard/RAW
reason cycles 4–6.

### A2 — RAW, MUL → ALU *(exact)*

```
I0: MUL x5, x1, x2
I1: ADD x6, x5, x3     # RAW
```

`ExecLatency(MUL) = STAGES + (ceil(32/LANES) - 1) = 3 + 7 = 10`. I0 @3;
`arbiter_consume=3+2+10=15`; `clear x5` visible @16. I1 issues @**16**. (The
4-lane front end drains the warp over unit cycles 5-12; the last group exits
the 3-stage pipeline @14; result consumed @15.)

**Observables:** I1 issue cycle = 16; RAW stall = 12 cycles; per-unit MUL count = 1.

### A3 — RAW, DIV → ALU *(exact)*

```
I0: DIV x5, x1, x2     # x1 = INT_MIN (0x80000000), x2 = 1  -> 32 iterations
I1: ADD x6, x5, x3     # RAW
```

Divide is decoupled compute/writeback (§4.6); this trace pins `x1=INT_MIN,
x2=1` so the dividend has 32 significant bits and the divide computes its
**worst case** of 32 iterations (`msb(|INT_MIN|)=31` → `31+1=32`,
divisor-independent), `k=32`. Hand-derivation (I0 issued @3):

- accept @5 (issue @3 → opcoll @4 → unit @5); compute pushes the result to the
  completion FIFO at end of @ `3+2+32 = ... ` — concretely the result is
  committed at end of @36 and the arbiter, reading committed state, sees the
  FIFO non-empty @37.
- For `k=32` there is **no opportunistic window**: the FIFO entry's reserved
  slot is `issue + 34 = 37`, and the entry's deadline has arrived the moment it
  appears, so it is **due** @37 and drains at its reserved slot @37
  (`arbiter_consume = 3 + 2 + 32 = 37`). This is the SAME cycle the original
  fixed-latency design wrote back.
- `clear x5` visible @38. I1 issues @**38**.

With a smaller dividend the result finishes earlier and drains
**opportunistically** into the idle port, so the RAW stall shrinks
proportionally (see A4, where dividend `10` → `k=4` and the opportunistic drain
lands at issue+2+4).

**Observables:** I1 issue cycle = 38; RAW stall = 34 cycles; per-unit DIV count = 1.

### A4 — WAW, asymmetric latency *(exact)*

```
I0: DIV x5, x1, x2     # x1 = 10, x2 = 2  -> 4 iterations (variable early-out)
I1: ADD x5, x3, x4     # independent sources, same destination x5  (WAW)
```

`10/2`: `msb(|10|)=3` → `3+1=4` compute iterations (divisor-independent), `k=4`.
Hand-derivation (I0 issued @3, decoupled compute/writeback §4.6):

- accept @5; the 4-iteration compute pushes the result to the completion FIFO,
  committed at end of @8, so the arbiter sees the FIFO non-empty @9.
- The reserved slot is `issue + 34 = 37`, far away, so the entry is NOT yet due
  @9. But the writeback port is **idle** (single warp; the dependent ADD is
  WAW-stalled on x5, ECALL writes nothing), so the arbiter **opportunistically
  drains** the FIFO front @9 — the earliest cycle it is non-empty. This is
  `arbiter_consume = 3 + 2 + 4 = 9`, identical to the earlier variable-latency
  model's drain.
- `set x5` visible @4; `clear x5` visible @10. I1's sources `x3,x4` are not
  pending, **but its destination `x5` is pending** (WAW), so issue is held until
  x5 clears: I1 issues @**10** (not @4).

**Why it matters (§4.6, §8):** without the WAW guard the fast ALU `ADD` would
issue @4 and write x5 @ `arbiter_consume(4)=7`; the `DIV` then writes x5 @9 — the
two writes retire **out of program order**, corrupting x5. Even with the divide
early-out + opportunistic drain shrinking the gap, the hazard is real; the
scoreboard's destination check prevents the second writer from issuing while the
first is outstanding. (The opportunistic drain preserves the early-exit
latency: the WAW dependent wakes at the divide's ACTUAL drain @9, not at its
worst-case reserved slot @37.)

**Observables:** I1 issue cycle = 10; final architected `x5` = the `ADD`'s result
(program-order-last writer), confirming no reordering.

### A5 — WAR is not a hazard *(exact, negative control)*

```
I0: ADD x5, x1, x2     # reads x1
I1: ADD x1, x3, x4     # writes x1  (WAR vs I0's read of x1)
```

`x1` is a preloaded arg with no in-flight write, so it is **not** scoreboard-pending;
the scoreboard does not track WAR (§8). I1's sources `x3,x4` are not pending and
its destination `x1` is not pending → I1 issues @**4**, no stall.

Correctness still holds without WAR tracking: in-order issue means I0 reads `x1`
at its operand-collect (@4) before I1 writes `x1` at `arbiter_consume(4)=7`.

**Observables:** I1 issue cycle = 4; zero stall cycles; `branch_flushes`
untouched.

### A6 — Independent ops, no false stalls *(exact, negative control)*

```
I0: ADD x5, x1, x2
I1: ADD x6, x3, x4
I2: ADD x7, x1, x3
```

All independent. Issue @3, @4, @5; `arbiter_consume` @6, @7, @8 (three distinct
cycles — the scheduler's writeback bitmap sees no fixed-vs-fixed collision,
§4.7). Clears @7, @8, @9.

**Observables:** issue cycles 3,4,5; zero stalls; confirms the scoreboard does
not over-stall.

### A7 — Latency hiding via warp switching *(2W, spot)*

```
W0: DIV x5, x1, x2 ; ADD x6, x5, x3 ; ECALL        # RAW chain, stalls on the divide
W1: ADD x10,x1,x2 ; ADD x11,x10,x3 ; ... ; ECALL    # independent ALU chain (no divide)
```

While W0 is blocked (its `DIV` is outstanding and the dependent `ADD` is
RAW-stalled on x5 for up to ~34 cycles for a worst-case divide whose result
drains at its reserved slot, A3), the scheduler issues **W1's ALU ops** in the
otherwise-idle issue slots. The divide latency is *hidden* by W1 work rather
than idled (§11 Principle 4). Note: W1's ALU writebacks compete with W0's divide
for the writeback port. Because the divide reserves its slot at `issue + 34` and
does **not** preempt a fixed unit, an ALU writeback never triggers a
divide-induced stall; the divide simply waits in its completion FIFO, draining
opportunistically whenever the port has slack or at its reserved slot otherwise.

**Observables (spot):** W0.`DIV` issues @3; W1 ALU ops occupy issue slots across
the divide window; `total_cycles` is materially less than the sum of the two
warps run alone. The divide unit itself is **not** shared productively here — see
A8 for why a *second divide* would not overlap.

### A8 — Structural hazard on the non-pipelined divide unit *(2W, spot)*

```
W0: DIV x5, x1, x2     # x1 = INT_MIN, x2 = 1 -> 32 iterations; issues @3
W1: DIV x15,x1, x2     # wants the single DIVIDE unit
```

`DIVIDE` has a single non-pipelined **compute** slot. Under the decoupled model
the scheduler blocks a second DIV while the divide unit reports
**compute-busy** — a backward busy signal (`current_busy()`, now
**compute-only**: it de-asserts when the early-out emits the last quotient bit,
NOT when the buffered result is later written back) plus a small issue→accept
travel window (`kDivideTravelWindow=3`, §4.3). This trace pins `INT_MIN/1` so
W0's divide runs the full 32 compute iterations. W0's divide occupies the
compute slot from issue @3; W1's divide is therefore **structurally blocked**
until the compute slot frees (~32 iters later, independent of when W0's buffered
result drains), issuing at ≈ cycle **35** for these 32-iteration operands. The
two divides **serialize**; warp-switching cannot hide latency through a busy
non-pipelined compute slot. (Because the latency is operand-dependent, the test
asserts the serialization as a lower bound, `W1.issue - W0.issue ≥ 30`, rather
than an exact cycle. Note the compute slot frees at ~issue+32, slightly sooner
than the old model's "frees when the result is consumed at writeback" — but the
lower bound is unchanged.)

**Observables (spot):** W1.`DIV` issue ≈ 35 (operand-dependent); two divides
serialized (not overlapped); per-unit DIV count = 2 over ≈ 2×32 cycles for these
32-iteration operands.

---

## Group B — Branch redirection

> **Uniform-only baseline.** Every scenario in Group B is a *fully-converged* warp
> (all-ones active mask, no `SETRPC`/`JOIN`, no divergent branch). These remain
> exactly valid under warp divergence (§2.6): a uniform branch behaves identically
> with or without divergence support (primitive DP5). The divergent counterparts —
> mask-narrowing branches, `JOIN_SWITCH`/`JOIN_MERGE`, and the instrument-all
> overhead — live in **Group F**.

### B1 — Correctly-predicted backward branch (taken) *(exact)*

```
0x00 I0: ADDI x1, x0, 3
0x04 I1: ADDI x1, x1, -1      # loop body / branch target
0x08 I2: BNE  x1, x0, 0x04    # backward → predicted TAKEN; first iter x1=2 ≠ 0 → actually taken
```

I0 @3, I1 @4, I2(branch) @5 (T=5). Predicted taken (backward) → fetch redirects
to 0x04 speculatively. `branch_in_flight` set, visible @6. ALU resolves @T+2=7:
taken == predicted → correct, shadow cleared @7 (scheduler sees @8). **No flush.**

The warp is ineligible @6,@7 (shadow); the speculatively-fetched (and correct)
0x04 sits buffered. Warp eligible @8 → next iteration's I1 issues @**8** (= T+3).

**Observables:** `branch_flushes = 0`; `branch_mispredictions = 0`;
`branch_predictions = 1`; 2-cycle single-warp issue bubble (no other warp to
fill it); committed snapshot shows the warp resting on a branch-shadow reason
@6,@7.

### B2 — Mispredicted forward branch (taken) *(exact)*

```
I0: ADDI x1, x0, 5
I1: BEQ  x1, x1, target   # forward → predicted NOT-TAKEN; x1==x1 → actually TAKEN (mispredict)
I2: ADDI x2, x0, 1        # fall-through = wrong path
...
target: ADDI x3, x0, 9
```

I0 @3, I1(branch) @4 (T=4). Predicted not-taken → fetch keeps fetching the
fall-through (I2, …) which is buffered but blocked from issue by the shadow.
ALU resolves @T+2=6, detects mispredict, asserts redirect @6. Fetch flushes the
buffer and sets PC ← `target` @6; shadow cleared by fetch @6 (scheduler sees set
through @6, clear @7). Redirected fetch @7 → buffer @8 → first correct-path
issue @**9** (= T+5).

| Cycle | Fetch | Issue | Branch/redirect |
|---|---|---|---|
| 2 | I1 (branch) | — | — |
| 3 | I2 (fall-through, wrong) | I0 | — |
| 4 | I3 (wrong) | **I1 (branch)** | shadow set (vis 5) |
| 5 | I4 (wrong) | — (shadow) | — |
| 6 | — | — (shadow) | ALU resolve → **mispredict**; redirect; flush; PC←target |
| 7 | target | — (shadow clears, vis) | — |
| 8 | target+4 | — | buffer ← target |
| 9 | … | **target issues** | — |

**Observables:** `branch_flushes = 1`; `branch_mispredictions = 1`; first
redirected issue @9; no wrong-path instruction ever issues (the shadow blocked
them, then the flush discarded them).

### B3 — JAL, predicted-taken and correct *(exact)*

```
I0: JAL x1, target    # predicted taken to PC+imm (always correct); writes x1 = PC+4
...
target: ...
```

JAL @3 (T=3). Predicted taken → fetch goes to `target` @4 (correct). Shadow set
visible @4; JAL writes `x1` so `set x1` visible @4 too. ALU resolves @T+2=5:
direct target == predicted → correct, no flush, shadow cleared @5 (vis @6). The
return-address writeback: `arbiter_consume(3)=6`, `clear x1` visible @7. Warp
eligible @6 → `target` issues @**6** (= T+3).

**Observables:** `branch_flushes = 0`; `x1` scoreboard-pending @4–6, cleared @7;
a `target`-side instruction that reads `x1` would RAW-stall until @7.

### B4 — JALR, always mispredicted *(exact)*

```
I0: JALR x2, x1, 0    # x1 = preloaded target address; predicted fall-through PC+4 → always mispredict
```

JALR @3 (T=3). Predicted fall-through → fetch continues PC+4 (wrong). Shadow set
visible @4; writes `x2`. ALU resolves @T+2=5: actual target `x1+0 ≠ PC+4` →
**mispredict**, redirect @5, fetch flush + PC ← `x1` @5, shadow clear @6.
Redirected fetch @6 → buffer @7 → first target issue @**8** (= T+5).

**Observables:** `branch_flushes = 1`; `branch_mispredictions = 1`; redirect
target = `x1+imm`; first target issue @8. (JALR is mispredicted **every** time
by policy — a useful always-on flush probe.)

### B5 — Once-per-branch dedup across a writeback stall *(2W, spot)*

The corner from §4.2 / timing_discipline row 17: branch resolution is
combinational (not clock-enabled), so a branch held at the ALU resolve stage by
a multi-cycle **writeback stall** re-runs `evaluate()` each frozen cycle. The
once-per-branch side-effects (predictor update, shadow-bit clear, mispredict
counter, redirect assertion) are deduped via the arbiter's REGISTERED
`current_was_stalled_last_cycle()`: they fire on the *first* evaluation and are
skipped on repeat evaluations.

**Construction sketch.** Two warps arranged so that on the cycle W0's branch
resolves in the ALU, a W1 **load** gather-buffer writeback preempts a
fixed-latency unit's writeback (§4.7) — asserting the writeback stall that
freezes the whole issue/execute path (including the ALU mid-resolve) for one
cycle. The branch then re-resolves the next cycle.

**Observables (spot):** despite the freeze, `branch_flushes = 1` (not 2),
`branch_mispredictions = 1` (not 2); the redirect is applied exactly once; the
frontend flush happens on the first (non-repeat) cycle. `fixed_writeback_preempted_cycles
≥ 1`. Exact alignment requires tuning issue cycles (see D2); this scenario's
value is the invariant, not the absolute cycle.

---

## Group C — Memory timing (subsystem-direct)

These bypass fetch/decode/issue: the driver seeds an address-generation FIFO
entry (32 addresses, warp id, dest reg, op type) plus the relevant L1 residency
state, then ticks the memory subsystem. Let `C=1` be the cycle coalescing first
stages the cmd.

### C1 — Coalesced load hit *(exact)*

Driver: load FIFO entry, all 32 addresses within one resident 128-B line L;
target warp's gather buffer free.

| Cycle | Event |
|---|---|
| 1 | coalescing claims gather buffer, elects a leader, finds all 32 lanes alias one line (residual mask fully matched in one request), stages one line load cmd with lane mask `0xFFFFFFFF` (§5.2) |
| 2 | cache read **hit**: extracts all 32 lanes into the gather buffer in one write (§5.3, §5.2.1) **and** the gather raises `current_has_result` the same cycle |
| 3 | (full pipeline) arbiter consumes the gather request → 32-lane writeback commits; scoreboard clears (vis 4) |

**Observables (corrected by measurement):** the gather raises its writeback @2
(`cmd→gather-raises = 1`; the original `cmd+2` was 1 high); the arbiter commit is
@3 in the full pipeline. External reads = 0; cache hits = 1; exactly one gather
extraction; `unique_lines_histogram[0]` += 1 (one unique line).

### C2 — Coalesced load miss → fill *(exact)*

Driver: as C1 but line L **absent**.

Measured (P5, `MEM_LATENCY=17`, `C=1`): miss @2 (primary MSHR + external read
submitted); admit @3 (internal); fill-extract @20 with the gather **raising its
writeback the same cycle**; arbiter commit @21 (full pipeline); scoreboard clear
vis @22.

**Observables:** `cmd→miss = 1`; `miss→fill = MEM_LATENCY+1 = 18`;
`fill→gather-raises = 0`; external reads = 1; cache misses = 1; MSHR primary
allocated @2, freed at fill. The original hand estimate (fill @21, writeback @22)
was 1 cycle high — see [Ambiguities — resolution](#ambiguities--resolution-against-the-simulator).

### C3 — Fully scattered load → 32 line requests *(exact)*

Driver: 32 addresses spread across **32 distinct** resident lines (one lane per
line). Leader-election coalescing (§5.2) issues one line request per unique line
— here every leader election matches only its own lane, so 32 single-lane
requests drain one per cycle. Each is a hit extracting **one** gather slot one
cycle later.

- request k cmd @ `1+k` (lane k is the sole leader of its line); request k
  hit-extract @ `2+k`; last request (k=31) extract @33; `filled_count = 32` end
  of @33; writeback @**34**.

**Observables:** writeback @34 vs. @3 for the fully-coalesced hit (C1) — a
~31-cycle penalty that *is* the cost of fully scattered access (§5.2); cache
hits = 32; one gather extraction per cycle (no port contention, 1/cycle ≤ 1-port
limit); `unique_lines_histogram[31]` += 1 (32 unique lines).

A partially-coalesced load — say 32 lanes across **two** lines — drains in
exactly **2** cycles (one request per line), not 32: leader election groups all
lanes aliasing each line into a single masked request. Its writeback lands ~2
cycles after the cmd rather than ~32, and it records `unique_lines_histogram[1]`
+= 1.

### C4a — Same-line MSHR merging, load secondaries *(spot)*

Driver: two **separate** load accesses to the same **missing** line L while the
first is outstanding — e.g. warp A and warp B each issue a load whose lanes alias
L. (Note: lanes *within a single access* that alias L are grouped by leader
election into one request and thus one MSHR — they do **not** produce a secondary.
The merge path is exercised across distinct accesses, not across lanes of one
access.)

- access A's request misses L → **primary** MSHR (issues the single external read).
- access B's request misses L → scan finds matching `cache_line_addr` →
  **secondary**, chained to the primary, **no external read** (§5.3.1 same-line
  merging).
- Primary fill (~17 cyc later): install + pin L (chain non-empty), extract access
  A's lanes into its gather buffer, free primary, promote secondary to chain head.
- Next cycle: secondary drains — extract access B's lanes from the resident line
  (same path as a hit), free, clear pin.

**Observables (spot):** external reads for L = **1** (not 2); access B (secondary)
extracted exactly one cycle after access A's primary fill; chain order = allocation
= program order (§5.3.1); `pinned` set across the chain and cleared when the last
secondary retires.

### C4b — Store secondary on a load primary's chain: RAW across a miss *(spot)*

Driver: a load to line L (miss, **no** MSHR outstanding for L), then a store
whose lanes alias L, then a second load to L — the latter two arriving while the
first load's fill is still outstanding.

Under write-through + no-write-allocate a store never owns an external fetch, so
the chain can only be built load-first: **chain primaries are always loads**
(§5.3.1). The store's presence in the chain is the *mandatory* exception to
write-around (§5.3) — writing around an in-flight fill would let the fill install
a copy of the line that external memory produced *before* the store, leaving the
resident line stale.

- Load A's request misses L → **primary** MSHR (`is_store=0`), submits the single
  external read.
- Store B's request to L misses; the same-line scan (§5.3.1) finds the matching
  `cache_line_addr`, so B does **not** write around: it allocates a **secondary**
  (`is_store=1`) chained after the primary, and issues no external read.
- Load C's request to L → **secondary** (`is_store=0`), chained after B. Chain
  order = allocation order = program order (§5.3.1).
- Primary fill: the fetched line installs (one array write, every byte enable
  asserted), A's lanes extract into A's gather buffer, the set is **pinned**
  (chain non-empty — the chain pin is the only pin the design has, §5.3.1), the
  primary is freed and B is promoted to chain head.
- Next cycle: **store secondary** B drains — merges its bytes into the resident
  line and pushes the **whole line** (all byte enables asserted, §5.3.2) to the
  write buffer. If the write buffer is full the drain stalls, B stays allocated,
  and L stays pinned (§5.3.2).
- Next cycle: **load secondary** C drains — extracts from the **post-store**
  resident line, so C observes B's value (§5.4 same-line RAW-across-miss
  guarantee). C is freed, the chain empties, the pin clears.

Cycles, with `C = 1` for A's cmd and B/C staged on the two following cycles
(P5, `MEM_LATENCY = 17`): A miss + external read @2, fill/install + A's extraction
+ pin set @20, B's merge + write-buffer push @21, C's extraction (and its gather
raising the writeback) @22, pin cleared @22.

**Observables (spot):** external reads for L = **1** (A's primary; B and C
inherit it — a store contributes no external read on this path); load C returns
post-store data; chain order = load→store→load (program order); `pinned` set at
the primary's install and cleared when the last secondary retires; the store
produces no gather-buffer use, no writeback and no scoreboard clear.

**Insertion-order corollary (§5.4, "Not guaranteed").** B's write-buffer entry is
inserted at its *drain* cycle (@21), not at its cache cycle (@3), so a younger
store to a **different** line — which inserts immediately whether it hits or
writes around — reaches external memory ahead of it. Cross-line store→store order is not
preserved; same-line order is (a same-line successor either hits the installed
line or chains behind B).

### C5 — Store hit, write-through *(exact cmd path; spot completion)*

Driver: store hitting a resident line L.

| Cycle | Event |
|---|---|
| 1 | coalescing stages store cmd (§5.2; stores are sequenced in place, no gather buffer) |
| 2 | cache store **hit**: the lane→line compose lands in the data array under its byte enables (§5.3 *Write hit*) **and** the full line — every byte enable asserted (§5.3.2) — is staged into the write buffer; the push latches at the cycle boundary (registered FIFO, not fall-through) |
| 3 | the entry is committed and submittable: the cache stages a write request into the memory interface's registered write-request slot, gated on the COMBINATIONAL-backward `next_request_stall()` (hardwired clear on the `fixed` backend, §5.6) |
| 4 | memory interface admits the write |
| ~ | the **write completion** returns on the separate write-completion channel and is drained unconditionally, ≤ 1/cycle (§5.3.3), carrying **no cache-side accounting** — it retires the write from the backend's outstanding set, which is what kernel completion waits on (§5.6.1). Timing per backend — flagged |

**Observables:** the store produces **no register writeback and no scoreboard
clear** (§5.2, §8); write-buffer occupancy 1 then drains; **nothing is pinned** —
under write-through + no-write-allocate a queued write-through pins nothing
(§5.3.1 *Line pinning*), and the §5.4 store→load ordering a residency lock would
have bought is provided at the external port instead (C5c). The fixed-backend
write-completion latency is not pinned by the spec — flagged.

### C5b — Store miss, write-around: the compose-only pass *(exact cmd path)*

Driver: store whose line L is **absent** from L1, with **no** MSHR outstanding
for L. This is the design's dominant store form (§5.6.1), and the path the
retired write-allocate policy did not have.

| Cycle | Event |
|---|---|
| 1 | coalescing stages store cmd — a leader-elected line request carrying its lane mask, exactly as for a store hit (§5.2) |
| 2 | cache store **miss**; the same-line MSHR scan (§5.3.1) finds no match → **write-around**. The request occupies the lane↔line network for its own phased charge (§5.3 — one beat here at the one-beat pin) as a **compose-only pass**: the per-byte lane merge still resolves, but the array write is suppressed because the line is not resident (§5.3.1 *RTL note*). One **masked** write-buffer entry is staged — line address + the named bytes + their byte enables, the rest of the enables clear (§5.3.2) — latching at the cycle boundary. **No MSHR, no external read, no tag install, no pin** (§5.3) |
| 3 | entry committed and submittable; cache stages the write request (gated on `next_request_stall`, as C5) |
| 4 | memory interface admits the masked write; its bytes reach memory under the port's per-beat byte enables (§5.6.1) |

The compose-only pass costs a store hit's occupancy **exactly**: §5.3's beat
sequencer has no population-dependent early exit and no residency term, so the
same lane group costs the same whether or not the line is resident — the single
cycle above at the degenerate one-beat pin, and the phased charge
`N = Σ_p max(1, quarters touched by phase p)` ∈ [4, 16] at the shipped banked
default (4 for the unit-stride store this trace uses). Write-around is a
*policy* saving on allocation and external reads, not a cycle saving on the
line port.

**Observables:** external **reads = 0** and MSHRs allocated = **0** — the store
touches neither gate that could stall it on cache state: `MSHR_FULL` is
unreachable (it consumes no MSHR) and `LINE_PINNED` is unreachable (it installs
no tag), so it is admitted on write-buffer depth and lane↔line availability alone
(§5.3.1 *Allocation*). `WRITE_BUFFER_FULL` backpressure and the coalescer retry
path are identical to a store hit's (§5.3). L1 residency for L is **unchanged**:
a subsequent load to L misses and fetches. The write-buffer entry's byte enables
are a strict subset of the line rather than all 128 — the one externally visible
difference from C5's entry.

> **Flagged (counter attribution).** The spec does not say whether a
> written-around store increments the cache **miss** counter. It is a miss by the
> tag lookup's verdict, but it allocates nothing and fetches nothing, so a
> counter defined as "misses that generate external read traffic" would exclude
> it. §5.3 calls the path a "write miss" and Appendix B.2 contracts "cache
> hit/miss and external-memory traffic counters" without splitting them. This
> reference takes the tag-verdict reading (`cache_misses += 1`,
> `external_reads += 0`) and flags it; a simulator divergence here is a counter
> definition to settle, not a timing finding.

### C5c — Store miss then same-line load: the read-ordering screen *(exact, two flagged hops)*

Driver: the write-around store of C5b to line L, followed by a load whose lanes
alias L, arriving while the store's write-buffer entry is still resident. This is
the store→load ordering scenario in its post-write-allocate form: with nothing
allocated, nothing installed and nothing pinned, the ordering is carried entirely
by §5.3.2's **read-ordering screen** plus the external port's same-address rule
(§5.4, §5.6.1).

Store cmd staged at `C = 1` (C5b); the load is a separate FIFO entry, so the
coalescer stages its cmd at 2 (one line request per cycle, §5.2) and the cache
consumes it at 3.

| Cycle | Event |
|---|---|
| 1 | store cmd staged |
| 2 | store **miss** → write-around; masked write-buffer entry staged (C5b). Load cmd staged |
| 3 | write-buffer entry **committed** (occupancy 1) and its drain staged into the interface's write slot. The load's cmd is consumed: L is absent (the write-around installed nothing) → **load miss**, primary MSHR allocated. Its external read's line address matches the resident write-buffer entry → **ineligible this cycle** (§5.3.2). The screen's scan *includes* an entry whose drain was already staged this cycle, so the hold fires even though the write is leaving; `read_screen_hold_cycles += 1` |
| 4 | write admitted by the memory interface. The write buffer's committed occupancy is now empty, so the read is eligible: the cache stages the external read |
| 5 | memory interface admits the read — a whole cycle behind the write, which is precisely what §5.4's invariant asks for |
| 22 | fill-extract (`extread + 18`, P5) and the gather raises its writeback the same cycle |
| 23 | (full pipeline) arbiter commits the 32-lane writeback; scoreboard clear visible @24 |

**The screen costs exactly one cycle here.** The same load with no matching write
in the buffer would submit its read @3 and fill @21 (P5 verbatim); the screen
pushes both out by 1. The cost is bounded by the number of matching entries ahead
of it in FIFO order, not by memory latency — the screen waits on *drain*
(submission), never on completion.

**Why the screen cannot be beaten by a same-cycle race.** The cache accepts one
command per cycle (§5.3.3), so an earlier same-line store's cache cycle is always
strictly before the later load's. Its write-buffer push therefore latches at a
boundary the load's miss evaluation has already passed, and the screen — which
reads *committed* occupancy — can never look at an empty buffer that is about to
contain the store. No additional interlock is needed to close that window.

**The screen's window is exactly complementary to the port's guarantee.** An
entry is visible to the screen from the cycle its push commits (here 3) through
the cycle its drain is staged **inclusive** — §5.3.2 says the scan includes an
entry whose drain was already staged this cycle. And an entry leaves the buffer
*by being staged into the write slot*, i.e. by being presented to the port. So a
read that the screen lets through is, by construction, a read whose same-line
predecessors have all already been presented, which is precisely §5.4's
invariant; past that point ordering is the port's job (§5.6.1). The two
mechanisms tile the whole window with no hole and no overlap — which is why the
design needs neither a residency lock nor a write-completion wait to close
store→load.

> **Flagged (shape sensitivity, not a cycle).** With a single store and a
> single-entry drain, that window is **one cycle wide**, so whether this minimal
> shape exercises the screen at all depends on a hop the spec does not pin: the
> coalescer's *entry-to-entry turnaround*. §5.2 says the unit pulls the next FIFO
> entry once the residual mask empties, and this document's C1/C3 convention has
> the pull, the gather-buffer claim and the first line request land in one cycle —
> extending that across entries gives the load cmd @2 and the miss @3, on the
> screen's one live cycle, as tabled above. A one-cycle-slower turnaround puts the
> miss at 4, by which time the entry has been staged out, and the screen **does
> not fire**: `read_screen_hold_cycles == 0` and the read submits at 4
> unencumbered. Note what does *not* change under either reading — the write is
> still presented to the port strictly before the read (that is the
> complementary-window argument above), so §5.4's guarantee holds either way.
> Only the counter and the +1 cycle move. A measured
> `read_screen_hold_cycles == 0` on this shape
> is therefore evidence about the turnaround hop, not about the screen; widening
> the window (a `next_request_stall` backpressure arm, unavailable on the `fixed`
> backend) is what would test the screen independently of it.

**Observables (robust to both flags):** external reads = 1, external writes = 1,
with the **write admitted first**; MSHRs allocated = 1 (the load's primary only —
the store allocated none, so this is *not* a chain and nothing is pinned); the
load's returned value reflects the store (§5.4 same-address store→load, closed by
submission order plus §5.6.1's same-port ordering rather than by residency).

**Observables (conditional on the turnaround reading taken above):**
`read_screen_hold_cycles == 1` and the load's writeback lands 1 cycle later than
the unscreened C2 shape. Under the slower-turnaround reading both become 0 while
every observable in the previous paragraph is unchanged — which is what makes the
first list the contracted one.

> **Flagged (sub-cycle).** The spec does not say whether the screen defers only
> the *read submission* or the whole miss command. §5.3.2 words it as an external
> **read submission** being "ineligible that cycle", and §5.3.3 classes it as a
> combinational-backward qualification of a forward edge "with no extra cycle when
> it does not fire" — which reads as gating the staging of the read request, not
> the command. This reference therefore fixes the choice that the **MSHR is
> allocated on the miss cycle (3) and only its external read slips to 4**. The
> alternative reading — the command is refused and re-staged by the coalescer,
> allocating at 4 — produces the identical read/fill cycles for this scenario but
> differs observably in two places: MSHR occupancy over cycle 3, and what a
> *second* same-line access presented at cycle 4 finds (a merge target under the
> chosen reading, no MSHR at all under the alternative). A divergence at those two
> observables is a finding to triage against this flag, not automatically a
> reference error.

### C6 — MSHR exhaustion stall *(spot)*

Driver: scattered load whose lanes address **> 4** distinct missing lines (4
MSHRs), one lane per line so each leader election produces a single-lane request.

- lines 0–3 allocate the 4 primaries (misses @2,@3,@4,@5; each issues a read).
- line 4's miss @6 finds no free MSHR → **`MSHR_FULL`** stall (§5.3.1);
  coalescing holds until a fill frees a slot.
- The first read (lane 0) admitted @3, response @20, fill @21, MSHR freed in
  `next_` @21 → **reusable @22** (registered MSHR file, §5.3.1 — no same-cycle
  free→reuse). lane 4 allocates ≈ @22.

**Observables (spot):** stall reason `MSHR_FULL` for ≈ cycles 6–21; the 5th
request waits until the first fill (~16 cycles); per-cycle stall counter
attributes the bubble to MSHR exhaustion, not the frontend.

### C7 — Gather-port contention, FILL > HIT *(spot, optional)*

When a fill (FILL) and a hit-path extraction (HIT) target the single gather
line-extraction port on the same cycle, FILL wins and HIT retries the next cycle
(§5.2.1, §5.3.1 *Port model*, priority FILL > secondary > HIT).

**Observables (spot):** on a constructed collision, the hit path stalls exactly
1 cycle; `fill_conflict_retry_cycles` (or the port-contention counter) ≥ 1.
Deterministic construction in isolation requires landing a fill on the exact
cycle a serialized hit wants the port — flagged as hard to reproduce by hand.

---

## Group D — Memory through the full pipe

### D1 — Load-use: scoreboard clears via gather writeback *(exact, soft edges flagged)*

```
I0: LW  x5, 0(x1)     # x1 preloaded base; all 32 lanes in one resident line (coalesced hit)
I1: ADD x6, x5, x3    # RAW load-use on x5
```

LW issues @3; `set x5` visible @4. The load is **variable-latency** — its
scoreboard clear is driven by the gather-buffer writeback (§5.2.1, §8), **not**
by a fixed P2 offset. Chain (stated edges; addr-gen→FIFO→coalescing edges
flagged):

| Phase | Cycle | Note |
|---|---|---|
| issue | 3 | set x5 pending |
| operand-collect | 4 | reads base register |
| LDST addr-gen | 5–8 | `ceil(32/8)=4` cycles (§4.3, §5.1) |
| addr-gen FIFO entry visible | 9 | decoupling FIFO (§5.1) |
| coalescing cmd (= P5 `C=9`) | 9 | claim gather, coalesced cmd |
| cache hit extract | 10 | all 32 lanes (C1 shape) |
| gather writeback | 11 | arbiter commits; clear x5 visible @12 |
| dependent I1 issues | **12** | RAW released |

**Observables:** I1 issue cycle ≈ 12; the load's scoreboard clear is tied to the
gather writeback (a *miss* would push this out by ~17, demonstrating the variable
latency); committed snapshot shows the warp resting on a load-use RAW reason
through the load window. The addr-gen→FIFO→coalescing handoff carries ±1 edge
ambiguities (flagged) — the *invariant* (clear via gather, dependent stalls until
then) is exact.

### D2 — Load preempts fixed-latency writeback: writeback stall *(2W, spot)*

Construct W0 and W1 so a load gather-buffer writeback and a fixed-latency unit's
`arbiter_consume` fall on the **same cycle**. Per §4.7 (timing_discipline row
16): the variable load wins the port; the fixed unit is **preempted**; the
arbiter asserts the combinational-backward **writeback stall**, which freezes the
five units, the operand collector, and the scheduler for one cycle (skip the
register flip; the scheduler early-returns and freezes its bitmap/countdowns/RR
pointer). The next cycle re-evaluates identically and the now-uncontested fixed
unit writes back.

**Construction sketch.** Choose issue cycles so that, for some load issued at
`Tload` (writeback at `Tload + load_latency`) and some fixed op issued at `Tfix`,
`arbiter_consume(Tfix) == ` the load's gather writeback cycle. The load latency
is variable (gather), so align using a coalesced **hit** (predictable ~cmd+2 from
its FIFO arrival) against, e.g., an ALU op (`arbiter_consume = Tfix+3`).

**Observables (spot):** `fixed_writeback_preempted_cycles ≥ 1`; `total_cycles`
is exactly 1 greater than the same workload with the collision removed; on the
stall cycle the scheduler issues nothing and `total_instructions_issued` does not
advance; the preempted fixed result writes back the following cycle. A load
preempting a **due divide** (a divide whose reserved slot is this cycle) is the
other case that increments `fixed_writeback_preempted_cycles` and is the ONLY
other writeback-stall source — a divide finishing alongside a fixed retire no
longer preempts (it buffers in its completion FIFO instead).

---

## Group E — Tensor orchestrator

Derived from §4.6.1 (the operand staging buffer, the pinned timing constants,
and the `TMEMLD`/`TMEMZ` ordering rule), §2.2/§2.2.1
(`TMMA`/`TMEMRD`/`TMEMZ` semantics), §2.5/§4.3/§8
(`TWAIT`/`TMEMRD` counter gates, the double-buffered scoreboard's decrement
visibility), and §5.7 (the SMEM-streamer ownership handshake). Config:
`tensor_array_dim = 16`, `tensor_fifo_depth = 16` (an explicit override of the 128 default, chosen so the traces exercise the occupancy gate; `tensor_array_dim` is the default, §3),
single warp unless noted.

**Clean-room note.** These six scenarios were derived from the spec sections
above alone, without reading `tensor_unit.cpp`. Two sub-cycle links in the
chain are not pinned to the cycle by spec prose alone and are flagged before
being fixed to a choice (see the callouts inline and
[Ambiguities — resolution](#ambiguities--resolution-against-the-simulator)):

- **Flag E-a — request visibility.** Whether the tensor orchestrator's own
  FIFO-accept cycle is also the earliest cycle its internal SMEM-request /
  fill-scheduling logic can observe that entry (an intra-unit question the
  cross-*stage* discipline of §11 doesn't by itself pin).
- **Flag E-b — accept → grant → fill-decision hop count.** §5.7 pins the
  *width* of the streamer's ownership window ("one acquire cycle, one decide
  cycle and 4 read cycles for a cold single tile") but not its absolute
  placement: whether the counted acquire cycle is the cycle the grant is
  *staged* (one registered hop from the request condition to the fill decision)
  or the cycle it is first *committed* (two hops). Either reading alone shifts
  every absolute number in E1/E5/E6 by one cycle.

**The two flags are not independently observable.** Each shifts the chain by
one cycle, and they shift it in *opposite* directions: a late request (E-a
reading 2) combined with a one-hop grant→fetch (E-b reading 1) lands on the
same cycle as the same-pass / two-hop pair chosen here. What E1's completion
cycle pins is therefore only their **sum** — `FIFO accept → first bank-row
fetch = 2 registered hops` — plus the separately-derived `last fetch →
weight-stream start = 1`. A trace that matches E1 exactly still says nothing
about which of those two cycles belongs to FIFO visibility and which to the
grant register.

Both are fixed to the same-pass / two-hop reading below and cross-checked
against the simulator via `sim/tests/test_reference_traces.cpp` (Group E,
`[reftrace][tensor]`) — see the resolution note.

**Post-staging-buffer re-derivation (honesty note).** E1, E5's concrete
instantiation, and E6 were originally derived against a §4.6.1 in which the
array streamed **directly** from the scratchpad and "streams start the cycle
after the grant commits"; that sentence no longer exists in the spec. They
were re-derived against the current §4.6.1 operand staging buffer and §5.7
fill-window ownership contract. Unlike the original pass, this re-derivation
was **not blind** — the corresponding test assertions already existed — so it
is weaker evidence than a first-derivation match, and the resolution note
records it as such. Everything the flags above admit is still stated as a
choice, not as a measurement.

### E1 — Single TMMA from idle: fill, weight/activation, completion identity *(exact, two flagged hops)*

Let `S` be the cycle the weight stream begins (idle array — no scheduled
entry ahead of it). §4.6.1's pinned formulas (`a_start = S+1`,
`array_dim = 16`, in-array latency
`L = array_input_stage_depth + 2·array_dim + mac_pipeline_depth = 36`,
accumulate read-modify-write depth `R = tmem_rmw_pipeline_depth = 3`):

```
weight stream:      S    .. S+15    (16 cycles, one row/cycle)
activation stream:   S+1 .. S+16    (16 cycles, one row/cycle; a_start = S+1)
output rows exit:   S+37 .. S+52    (each presents its accumulate READ addr)
accumulated writes: S+40 .. S+55    (R = 3 cycles behind the exit)
completion (last output row, i=15): (S+1+15) + 36 + 3 = S + 55
```

Setting `S = 0` reproduces the spec's own worked idle-array example verbatim
(weight 0–15, activation 1–16, completion 55) — a sanity check that this is
just §4.6.1's identity restated symbolically, independent of how `S` itself
is reached upstream (that's E-follow-on below).

**Re-derivation note (2026-07-30, first pass).** This scenario previously read
`completion = S + 33` from the older §4.6.1, which zeroed the horizontal
traversal (a broadcast array) and carried no MAC pipeline. Both terms are now
RTL-measured facts rather than modelling choices, so `L` moved 17 → 35. The
change is a **pure additive shift on the completion cycle**: every hop of the
concrete instantiation below, and every relative identity in E2/E3, is
untouched. Per this document's clean-room discipline, that makes this a
re-derivation against a changed spec, not independent evidence for the new
constant — the constant's evidence is the RTL fit, cited in §4.6.1.

**Re-derivation note (2026-07-30, second pass).** The same treatment, one
constant later. §4.6.1 now states the completion rule uniformly — *completion
fires the cycle the op's final TMEM write is **presented*** — and `TMMA`'s
writeback is a **read-modify-write** (it is `+=`), so a row exiting the array
is not yet a row written: its old value is read on the exit cycle and the sum
is presented `R = tmem_rmw_pipeline_depth = 3` cycles later, against the
row-parity TMEM slices of §7.1. Completion therefore moved `S + 51` →
`S + 54`, and the concrete instantiation's absolute completion `62` → **65**.
This is again a **pure additive shift**: no hop of the chain below moves,
`S` is unchanged, the steady-state cadence stays 16 (E2 is untouched
numerically — a rigid feed-forward shift moves both completions equally), and
E3's `C`-relative identity is untouched. And again it is a **re-derivation
against a changed spec, not independent evidence**: the constant's evidence is
the RTL accumulate datapath's stage count, cited in §4.6.1. `TMEMLD`/`TMEMZ`
are unaffected (they overwrite, so they carry no RMW), which is why E3 needs
no note of its own.

**Re-derivation note (2026-08-01, third pass).** Two more terms, from the same
source as the last two — the RTL timing campaign, cited in §4.6.1. (i) `L`
gained `array_input_stage_depth = 1`, the register stage each operand beat bus
takes at the array's edge, moving completion `S + 54` → `S + 55`; that is again
a **pure additive shift**, leaving the cadence, the beat runs and every
`C`-relative identity below untouched. (ii) §4.6.1 now splits the fill into a
DECIDE cycle and the reads that follow it, which moves every fill read (and
hence residency, and hence a residency-bound start) one cycle later while
leaving admission timing alone — so the concrete chain below gains one cycle at
the fill and its absolute completion goes `65` → **67**. As with the earlier
passes, this is a **re-derivation against a changed spec, not independent
evidence** for either constant.

**Concrete instantiation (ties `S` to a full-pipeline issue cycle).** Eight
hops, each tied to a spec sentence; the two the prose does not pin are
flagged.

1. **Issue (P1).** Clean single-warp launch: `TMMA` issues at scheduler cycle
   `T = 3`.
2. **Accept (§4.4, P2).** `TMMA` completes operand collection in the same
   1 cycle as any other op (no third GPRF port, no extra opcoll cycle), so by
   P2's generic `issue → opcoll → unit-input` offset the orchestrator accepts
   it into the FIFO at `A = T + 2 = 5`.
3. **Request (§5.7).** The streamer "requests the grant only when it has a
   fill to run (or a `TMEMLD` burst to issue)" and, before asserting it,
   "reads the `SharedMemoryUnit`'s **committed** stream-port-busy state
   (`current_stream_port_busy()`)". From an idle SM that predicate is
   trivially false, so the request condition is first true the same cycle the
   op is accepted: `X = A = 5`. **FLAGGED (E-a)** — this equates the
   FIFO-accept cycle with the earliest cycle the orchestrator's own fill logic
   can see the entry, an intra-unit sequencing detail §11's cross-*stage*
   discipline doesn't separately pin.
4. **Grant (§5.7).** A REGISTERED grant (`Reg<bool>`, "one cycle to acquire,
   one cycle to release"): staged during `X`, committed (readable) at
   `X + 1 = 6`. §5.7's COMBINATIONAL backward acquire wire
   (`next_smem_acquire`) closes the one-cycle acquisition race during the
   evaluate of `X` itself and costs no cycle.
5. **Fill decision (§4.6.1, decide/act split).** "Deciding that a fill starts
   ... is a wide decision cone. *Acting* on it drives the scratchpad address
   port. The two are split by a register." The decision needs the grant, so it
   lands at `7`. **FLAGGED (E-b)** — §5.7's "one acquire cycle plus the fill's
   own cycles" pins the window's width but not whether the counted acquire
   cycle is `X` (decision at `6`) or `X+1` (decision at `7`); this reference
   takes the two-hop reading, the same hop count the pre-buffer revision of
   this scenario used for grant → stream start.
6. **Fill reads (§4.6.1, operand staging buffer).** The array is *not* fed from
   the scratchpad: the streamer fills the buffer with "aligned bank-row reads"
   of `shared_mem_banks × 4` bytes — this trace is derived at
   `shared_mem_banks = 32` (the shipped RTL geometry; the architectural
   default is 16), so 128 B rows and a 256 B tile at
   `256 / (shared_mem_banks × 4)` = **2** reads per operand — and "A and B are
   fetched on **separate cycles**, never concurrently". Every fill fetches
   both tiles, giving a **4-cycle fill** at this geometry (8 at the 16-bank
   default), presented "on consecutive cycles from the cycle after its
   decision": reads at `8, 9, 10, 11`.
7. **Stream start — the start gate (§4.6.1).** "A `TMMA`'s weight stream may
   only **begin** once **both** of its operands are fully resident in the
   buffer", and §4.6.1's lookahead identity places that at
   `S = F + 1 + max(fill_reads, readout_depth)` for a fill decided at `F` —
   `7 + 1 + max(4, 3) = 12`. The read-out depth does not bind at this geometry
   (the clamp is inactive), so this is just "one cycle past the last read":
   the last read retires at the end of cycle 11, so full residency is committed
   state from 12 (§11 Principle 7's registered read). (A forwarding path letting
   the array consume a row on the cycle its read retires would give `S = 11`;
   §4.6.1 offers none, and its framing of the fill as a *start gate* rather than
   a mid-stream stall reads as a residency test, not a bypass.)
8. **Array and completion (§4.6.1, pinned).** Unchanged by the buffer — the
   symbolic identity above applies from `S`.

```
T = 3        TMMA scheduler-issue (P1)
A = 5        orchestrator FIFO accept (P2)
X = 5        SMEM grant requested (fill pending, read ports free)  [FLAG E-a]
6            grant committed
7            staging fill DECIDED (slot claimed, no scratchpad read) [FLAG E-b]
8  .. 11     staging fill reads: 4 aligned bank rows (B: 2, then A: 2)
S = 12       weight-stream start (both operands resident)
12 .. 27     weight stream
13 .. 28     activation stream (a_start = S+1)
49 .. 64     output rows exit the array; accumulate READ addresses presented
52 .. 67     accumulated WRITEs presented (R = 3 behind)
67           completion: S + 55
```

So `S = T + 9` and completion `= T + 64 = 67`. The staging buffer costs this
scenario the fill's **decide cycle plus its 4 reads** against the pre-buffer
chain (`S = T + 4`); no other term in the identity moves.
The completion cycle pins the composite `accept → fill decision = 2`,
`decision → first read = 1` and `last read → S = 1`, not the internal split
flags E-a and E-b argue over (§ Group E preamble).

*Corollary (not an observable of this program).* The fill length is a
constant of the geometry, so this offset does not vary with the operand bases:
a second `TMMA` sharing the first's activation base costs the same 4 reads
(§4.6.1), and its start is governed by E2's back-to-back weight-stream cadence
rather than by its own fill.

**Observable:** the `TMMA`'s completion cycle — the cycle `tensor_mma_count`
increments — is **67** for `{TMMA_LO; TWAIT; ECALL}` issued from a clean
single-warp launch.

### E2 — Back-to-back TMMA pair: steady-state +16 *(exact, relative)*

Weight streams of consecutive `TMMA`s run back-to-back (bubble-free
double-buffering, §4.6.1), so the second tile's weight-stream start is
`S₂ = S₁ + array_dim = S₁ + 16` regardless of `S₁`'s absolute value (i.e.
independent of the E1 accept/grant chain above):

```
S₂ = S₁ + 16
completion₂ = S₂ + 55 = (S₁ + 55) + 16 = completion₁ + 16
```

This identity is **invariant to the completion constant**, and deliberately
so: `L` (including its input-stage term) and the accumulate-RMW depth `R` are
rigid feed-forward shifts that move both completions by the same amount, so
the re-derivations (`S+33` → `S+51` → `S+54` → `S+55`) change nothing here.
The `+55` above is written out only to keep the arithmetic legible. Nor does
the fill's decide/act split reach it: the second tile's start is bound by the
**cadence**, not by residency, and admission timing did not move.

**Observable:** the second `TMMA`'s completion is exactly 16 cycles after the
first's. Already validated by `test_tensor_orchestrator.cpp`'s "two warps'
TMMAs complete in issue (arrival) order, 16 cycles apart in steady state" —
not re-added here.

### E3 — TMEMZ immediately after a TMMA: the move completion identity *(exact, relative)*

§4.6.1 states both halves directly: a `TMEMZ` following a `TMMA` completing at
cycle `C` "may land **on** the cycle the prior op's completion fires", and a
move's "own timing is `start + 2`". No dependence on how `C` was reached.

```
TMMA completes @C  =>  TMEMZ executes @C, completes @C+2
```

**Re-derivation note (2026-08-01).** This read `C+1` until §4.6.1 stated the
move write path physically: the TMEM overwrite port is depth 1, so a write
present at `S+1` would have to be driven at `S` — and at `S` a `TMEMLD`'s burst
data does not yet exist (the scratchpad's registered return delivers it at
`S+1`). The completion is `start + 2` for both move classes uniformly. Again a
re-derivation against a changed spec, not independent evidence.

**The move's OTHER offset, and why it does not appear above.** §4.6.1 gives a
move two distinct offsets: the `S+2` completion used here, and an `S+1` **chain
point** — the bound the op *behind* the move reads. This scenario is a move
behind a **`TMMA`**, and a `TMMA`'s chain point *is* its completion, so the
split does not reach the derivation above. It reaches the *next* scenario shape:

```
TMEMZ executes @S  =>  successor's order bound = S+1,  TMEMZ completes @S+2
```

so a run of consecutive moves executes on consecutive cycles and completes on
consecutive cycles, rather than every other cycle. (A `TMEMLD` successor
additionally waits on the §5.7 read-port grant, which is often the binding
constraint instead.)

**Observable:** `TMEMZ`'s completion is exactly 2 cycles after the preceding
`TMMA`'s. Already validated by `test_tensor_orchestrator.cpp`'s "TMEMZ
immediately after a TMMA completes exactly 2 cycles after the TMMA" — not
re-added here. The consecutive-move corollary is observable in a boundary
capture over a `TMEMZ` run (`GPU_SIM_TENSOR_BOUNDARY_TRACE`), where successive
`COMPLETION`/`TMEM_OVW` records land on adjacent cycles.

### E4 — TMEMRD: counter-ungated, ordinary ALU offset-3 *(exact)*

`TMEMRD` executes on the `ALU` as an ordinary fixed-latency op — 1-cycle
`ExecLatency`, offset 3 from P2's table, identical to any other ALU op
(§4.7) — and it carries **no counter-driven issue gate** (§4.3): the per-warp
outstanding-tensor counter gates `TWAIT` and nothing else. Ordering a
`TMEMRD` against the issuing warp's own queued TMEM writes is software's
`TWAIT` discipline; a read of a row one of those writes still targets is
UNPREDICTABLE (§7.1), which is a *data* contract with no timing content.
There are therefore two derivations, and both are pinned by spec text alone.

**Re-derivation note (2026-07-30).** §4.3 now gives `TMEMRD` one **structural**
issue gate that did not exist when this scenario was written: TMEM is banked
into two row-parity slices and the `TMMA` accumulate read-modify-write owns one
parity's read port per drain cycle, so a `TMEMRD` whose row parity would
collide at its execute cycle (issue + 2) is held out of issue for that cycle
(§4.3, §7.1). **Both derivations below are numerically unchanged**, and the
reason is checkable from E1's chain rather than assumed: with `T = 3` the
`TMMA`'s accumulate-read window is `[S+37, S+52] = [49, 64]`, while (a)'s
`TMEMRD` executes at cycle 8 and (b)'s executes past the completion entirely —
neither is inside any accumulate window, so the gate is inert in both and the
issue cycles stand as derived. Nothing about the gate is *evidenced* by this
scenario; a program that does exercise it is a separate observable
(`tmemrd_parity_gate_cycles`), not derived here.

**(a) No counter gate — the read issues in program order.** With nothing else in the
warp's way, a `TMEMRD` following a `TMMA` issues on the next scheduler cycle
(P1's back-to-back independent-issue spacing of 1), *regardless* of the
`TMMA`'s outstanding count:

```
scheduler_issue(TMMA)   = T          (= 3 on a clean single-warp launch, P1)
scheduler_issue(TMEMRD) = T + 1
unit-input (P2)         = T + 3
arbiter-consume         = T + 4      (ALU ExecLatency = 1)
```

For this to be a *legal* program the `TMEMRD` must name a row disjoint from
the 16 rows the `TMMA` sweeps (§7.1) — e.g. `TMMA` at row 5 (rows 5–20) and
`TMEMRD` at row 40. That disjointness is what makes the trace observable
without the simulator's hazard checker aborting the run.

**(b) With the software drain — `TWAIT` supplies the ordering.** The
contract-conformant readback is `{TMMA; TWAIT; TMEMRD}`. `TWAIT` releases at
`C + 1` per E5 (`C` = the last outstanding op's completion; the
orchestrator's backward decrement writes the counter's `next_` state at `C`
and the double-buffered scoreboard makes it visible at `C+1`, §4.6.1/§8) and
is issue-consumed that same cycle, so the `TMEMRD` behind it issues the
following cycle:

```
scheduler_issue(TWAIT)  = C + 1
scheduler_issue(TMEMRD) = C + 2
unit-input (P2)         = C + 4
arbiter-consume         = C + 5
```

**Observable:** (a) for `{TMMA_LO row 5; TMEMRD row 40; ECALL}` the
`TMEMRD`'s stamped `issue_cycle` is `TMMA_issue + 3` — it does *not* wait
for the completion, which is the whole content of the gate's deletion; (b)
for `{TMMA_LO row 5; TWAIT; TMEMRD row 5; ECALL}` the stamped `issue_cycle`
is `completion + 4`. In both, `commit_cycle - issue_cycle == 1` and
`source_unit == ALU` — the "ordinary ALU op" claim, independent of any
ordering mechanism.

### E5 — TWAIT: consumed at issue the first cycle the counter reads 0 *(exact)*

`TWAIT` carries the counter's *only* eligibility rule (§2.5: "`TWAIT imm` is
ineligible while the counter is `> imm`"; `imm = 0` is the full drain — E4(b)
reuses this release cycle), and it is issue-consumed (§4.3/§4.9
gate, like `BARRIER`) rather than dispatched — no operand collection, no
execution unit, no writeback slot. Given the last outstanding op completes
at `C`:

```
scheduler_issue(TWAIT) = C + 1     (issues the same cycle it becomes eligible)
```

The next (independent, already-buffered) instruction can then issue the
following cycle, `C + 2`; its own unit-accept (2-operand ALU op, P2) is
`C + 2 + 2 = C + 4`.

**Concrete instantiation** (`{TMMA_LO; TWAIT; ADDI; ECALL}`, single warp,
clean launch): `C = 67` (E1, unperturbed — `TWAIT`/`ADDI` neither touch SMEM
nor enter the tensor FIFO, so they perturb neither the preceding `TMMA`'s
staging fill nor its array schedule). The `ADDI`'s stamped
`issue_cycle = 71 = C+4`.

**Observable:** the first independent instruction after `TWAIT` has stamped
`issue_cycle == completion + 4`. (Directly corroborates the dedicated tensor
suite's `twait_release_cycle == completion + 1` convention — E5 just carries
that one cycle further through an ordinary dependent ALU op to get an
arbiter-observable number.)

### E6 — SMEM ownership: grant, the fill window, and release-before-the-stream *(exact, one flagged hop)*

Three separate claims, all from §5.7/§4.6.1:

1. **Grant.** "The streamer requests ownership and waits for any in-flight
   `SharedMemoryUnit` access **that occupies the read ports** to finish
   draining — it reads the `SharedMemoryUnit`'s **committed**
   stream-port-busy state (`current_stream_port_busy()`)... before asserting
   the grant" — a REGISTERED `Reg<bool>`, "one cycle to acquire, one cycle to
   release". Given the request condition (a staging fill or `TMEMLD` burst
   pending AND committed stream-port-busy false) first true at cycle `X`:
   grant committed (readable) at `X+1`. No `SHLD` can pop underneath the
   handoff on cycle `X`, because §5.7's COMBINATIONAL backward acquire wire
   (`next_smem_acquire`) is ORed into the `SharedMemoryUnit`'s load-pop gate
   during that same evaluate — an arbitration tie-break, not a cycle.
2. **What the grant covers: the fill, not the tile.** §5.7: "the streamer
   requests the grant only when it has a fill to run (or a `TMEMLD` burst to
   issue) and releases it the cycle after that fill's last bank-row read — it
   does **not** hold the grant while a tile streams into the array. The request
   level covers the fill's **decide** cycle as well as its reads", quantified
   in the same paragraph as "one acquire cycle, one decide cycle and 4 read
   cycles for a cold single tile". With E1's decision at `X+2` and its four
   reads at `X+3 .. X+6`, the grant is held over `[X+1, X+6]` — **6 cycles** —
   and de-asserts (reads false) at `X+7`. **FLAGGED**: this is E1's flag E-b
   and nothing more — reading the counted acquire cycle as the *staging* cycle
   instead would place the identical 6-cycle window at `[X, X+5]`. The window's
   **width** is pinned either way; only its placement is not.

   The decide cycle being *inside* the window is not an accounting nicety: the
   three request clauses have to tile the whole decide-through-last-read span
   with no hole, or the grant would be released inside a fill.
3. **Release lands before the stream, not after it.** Because the array is
   fed from the staging buffer, ownership ends one cycle after the fill's last
   read — which by E1's start gate is the cycle the weight stream *begins*. The
   whole `[S, S+55]` array + drain interval therefore runs with the scratchpad
   read ports free, and a queued `SHLD` waits at most one fill window rather
   than a tile period: §5.7's "`SHLD` starvation under a tensor stream is
   therefore **no longer a characteristic of the design**". Consecutive fills
   that become startable back-to-back keep the grant without yielding (§5.7),
   so the bound is one fill *run*, not one fill.

**Concrete instantiation** (single `TMMA` from idle, `T = 3`): `X = A = 5`
(E1) → grant committed `6` → fill decided `7` → fill reads `8..11` → release
`12`, the same cycle the weight stream starts → weight `12..27`, activation
`13..28` → completion `67` (E1). Ownership is held for exactly **6** cycles
(`6..11`), against a 55-cycle array-plus-accumulate latency and a 16-cycle
steady-state tile period — where the pre-buffer design held it for the whole
`array_dim + 1 = 17`-cycle stream window.

**Reconciliation with the simulator.** `test_smem_stream_arbitration.cpp`
independently measures `tensor_stream_smem_blocked_cycles == 6` for one tile
("SMEM releases at fill end — one tile's grant window is the fill window,
not the stream window"), and that file's own comment decomposes the 6 exactly
as this derivation does: one cycle to stage the grant (the REGISTERED
acquire), one to decide the fill, then 4 bank-row reads for the tile pair. The
agreement corroborates the read count and the release rule but says nothing
about flag E-b, which shifts the window without changing its width — the
absolute placement is pinned only by E1's completion cycle. The same file's
read-accounting case corroborates claim 3's no-yield clause from the other
side: a second `TMMA` — against the *same* activation tile or a different one,
identically, since every fill refetches both — adds exactly its own 4 reads and
no second decide cycle (10 grant cycles total, one uninterrupted window),
because the next fill is decided on the very cycle the previous one presents
its last read.

**Observable:** a queued `SHLD` retires strictly before the owning `TMMA`'s
own completion (already validated by the `test_smem_stream_arbitration.cpp`
case named above — not re-added here), and the grant window is
`2 + fill_reads` for a cold single tile rather than `array_dim + 1`.

---

## Group F — Warp divergence: SETRPC/JOIN and divergent branches

Derived from spec §2.6 (active mask + reconvergence stack), §4.2 (per-lane branch
resolution and the extended redirect request), and §4.7 (writeback), plus the
**pinned divergence timing policy** recorded below. Single warp unless a scenario
says otherwise; default `divergence_stack_depth = 32`.

> **Status — clean-room, transcribed and green (as of 2026-07-19).** These traces
> were written *before* the timing-model home for the mask/stack existed (Phase 2)
> and pinned the intended cycle behavior for the implementer to hit. They have
> since been **transcribed into `sim/tests/test_reference_traces.cpp` (Group F,
> `[reftrace][divergence]`) and measured green** against the simulator, exactly like
> Groups A/B/D/E. F1–F5 matched their pinned cycles on the first measurement (F5's
> absolute cycles carry the loop-carried-RAW annotation folded into the resolution
> note below), and every flag at the end of this group is now resolved by the
> shipped implementation — annotated inline. A residual Group F cycle mismatch would
> now be a regression, not an unmeasured reference.

**Semantics — v3 "armed-rpc"** (this supersedes any `SYNC`/`DIV`-two-entry stack
description still present in spec §2.6 / §3, which is being rewritten concurrently;
see the flags at the end of this group for the resulting spec-text conflict):

- **`SETRPC rpc`** — a plain ALU op that **arms** a per-warp `rpc` register. No stack
  push, no redirect, no branch shadow.
- **Uniform conditional branch** — *exactly* today's P4 behavior (scalar taken/target
  redirect), no stack effect and no mask change, regardless of any preceding
  `SETRPC`.
- **Divergent conditional branch** — pushes **one** stack entry
  `E = {rpc (from the armed register), other_pc = taken target, other_mask = taken
  lanes, restore_mask = active mask}`, sets `active &= ~taken` (not-taken side runs
  first), and resolves as a **mispredict-style flush redirecting to the
  FALL-THROUGH** PC.
- **`JOIN` at address `A`** — pop-driven, three cases:
  - stack empty **or** `TOS.rpc != A` → **no-op**: resolves like a correctly-predicted
    branch (shadow cleared, no flush).
  - `TOS.rpc == A` and `TOS.other_mask != 0` → **`JOIN_SWITCH`**: mispredict-style
    flush + redirect to `other_pc` with `active ← other_mask`; the entry **remains**
    with `other_mask` cleared (the switched-to path re-executes this same `JOIN`).
  - `TOS.rpc == A` and `TOS.other_mask == 0` → **`JOIN_MERGE`**: `active ←
    restore_mask`, pop, and the drain **continues to further same-`rpc` entries in
    the same resolve** (multi-merge in one resolve — **FLAGGED**); resolves without
    flush (fall-through was correct).
- One stack entry per *open divergent* region (uniform regions cost nothing on the
  stack); depth 32 covers 32 nested divergent regions.

**Pinned timing policy** (treat as spec for these traces):

1. `SETRPC` executes in the ALU like a simple ALU op — never redirects, never enters
   the branch shadow; it arms `rpc` as a side effect at resolve.
2. `JOIN` issues to the ALU and **enters the branch shadow at issue** (warp
   ineligible until resolution, like any branch); static prediction = fall-through.
   `JOIN_MERGE` / no-op therefore resolve like a correctly-predicted branch (no
   flush; shadow cleared at ALU resolve). `JOIN_SWITCH` resolves like a *mispredicted*
   branch: full instruction-buffer flush + redirect to `other_pc` with `other_mask`
   applied — the exact cycle offsets of P4's mispredict.
3. A **divergent** conditional branch always resolves as a mispredict-style flush
   *regardless of static prediction*: redirect to the fall-through PC,
   `active &= ~taken`, entry pushed at resolve. **Policy note:** even when the static
   predictor guessed not-taken and the fall-through path was already being fetched,
   the fetch is **still flushed** — the mask must change, so the in-flight
   full-mask fetches are invalid.
4. A **uniform** branch under a preceding `SETRPC` behaves exactly like the P4
   scenarios; the arm + `JOIN` add no cycles beyond the two instructions themselves.
5. Mask/stack mutations become architecturally visible with the **same timing as PC
   redirects** — applied by fetch off the resolve-cycle redirect wire, visible the
   next cycle.

### Divergence primitives (DP1–DP5)

These extend **P4** (branch resolution / redirect). Cycle offsets are relative to
the primitive's issue cycle `T`.

- **DP1 — `SETRPC` (ALU-like arm, no shadow).** Issue @`T`; the next instruction
  issues @`T+1` (back-to-back, like any independent ALU op). Arms `rpc` at ALU
  resolve @`T+2`, visible @`T+3` (mask/stack visibility = P4 redirect timing). No
  redirect, no flush, no shadow. Because `SETRPC` sits immediately before its branch,
  its resolve (@`T+2`) is exactly one cycle *before* the branch's resolve
  (@`T+1+2`), so `rpc` is always armed in time. *(Flagged: the exact arm-visibility
  sub-cycle — fixed to registered visible-next-cycle.)*
- **DP2 — divergent conditional branch.** Issue @`T` (`branch_in_flight` vis @`T+1`,
  warp ineligible); ALU resolves @`T+2` → push `E`, `active &= ~taken`, **flush** +
  redirect to fall-through. Redirected fetch @`T+3` → buffer @`T+4` → **first
  narrowed-path issue @`T+5`**. `branch_flushes += 1`. Offsets identical to P4
  mispredict; flushes even when statically predicted not-taken (policy note 3).
- **DP3 — `JOIN_SWITCH`** (`TOS.rpc == A`, `other_mask != 0`). Issue @`T` enters the
  shadow (vis @`T+1`); resolves @`T+2` → **flush** + redirect to `other_pc`,
  `active ← other_mask`, entry retained with `other_mask ← 0`. **First switched-path
  issue @`T+5`.** `branch_flushes += 1`. = P4 mispredict.
- **DP4 — `JOIN_MERGE` / `JOIN` no-op** (`TOS.rpc == A` & `other_mask == 0`, restoring
  `restore_mask` and popping — draining further same-`rpc` entries in the same resolve
  [**FLAGGED**]; **or** stack empty / `TOS.rpc != A`, a pure no-op). Issue @`T` enters
  the shadow (vis @`T+1`); resolves @`T+2` correct (fall-through predicted), **no
  flush**, shadow cleared @`T+2` (scheduler sees @`T+3`). **Next issue @`T+3`.**
  `branch_flushes += 0`. = P4 correct-prediction — a 2-cycle single-warp shadow
  bubble, hidden by warp-switching with ≥2 resident warps.
- **DP5 — uniform branch under `SETRPC`.** = P4 verbatim (correct → +0; mispredict →
  +flush). No stack entry, no mask change. The `SETRPC` (DP1) and `JOIN` (DP4 no-op)
  contribute only their own issue slots and the `JOIN` shadow bubble.

---

### F1 — Divergent forward branch (if/else) *(exact)*

```
0x00 SETRPC join          # I0  arm rpc = join (0x18)
0x04 bne   x1, x2, else   # I1  DIVERGENT; forward → predicted NOT-TAKEN
0x08 ADD   ... (if A)     # I2  fall-through / not-taken side
0x0c ADD   ... (if B)     # I3
0x10 j     join           # I4  JAL over the else body
0x14 ADD   ... (else C)   # I5  else:  (= bne taken target)
0x18 JOIN                 # I6  join:  (reconvergence address A = 0x18)
0x1c ...                  # I7  next (reconverged)
```

Masks: `M = 0xFFFF_FFFF` (all lanes); take-the-else lanes (condition true)
`T = 0x0000_FFFF`; if-side `Mif = ~T = 0xFFFF_0000`; else-side `Melse = T =
0x0000_FFFF`. Branch issue cycle `T_br = 4`; JOIN#1 issue `T_j1 = 14`.

| Cycle | Fetch | Issue | Mask@issue | Divergence / redirect event |
|---|---|---|---|---|
| 1 | I0 `SETRPC`(0x00) | — | — | |
| 2 | I1 `bne`(0x04) | — | — | decode I0 |
| 3 | I2(0x08, pred n/t) | I0 `SETRPC` | M | arms `rpc=0x18` @resolve 5 (vis 6); no shadow (DP1) |
| 4 | I3(0x0c) | I1 `bne` | M | branch `T_br=4`; fwd pred not-taken; shadow set (vis 5) |
| 5 | I4 `j`(0x10) | — (shadow) | — | |
| 6 | — (flush) | — (shadow) | — | `bne` resolves @6 **DIVERGENT** (DP2): push `E{rpc 0x18, other_pc 0x14, other_mask T, restore M}`; `active←Mif`; flush; redirect fall-through 0x08; shadow cleared by fetch (vis 7); `branch_flushes+1` |
| 7 | 0x08 I2 (if A) | — | — | redirected fetch |
| 8 | 0x0c I3 (if B) | — | — | |
| 9 | 0x10 I4 `j` | I2 (if A) | **Mif** | first narrowed-path issue `= T_br+5` |
| 10 | 0x18 I6 `JOIN` (j pred-taken) | I3 (if B) | **Mif** | |
| 11 | 0x1c I7 | I4 `j` (JAL) | Mif | JAL pred-taken→0x18; shadow (vis 12) |
| 12 | — | — (shadow) | — | |
| 13 | — | — (shadow) | — | JAL resolves @13 correct; no flush; clear vis 14 |
| 14 | — | I6 `JOIN` #1 | Mif | `T_j1=14`; enters shadow (vis 15); `TOS=E`, `rpc` matches |
| 15 | (0x1c pred f/t; flushed) | — (shadow) | — | |
| 16 | — | — (shadow) | — | `JOIN` resolves @16 **JOIN_SWITCH** (`other_mask=T≠0`, DP3): flush; redirect `other_pc 0x14`; `active←Melse`; `E.other_mask←0` (entry retained); clear vis 17; `branch_flushes+1` |
| 17 | 0x14 I5 (else C) | — | — | redirected fetch |
| 18 | 0x18 I6 `JOIN` | — | — | |
| 19 | 0x1c I7 | I5 (else C) | **Melse** | first switched-path issue `= T_j1+5` |
| 20 | — | I6 `JOIN` #2 | Melse | JOIN `T=20`; enters shadow (vis 21); `TOS=E` |
| 21 | — | — (shadow) | — | |
| 22 | — | — (shadow) | — | `JOIN` resolves @22 **JOIN_MERGE** (`other_mask=0`, DP4): `active←restore M`; pop `E`; no flush; clear vis 23 |
| 23 | — | I7 (next) | **M** | reconverged (full mask) |

**Observables:** the reconverged instruction issues @**23**; `branch_flushes += 2`
(the divergent `bne` and the `JOIN_SWITCH`); peak stack depth **1** (a single entry,
retained across the switch, popped at the merge); the `JOIN` static instruction is
issued **twice** (SWITCH then MERGE); mask sequence `M → Mif → Melse → M`. The
divergent path costs **8 cycles** over the uniform pass of the same binary (F2's
@15) — 5 for the `JOIN_SWITCH` refill plus the serial else body (`elseC` issue + the
second `JOIN`).

### F2 — Uniform not-taken branch through the instrumented shape: instrument-all overhead *(exact)*

Same binary as F1, but the `bne` is **uniform not-taken** (all active lanes fall
through). Per DP5 the branch is pure P4 (correctly predicted not-taken → no flush);
`SETRPC` arms `rpc` harmlessly; the `JOIN` sees an **empty stack** → no-op (DP4). The
else body is never fetched.

| Cycle | Issue | Mask | Event |
|---|---|---|---|
| 3 | I0 `SETRPC` | M | arms `rpc` (no effect); no shadow |
| 4 | I1 `bne` | M | uniform, fwd pred not-taken; shadow vis 5 |
| 6 | — (shadow) | — | `bne` resolves @6 **correct** (DP5); no flush; no push; no mask change; clear vis 7 |
| 7 | I2 (if A) | M | `= T_br+3` |
| 8 | I3 (if B) | M | |
| 9 | I4 `j` (JAL) | M | pred-taken 0x18; shadow vis 10 |
| 11 | — | — | JAL resolves @11 correct |
| 12 | I6 `JOIN` | M | `T=12`; enters shadow (vis 13); stack empty |
| 14 | — (shadow) | — | `JOIN` resolves @14 **no-op** — like a correctly-predicted branch (DP4); no flush; clear vis 15 |
| 15 | I7 (next) | M | reconverged |

**Bare comparison** (identical code with the `SETRPC`/`JOIN` removed): `bne` issues
@3 (P1), correct @5, `if A`@6, `if B`@7, `j`@8, `next`@**11**.

**Overhead of instrument-all on a uniform branch = 4 single-warp cycles** (15 − 11):
`SETRPC`'s issue slot (+1) + the `JOIN`'s issue slot (+1) + the `JOIN`'s 2-cycle
shadow bubble (+2). The two shadow cycles are the *only* part that vanishes with
warp-switching (≥2 resident warps), leaving the **irreducible cost of exactly 2
extra dynamic instructions** per instrumented branch region — matching §2.6's
"two cheap instructions per instrumented branch region." The `JOIN` shadow is the
whole latency story; on a saturated multi-warp machine the throughput cost is 2
issue slots.

### F3 — Nested divergence (2-deep, minimal bodies) *(stack exact; cycles spot)*

Outer if/else with an inner if/else in the outer not-taken side. Each `SETRPC`
arms; each divergent branch pushes **one** entry.

```
0x00 SETRPC Jo(0x28)      # arm rpc = Jo
0x04 bne_o  (DIVERGENT)   # To = outer-taken lanes
0x08 SETRPC Ji(0x1c)      # arm rpc = Ji     (outer if-body)
0x0c bne_i  (DIVERGENT)   # Ti ⊆ (M & ~To)
0x10 ADD inner_if ; 0x14 j Ji
0x18 ADD inner_else       # (bne_i taken target)
0x1c JOIN (Ji)            # inner reconverge, A = 0x1c
0x20 j Jo
0x24 ADD outer_else       # (bne_o taken target)
0x28 JOIN (Jo)            # outer reconverge, A = 0x28
0x2c next
```

Stack over time (top = rightmost); `Eo = {rpc 0x28, To, restore M}`,
`Ei = {rpc 0x1c, Ti, restore M&~To}`:

| Event | Stack | Active mask |
|---|---|---|
| `SETRPC Jo` (arm) | `[]` | M |
| `bne_o` divergent (push `Eo`) | `[Eo]` | M & ~To |
| `SETRPC Ji` (arm) | `[Eo]` | M & ~To |
| `bne_i` divergent (push `Ei`) | `[Eo, Ei]` **(peak depth 2)** | (M&~To) & ~Ti |
| inner_if body … `JOIN(Ji)` #1 **SWITCH** (`Ei.other_mask→0`) | `[Eo, Ei]` | Ti |
| inner_else … `JOIN(Ji)` #2 **MERGE** (pop `Ei`) | `[Eo]` | M & ~To |
| `j Jo` … `JOIN(Jo)` #1 **SWITCH** (`Eo.other_mask→0`) | `[Eo]` | To |
| outer_else … `JOIN(Jo)` #2 **MERGE** (pop `Eo`) | `[]` | M (reconverged) |

**Pop order `Ei` then `Eo` (LIFO); peak depth 2** — one entry per open divergent
region (contrast the stale two-entry-per-region spec text; see flags). Key issue
cycles (each divergent branch and each `JOIN_SWITCH` is a DP2/DP3 +5 refill; each
`JOIN_MERGE` a DP4 +2 shadow; the two `j` are JAL +2): `SETRPC Jo`@3, `bne_o`@4 →
`SETRPC Ji`@9, `bne_i`@10 → `inner_if`@15, `j Ji`@16 → `JOIN(Ji)#1`@19 →
`inner_else`@24, `JOIN(Ji)#2`@25 → `j Jo`@28 → `JOIN(Jo)#1`@31 → `outer_else`@36,
`JOIN(Jo)#2`@37 → **next @40**. Four sub-paths serialized; `branch_flushes += 4`
(two divergent branches, two switches). *(Cycles tagged spot — the full frontend
interleave is intricate; the stack contents and the +5/+2 offsets are the exact
invariants.)*

**Multi-merge note (flagged).** This shape uses **distinct** reconvergence PCs
(`Ji ≠ Jo`), so no single `JOIN` resolve drains more than one entry. Two divergent
branches sharing **one** reconvergence PC — e.g. gcc's short-circuit `if (a && b)`,
two branches whose IPDOM is the same join — would leave two same-`rpc` entries, and
the final `JOIN_MERGE` drains **both in one resolve** (DP4). Whether that multi-pop
costs one cycle or one-per-entry is not pinned; see flags.

### F4 — Two-warp interleaving: W0 diverges while W1 runs uniform *(2W, spot)*

```
W0: the F1 divergent if/else (SETRPC; bne DIVERGENT; if A,B; j; else C; JOIN×2)
W1: a long chain of independent ALU ops (no branches, no divergence)
```

W0's divergent region (issue cycles 3–23, F1) contains ~11 idle issue slots — the
DP2 refill (bne @4 → if A @9), the JAL shadow (@12–13), the DP3 refill (JOIN#1 @14
→ else C @19), and the two `JOIN` shadows (@15–16, @21–22). The loose round-robin
scheduler (§4.3) finds **W1 eligible** on every cycle W0 is in a shadow or refill
window and issues W1's ALU ops into those slots.

**Observables (spot):** W0's divergence **serialization latency is hidden** by W1 —
`total_cycles ≪ (W0-alone 20) + (W1-alone)`, exactly the A7 latency-hiding story
(§11 Principle 4) applied to divergence instead of a divide. During W0's diverged
window a new **active-lane-occupancy** counter reads `popcount(Mif)` then
`popcount(Melse)` (< 32) while W1 contributes full-mask occupancy; the aggregate SM
issue slot utilization stays high even though W0 alone is half-idle. Exact
interleave alignment requires tuning W1's chain length (cf. A7/B5) — the invariant
(W0's bubbles absorbed by W1) is the contracted result, not an absolute cycle.

### F5 — Divergent loop-exit branch (lane-varying trip count) *(key-cycle exact; flagged)*

Do-while loop; lanes `Q` run **1** iteration, lanes `P` run **2** (`M = P ∪ Q`).

```
0x00 loop: ADD body
0x04 SETRPC exit(0x0c)     # arm rpc = exit   (per-iteration; arm-only ⇒ benign, see below)
0x08 bne notdone, loop     # backward (0x00); taken = continue = notdone
0x0c exit: JOIN            # A = 0x0c
0x10 next
```

Semantics walk (`E = {rpc 0x0c, other_pc 0x00, other_mask = P, restore = M}`):

| Event | Stack | Active mask |
|---|---|---|
| iter1 body; `SETRPC` arm | `[]` | M |
| `bne` #1: taken=`P`, exit=`Q` → **DIVERGENT**, push `E` | `[E]` | Q (fall through to exit) |
| `JOIN(0x0c)` #1 **SWITCH** (`other_mask=P≠0`; `E.other_mask→0`) → redirect loop | `[E]` | P |
| iter2 body; `SETRPC` re-arm | `[E]` | P |
| `bne` #2: taken=∅ → **uniform not-taken**, no push (mispredict: pred taken) | `[E]` | P (fall through to exit) |
| `JOIN(0x0c)` #2 **MERGE** (`other_mask=0`, pop `E`) | `[]` | M (reconverged) |

The exiting lanes `Q` reach the exit `JOIN`, which **switches away** to `P` (the
continuing lanes) — so `Q` is **parked** (inactive, held in `E.restore_mask = M`)
from `JOIN`#1 until `JOIN`#2 restores the full mask. Reconvergence is exactly at the
loop exit.

Key issue cycles (per-iteration `SETRPC`): `body`@3, `SETRPC`@4, `bne#1`@5
(DIVERGENT, DP2 flush → exit) → `JOIN#1`@10 (SWITCH, DP3 flush → loop) → `body`@15,
`SETRPC`@16, `bne#2`@17 (uniform backward, pred-taken **mispredict** → exit, P4) →
`JOIN#2`@22 (MERGE, DP4 no-flush shadow) → **next @25**. `branch_flushes += 3`
(divergent `bne#1`, `JOIN_SWITCH`, and the ordinary uniform loop-exit mispredict
`bne#2`); peak stack depth **1**; only the *diverging* iteration pushes — the second
(uniform) iteration touches the stack not at all.

> **Resolution (against the simulator) — loop-carried-RAW correction.** The
> absolute cycles just above (`body@3, SETRPC@4, bne#1@5`, i.e. `bne` at
> `body+2`) silently assume a **hazard-free loop body**: they contradict this
> document's own **A1 RAW primitive**, under which the `bne`, which reads the
> counter the `body` just wrote, cannot issue until `producer_issue + 4`
> (`body+4`), not `body+2`. The idealized numbers would therefore under-count the
> exit branch by **+2 cycles** per iteration on the literal three-instruction
> loop. The measured transcription (`RefTrace F5`,
> `sim/tests/test_reference_traces.cpp`) restores the reference's *intended*
> hazard-free assumption without changing any DP2/DP3/P4 refill arithmetic: it
> pads the body with **two independent filler instructions** between the counter
> write and `SETRPC`/`bne`, so the `bne` lands on its natural back-to-back slot at
> exactly `body+4` — satisfying the RAW-clear with zero extra stall. With that
> padding the relative chain the scenario actually claims holds exactly:
> `bne#1 = body+4`, `JOIN#1 = bne#1+5` (DP2→DP3 refill), iter-2 `body = JOIN#1+5`,
> `bne#2 = body+4`, `JOIN#2 = bne#2+5` (P4 mispredict), `next = JOIN#2+3` (DP4).
> Because the setup chain (`CSRRS→SLT→ADDI`) has its own one-time RAW stalls, the
> test anchors on the *measured* first-body cycle and asserts every later cycle as
> a **delta**, rather than hand-deriving an absolute loop-start cycle. The `+2`
> correction is folded in here so this section no longer contradicts A1.

**Per-iteration `SETRPC` is benign under v3.** Because `SETRPC` only *arms* a
register (no push), re-executing it every iteration merely re-writes `rpc = exit`;
the stack never over-fills. (Under the earlier two-entry `SYNC`/`DIV` scheme a
per-iteration `SETRPC` would push a fresh `SYNC` each pass and mis-reconverge, which
would have forced preheader-only placement — the armed-rpc scheme removes that
constraint. This is a genuine functional-correctness improvement of v3 worth calling
out.) A **3-group** trip-count spread (e.g. 1/2/3 iterations) would make `bne`
diverge on two successive iterations, pushing **two** same-`rpc` entries and
triggering the multi-merge drain at loop exit — see flags.

### F — Ambiguities and policy flags to validate

These were the points the timing implementer and the doc-auditor were asked to
scrutinize. Every one is now **resolved by the shipped implementation** (Phase 2+),
following the same P5/C precedent used for Groups C/E — the resolution is recorded
inline rather than left open:

1. **`SETRPC` arm-visibility sub-cycle (DP1).** **RESOLVED — matched.** Shipped as
   *armed at ALU resolve, visible the next cycle* (P4 mask/stack visibility).
   Correctness relies only on `SETRPC` sitting immediately before its branch (its
   resolve leads the branch's by one cycle), and F1/F2 measured green on the pinned
   cycles with that reading.
2. **Divergent-branch flush when the redirect target equals the predicted
   fall-through (F1, forward case).** **RESOLVED — shipped flush-unconditionally.**
   The implementation flushes on every `DIVERGE_PUSH` regardless of the static
   direction (the mask changed, so the in-flight full-mask fetches are invalid) —
   policy note 3, `ALUUnit::evaluate()`'s `diverged` path. The future
   re-stamp-and-skip optimization remains a possible *policy/spec* change (it would
   lower F1/F3/F5 cycle counts), not a reference bug.
3. **Counter attribution.** **RESOLVED — as recommended (separate divergence
   counters).** The implementation credits a divergent branch and a `JOIN_SWITCH` to
   `branch_flushes` and to dedicated counters (`divergent_branches`,
   `join_switches`, plus `join_merges`/`join_nops` and the active-lane-count trace
   arg), and **never** bumps `branch_mispredictions` for a mask-driven flush — so a
   divergence flush is not conflated with a direction misprediction. (F1's `bne`
   predicted the direction correctly yet flushed, and does not count as a
   mispredict; F5 confirms only the uniform loop-exit `bne` mispredicts.)
4. **`JOIN` always enters the shadow (DP4), even as a no-op.** **RESOLVED — shipped
   always-shadowed.** The scheduler treats `InstructionType::JOIN` as shadow-setting
   (its top-of-stack outcome is unknown at issue), so every `JOIN` reserves the
   shadow; F2's measured 2-cycle single-warp bubble on a no-op `JOIN` confirms it.
   Skipping the shadow for a provably-non-redirecting `JOIN` remains a possible
   future optimization.
5. **Multi-merge in one `JOIN` resolve (DP4).** **RESOLVED — iterative, one cycle
   per drained entry.** This was flagged as the sharpest sub-cycle ambiguity, and the
   shipped model resolves it *against* the reference's original "single fold" guess:
   the functional model drains all same-`rpc` spent entries atomically at execute and
   stamps the count, and the timing model charges the RAM-backed stack's cost of
   **one cycle per drained entry** — an N-entry `JOIN_MERGE` holds the ALU N−1 extra
   cycles (spec §2.6/§4.2). F1/F3/F5 as written never stack same-`rpc` entries (every
   merge is N=1), so their absolute cycles are **unaffected**; the
   `RefTrace F5-multi` test constructs a 3-group ragged loop and measures the N=2
   exit merge holding exactly one cycle longer than an N=1 control.
6. **Two-warp exact interleave (F4).** **RESOLVED — spot invariant, matched.** Still
   spot by nature (the absolute schedule depends on W1's chain length and the
   round-robin phase); the contracted invariant "W0's divergence bubbles are absorbed
   by W1" is asserted by the `RefTrace F4` test (`total_cycles` strictly below the
   serial sum), not a specific cycle.

**Spec-text reconciliation — DONE.** The v3 armed-rpc semantics in this group are now
the committed spec: §2.6 describes the single-entry armed-rpc scheme (a divergent
region costs **1** stack entry, `SETRPC` never pushes), and §3's parameter table
lists `divergence_stack_depth = 32` (each live entry parks ≥1 disjoint lane, so ≤31
can ever be live). The earlier two-entry `SYNC`/`DIV` stack and the depth-16 "covers
8 nested regions" text have been removed; no spec-text conflict remains.

---

## Group G — Fault registration & termination

Derived from §4.8 (panic mechanism, issue-registration), §4.8.4 (the
fault-registration & termination contract), §4.9 (issue-consumed `SYSTEM` ops),
and the tick discipline (`timing_discipline.md` rows 13, 22–23). The load-bearing
change from earlier drafts: a fault is registered at **issue** (the functional
`execute()` event), never at decode, so the registration cycle is derived from
P1/P2 exactly like any issue, and the panic-controller hops follow from the
one-REGISTERED-cycle observation edge.

### G1 — Committed EBREAK: issue-register → observe → inhibit/flush → drain → halt *(registration hops exact; drain spot)*

```
I0: ADDI x31, x0, 0xAB   # panic cause into r31
I1: EBREAK               # PC = 0x04
```

`num_warps = 1`. Per P1, I0 issues @3 (the functional `execute()` writes
`x31 = 0xAB` at that same issue event), and I1 (EBREAK) issues @**4**. EBREAK is
**issue-consumed** like `BARRIER` (§4.9): the scheduler runs `execute()` for it —
which reads `r31` lane 0 (= `0xAB`, already written by I0's issue) and latches the
panic `{warp = 0, pc = 0x04, cause = 0xAB}` — pops the buffer, and produces **no**
operand-collector output, engages no execution unit, reserves no writeback slot.
`is_panicked()` is now set (latched during @4's issue).

The observation edge is REGISTERED (one cycle, like P3's scoreboard visibility):
the fault latched during @4 is observed at the **top of @5**, which fires
`trigger_functional(0, 0x04, 0xAB)`, drives the `panic_issue_inhibit_` wire, and
arms `pending_panic_flush_`.

| Cycle | Issue | Panic FSM / control |
|---|---|---|
| 3 | I0 (writes x31=0xAB) | — |
| 4 | **I1 EBREAK** → `execute()` latches panic {w0, 0x04, 0xAB}; issue-consumed | `is_panicked()` set this cycle |
| 5 | **— (inhibited)** | top-of-tick: observe `is_panicked()` → `trigger_functional`; drive issue-inhibit (nothing issues); arm flush. Commit @5: scheduler/opcoll/gather/wb `flush()` + branch-tracker reset; FSM `active_←true` (vis @6) |
| 6 | (panic branch — no scheduler) | FSM **drain** (step 2): poll `execution_units_drained()`; I0's writeback (`arbiter_consume(3)=6`, P2) still draining |
| 7 | (panic branch) | drained → advance toward halt |
| 8… | (panic branch) | mark all warps inactive; `done_`; `STATUS.PANIC` + `STATUS.DONE` set together |

**Observables (exact):** EBREAK issues @4; `PANIC_WARP = 0`, `PANIC_PC = 0x04`,
`PANIC_CAUSE = 0xAB`, `PANIC_LANE = 0`. **No instruction issues after @4** — the
inhibit wire makes @5 an empty issue slot (contract §4.8.4 point 3a; the
boundary-cycle commit window is closed). The registration→observation gap is
exactly **1 cycle**.

**Observables (spot):** drain completes within a small bounded number of cycles
(≤ `MAX_DRAIN_CYCLES = 32`, here just the ALU writeback of I0); `STATUS.DONE` and
`STATUS.PANIC` are asserted on the same cycle; the run terminates well under any
sane cycle cap. The exact drain length depends on the in-flight ALU interleave
and is a *finding to triage*, not a fixed reference number.

**Wrong-path variant (the headline immunity).** Place the EBREAK in a branch
shadow — e.g. immediately after a function `ret` (a `JALR`, always mispredicted
by B4's policy) so it is speculatively fetched on the fall-through:

```
I0: JALR x0, x1, 0    # ret; predicted fall-through → EBREAK fetched speculatively
I1: EBREAK            # wrong path (the ret actually redirects elsewhere)
```

The branch-shadow issue gate (§4.3) holds warp 0 out of issue while the `JALR` is
unresolved, so the EBREAK **cannot issue** in the shadow. The ALU resolves the
`JALR` @T+2 and redirects; fetch flushes the buffer (B4), discarding the EBREAK.
It **never issues, never executes, never latches a panic** — no spurious halt at
any warp count (contract §4.8.4 point 2). This is exactly the defect the
issue-registration design removes: the earlier decode-registered EBREAK fired a
panic from this wrong-path position before the branch could resolve.

### G2 — Normal ECALL termination → DONE *(retirement hops exact; DONE-visibility spot)*

```
I0: ADDI x1, x0, 7
I1: ECALL               # retires warp 0; last resident warp → SM done
```

`num_warps = 1`. I0 issues @3, I1 (ECALL) issues @**4**. Unlike EBREAK/BARRIER,
`ECALL` is **not** issue-consumed: it flows to operand collection (§4.9 contrast),
and the whole-warp retirement is applied off the operand collector's committed
output. The functional `execute()` at @4 marks the warp inactive functionally;
the timing-model retirement lags by the REGISTERED scheduler→opcoll edge.

| Cycle | Issue | Retirement / control |
|---|---|---|
| 3 | I0 | — |
| 4 | **I1 ECALL** → `execute()` sets `is_ecall`, warp inactive (functional) | scheduler output = ECALL (committed end @4) |
| 5 | — | opcoll pulls scheduler output (ECALL); opcoll output committed end @5 |
| 6 | — | ECALL-retirement step reads opcoll output → `active_.set_next(false)` + `deactivation_request_` masks warp 0 in fetch this cycle; `active_` committed false end @6 |

**Termination.** At the end of a tick, the SM halts when `all_warps_done()` **and**
`pipeline_drained()` both hold (spec §4.7 / §6.5). Once warp 0 is inactive (@6) and
I0's ALU writeback (`arbiter_consume(3)=6`) has drained, the SM raises
`STATUS.DONE`.

**Observables (exact):** ECALL issues @4; the warp is functionally inactive at @4
and timing-inactive (committed) at @6; no instruction past the ECALL issues.

**Observables (spot):** `STATUS.DONE` asserts once the frontend/backend and the
memory subsystem are all idle. **DONE memory guarantee (contract §4.8.4 point 6):**
`pipeline_drained()` includes the L1 write buffer, MSHRs, and memory interface, so
a variant that ends with an outstanding store —

```
I0: SW  x2, 0(x1)       # write-through store in flight
I1: ECALL
```

— does **not** raise `STATUS.DONE` until that store is globally visible (the write
buffer and its write-ack have drained), even though warp 0 retired at the ECALL.
The exact DONE cycle depends on the memory-edge accounting (P5) and is spot.

---

## Comparison against the simulator (results)

Wired up in two test files on the default `fixed` backend:
`sim/tests/test_reference_traces.cpp` (full-pipeline groups A, B, D, E) and
`sim/tests/test_reference_memory_traces.cpp` (subsystem-direct group C,
ticking coalescing→cache→memory-interface→gather one cycle at a time in the
exact `TimingModel::tick()` order). Groups A, B, D matched the reference with
**no divergence**. The memory harness **corrected the reference's P5 fill-region
edge accounting by one cycle** (and surfaced one test-only address-aliasing
artifact) — see [Ambiguities — resolution](#ambiguities--resolution-against-the-simulator).
Group E's three absolute-cycle cases (E1/E4/E5) match, including the two
flagged sub-cycle hops (the FIFO-accept/SMEM-request intra-unit timing and
the accept→grant→fill-decision two-hop reading). Their absolute numbers have
moved four times since the original blind match — the staging buffer's cold
4-cycle fill (`C` 40 → 44), the RTL-measured in-array latency `L` 17 → 35
(44 → 62), the accumulate read-modify-write depth behind the array (62 → 65),
and the array's beat-bus input stage together with the fill's decide/act split
(65 → **67**) — and each time were **re-derived after** the spec change rather
than blind, so the flags are recorded as "consistent with the simulator" rather
than resolved by it; see the resolution note. Only the last moved a *hop* in
the chain, and it moved exactly one: the fill's decision and its first read are
now separate cycles. Everything else is an additive shift on the completion
cycle alone. Highlights, with measured actuals:

| Check | Reference | Measured | Verdict |
|---|---|---|---|
| First scheduler-issue cycle (P1) | 3 | 3 (stamped `issue_cycle` 5) | ✅ exact |
| Independent-issue spacing | 1/cycle | 1/cycle | ✅ |
| ALU issue→writeback offset (P2) | 3 | 3 | ✅ |
| A1 RAW ALU→ALU stall (issue diff) | 4 | 4 | ✅ |
| A2 RAW MUL→ALU (4-lane drain tail, `3 + ExecLat(3+7)`) | 13 | 13 | ✅ |
| A3 RAW DIV→ALU (`INT_MIN/1` → 32 iters, reserved-slot drain @issue+34) | 35 | 35 | ✅ |
| A4 WAW hold; final `x5` (no reorder) (`10/2` → 4 iters, opportunistic drain @issue+6) | 7; 10 | 7; 10 | ✅ |
| A5 WAR not tracked (issue diff) | 1 | 1 | ✅ |
| A8 second-divide issue (serialized on the compute slot, `INT_MIN/1`) | ≥ 30 (operand-dependent) | issue+32 for 32-iter operands | ✅ |
| B2 forward-taken redirect (issue diff) | 6 (`T+5`) | 6 | ✅ exact |
| B4 JALR always-mispredict redirect | 5 (`T+5`) | 5 | ✅ exact |
| B-loop predictions / mispred / flush | 5 / 1 / 1 | 5 / 1 / 1 | ✅ |
| D1 load-use latency; dep after gather wb | ≥17; yes | 24; yes | ✅ |
| C1 coalesced-**hit** cmd→gather-raises wb | 2 | **1** | ⚠️ ref −1 (corrected) |
| C2 coalesced-**miss** cmd→miss (cmd edge) | 1 | 1 | ✅ |
| C2 miss→fill | `MEM_LATENCY+2` | **`MEM_LATENCY+1`** (18) | ⚠️ ref −1 (corrected) |
| C2 fill→gather-raises wb | 1 | **0** (same cycle) | ⚠️ ref −1 (corrected) |
| C3 fully-scattered cadence (first→last line) | 31 (1 cmd/cyc) | 31 | ✅ |
| C5 store hit: write-through, no gather wb | yes | yes | ✅ |
| C6 5th miss stalls `MSHR_FULL`; reads | yes; 5 | yes; 5 | ✅ |
| E1 single-TMMA completion from idle (`T=3`) | 67 | 67 | ✅ exact (re-derived post-staging-buffer, then after the `L`, accumulate-RMW, input-stage and decide/act changes — see resolution 8) |
| E4(b) `TMEMRD` unit-accept after the `TWAIT` drain / commit-issue offset | `C+4`; 1 | `C+4`=71; 1 | ✅ |
| E5 first post-`TWAIT` dependent issue | `C+4` | `C+4`=71 | ✅ |

**Store-path scenarios are unmeasured after the write-policy change.** The L1
policy moved from write-through + write-allocate to write-through +
no-write-allocate, which deleted the store-primary MSHR, the write-allocate line
fetch and the write-ack pin outright. C4b was re-derived onto the surviving
mechanism (a store secondary on a **load** primary's chain), C5's pin rows were
removed, and C5b/C5c were added for the two paths the new policy creates
(write-around, and the read-ordering screen that replaces the pin as the
store→load ordering mechanism). **None of the four carries a measured actual
yet** — the table above is unchanged from the pre-change comparison, and the
first re-measurement of Group C is the event that either confirms these
derivations or produces findings to triage against the flags in C5b/C5c.

Group-C structural facts and D2 are asserted by the pre-existing suite (all
green as of the pre-change run): `test_cache` (coalesced-hit 32-slot fill, MSHR
exhaustion; its write-ack-pin assertion covered a mechanism the design no longer
has), `test_cache_mshr_merging` (same-line
`external_reads == 1`, secondary drain ordering, MSHRFile freed-this-cycle not
reusable until next), `test_coalescing` (32-way serialization), and
`test_instruction_latency` (load preempts fixed-latency writeback →
`fixed_writeback_preempted_cycles == 1`, latency slips exactly 1/preemption).

---

## Contracted observables per scenario

All drawn from spec Appendix B.1/B.2 (the validation surface). Per-warp stall
counters are cited only where a scenario calls them out.

| Scenario | Primary observables |
|---|---|
| A1–A3 | dependent issue cycle; RAW stall length; per-unit counts |
| A4 | dependent issue cycle (= long-latency clear); final architected `x5` (program order) |
| A5, A6 | issue cycles; zero stalls (negative controls) |
| A7 | `total_cycles` ≪ serial sum; W1 issue occupancy in the divide window |
| A8 | second-divide issue cycle; serialization of two DIVs |
| B1, B3 | `branch_flushes=0`; `branch_predictions`; shadow-window snapshot |
| B2, B4 | `branch_flushes=1`; `branch_mispredictions=1`; first redirected issue cycle |
| B5 | `branch_flushes=1` & `branch_mispredictions=1` (not 2); `fixed_writeback_preempted_cycles≥1` |
| C1 | writeback cycle; external reads=0; cache hits=1 |
| C2 | writeback cycle; external reads=1; cache misses=1 |
| C3 | writeback cycle (~+31 vs C1); cache hits=32 |
| C4a | external reads=1 for the shared line; secondary drain ordering |
| C4b | external reads=1 for the shared line (the store contributes none); chain order load→store→load; post-store value at the trailing load secondary; chain-pin lifetime (install → last secondary retires) |
| C5 | no writeback / no scoreboard clear; write-buffer occupancy; nothing pinned |
| C5b | external reads=0; MSHRs allocated=0; masked (partial-byte-enable) write-buffer entry; L residency unchanged; neither `MSHR_FULL` nor `LINE_PINNED` reachable |
| C5c | external write admitted before the external read; MSHRs allocated=1 with nothing pinned; post-store load value. Conditional on the flagged coalescer turnaround: `read_screen_hold_cycles`=1 and load writeback +1 cycle vs the unscreened C2 shape |
| C6 | `MSHR_FULL` stall window; 5th-request wait ≈ first-fill latency |
| C7 | hit-path 1-cycle stall; `fill_conflict_retry_cycles≥1` |
| D1 | dependent issue cycle; clear-via-gather (not fixed offset) |
| D2 | `fixed_writeback_preempted_cycles≥1`; `total_cycles` +1; frozen-cycle issue gap |
| E1 | absolute `TMMA` completion cycle from idle (`tensor_mma_count` delta) |
| E2, E3 | relative completion spacing/identity — covered by the dedicated tensor suite, not re-added here |
| E4 | `TMEMRD` stamped `issue_cycle` ((a) `TMMA_issue+3`, counter-ungated; (b) completion+4 behind the `TWAIT` drain); `commit_cycle - issue_cycle` (ordinary ALU offset); `tmemrd_parity_gate_cycles == 0` in both (neither read falls inside an accumulate window, §4.3 gate inert) |
| E5 | first post-`TWAIT` dependent op's stamped `issue_cycle` (= completion+4) |
| E6 | SMEM grant/fill-window timing (`tensor_stream_smem_blocked_cycles`) — covered by the dedicated `test_smem_stream_arbitration.cpp` suite, not re-added here |

---

## Ambiguities — resolution against the simulator

Each was a point where the spec under-determines a sub-cycle boundary and the
reference **fixed a choice**. Status after running the comparison:

1. **First-issue cycle (P1).** **RESOLVED — matched.** Measured scheduler-issue
   of the first instruction = 3 (stamped `issue_cycle` 5). No +1 shift; the
   reference's absolute cycles stand as written.
4. **Non-pipelined divide structural-hazard gate (A8).** **RESOLVED — matched
   (mechanism updated for decoupled compute/writeback divide).** The scheduler
   blocks a second DIV on the divide unit's backward busy signal
   (`current_busy()`, now **compute-only** — held until the early-out emits the
   last quotient bit and frees the compute slot, NOT until the buffered result
   is written back) plus a travel window `kDivideTravelWindow = 3` (the
   issue→accept transit before `busy_` is observable; derivation: issue @N →
   opcoll pull @N+1 → accept sets `busy_` @N+2 → observable @N+3, so the window
   is exactly 3). For the pinned 32-iteration operands (`INT_MIN/1`) the second
   divide still issues at ≈ `issue + 32`; the test asserts the serialization as
   a lower bound (`≥ 30`) because the latency is operand-dependent. Two
   same-unit divides serialize on the compute slot.

   **Divide reserved-slot vs opportunistic drain (A3/A4).** **RESOLVED —
   matched.** The decoupled writeback reproduces the earlier variable-latency
   drain timing for the single-warp/idle-port reference traces: a `k`-iteration
   divide pushes its result to the completion FIFO at `issue + 2 + k` and, with
   an idle port, drains OPPORTUNISTICALLY the moment the FIFO is non-empty
   (`arbiter_consume = issue + 2 + k`). A4 (`k=4`) drains @issue+6 (early, far
   before its reserved slot @issue+34), keeping the WAW spacing at 7. A3
   (`k=32`, the worst case) has no opportunistic window — the result is due at
   its reserved slot the instant it appears, draining @issue+34, keeping the RAW
   spacing at 35. The seed/deadline constant (`kDeadlineOffset = kDivideLatency
   - 1 = 31`, the accept→reserved-slot logical-clock offset) was derived
   cycle-by-cycle and cross-checked at both endpoints (k=1 → 31 slots of
   opportunistic window; k=32 → due at push). The measured A3/A4 cycles match
   the hand-derivation exactly.
2, 3. **Memory miss latency (P5 submit-vs-admit, response-read).** **RESOLVED —
   reference was 1 cycle high; corrected.** The subsystem-direct harness
   (`test_reference_memory_traces.cpp`, C2) measured, for a coalesced miss with
   `MEM_LATENCY = 17`: `t_cmd = 1`, `t_miss = t_extread = 2`, `t_fill = t_wb = 20`.
   Decomposed:
   - **cmd→miss = 1.** The registered coalescing→cache command edge — as the
     reference assumed. ✅
   - **miss→fill = 18 = `MEM_LATENCY + 1`, not `+2`.** The reference modelled the
     cache↔memory boundary as *two* registered wrapper cycles (a submit→admit
     edge **and** a response-read edge). Only **one** wrapper cycle is actually
     present. **Judgment call / residual ambiguity:** this harness measures the
     *net* (one wrapper cycle); it cannot, by itself, attribute that single
     cycle to the submit→admit edge vs. the response-read edge — both hypotheses
     ("17 counted from admit, response consumed same cycle" and "17 counted from
     submit, response read one cycle late") produce the identical net of
     `MEM_LATENCY + 1`. Distinguishing them would require instrumenting the
     memory interface's `in_flight_` admission cycle directly. The **net is
     firm**; the sub-edge attribution is the one memory boundary that remains
     genuinely unobservable from outside the interface.
   - **fill→gather-raises-writeback = 0.** The reference inserted a registered
     edge between "fill fills the 32nd slot" and "gather raises its writeback."
     There is none: the cache's fill extraction and the gather buffer's
     `current_has_result` assertion land in the **same cache cycle** (both
     committed at that cycle's boundary). The `+1` the reference attributed here
     actually belongs to the **gather→writeback-arbiter** edge, which lives in
     the full pipeline (and is absent from this arbiter-less harness). C1 shows
     the same fact from the hit side: cmd→gather-raises = 1, not the
     hand-estimated 2.
   Net effect: a coalesced miss's `cmd → gather-raises-writeback` is
   `MEM_LATENCY + 2` (measured 19), and the reference's original `C+20`/`C+21`
   fill/writeback rows were each 1 cycle high. P5 is corrected accordingly.
5. **Addr-gen → FIFO → coalescing handoff (D1).** **NOT separately isolated.**
   The harness starts its cycle clock at the coalescing command (it injects via
   the addr-gen FIFO and counts from `t_cmd`), so it does not pin the
   issue→cmd front transit. The full-pipeline D1 latency (24) is consistent with
   the corrected subsystem latency; the issue→cmd portion (~5 cycles: opcoll +
   addr-gen + FIFO + coalescing pickup) is not individually contracted here.
6. **Fixed-backend write-completion latency (C5).** **PARTLY COVERED; the
   pin half is RETIRED.** The harness confirms the store-hit write-through path
   (write-buffer entry queued, no gather use, external write drained) — that part
   stands. The other half of this item used to be the write-ack **pin**'s release
   cycle, and under write-through + no-write-allocate that mechanism no longer
   exists: a write-through pins nothing (§5.3.1), the only pin is the chain pin
   (C4a/C4b), and the write-completion channel carries no cache-side accounting
   at all (§5.3.3). The residual ambiguity is narrower than before and purely
   backend-side: the spec fixes no write-completion latency for the `fixed`
   backend (§5.6 pins `external_memory_latency_cycles` for *reads*; §5.6.1's
   simulator note gives DRAMSim3 an explicit `dramsim3_write_commit_latency_tck`
   and gives the `fixed` backend nothing). Since nothing in the cache observes the
   completion, this is unobservable except through kernel-completion timing (G2)
   — where it is already tagged spot. **Flagged, not resolved.**

   **New in the same area: the read-ordering screen's granularity (C5c).** Whether
   §5.3.2's screen defers the read *submission* alone or the whole miss command is
   not stated; the reference fixes the submission-only reading and records the two
   observables that distinguish them (MSHR occupancy on the held cycle, and what a
   second same-line access finds the next cycle). **Open.**

   **And: the coalescer's entry-to-entry turnaround (C5c).** §5.2 does not say
   whether the first line request of the next FIFO entry can be staged on the cycle
   after the previous entry's last request was accepted. It decides whether a
   minimal store→load pair lands inside the screen's one-cycle window at all —
   i.e. whether `read_screen_hold_cycles` reads 1 or 0 — without touching the
   §5.4 ordering guarantee either way. **Open**, and the reason C5c splits its
   observables into a flag-robust list and a flag-conditional one.

   **And: written-around-store counter attribution (C5b).** Whether a store miss
   that allocates and fetches nothing increments the cache miss counter is not
   stated; the reference takes the tag-verdict reading. **Open.**
7. **MSHR free → reuse +1 (C6).** **COVERED + a test-only judgment call
   surfaced.** Exhaustion behavior (5 distinct lines, 4 MSHRs → 5th miss stalls
   `MSHR_FULL`) matched, with exactly 5 external reads. **Judgment call:** the
   *address layout* is itself a memory-subsystem variable — a first attempt used
   a `(i % 5) * LINE_SIZE * 1000` stride, which aliases line 0 (`addr 0`) and
   line 4 (`addr 512000`) into the **same direct-mapped set** (set =
   `(addr/128) mod 32`; both land in set 0). Line 4 then conflict-evicts line 0
   and a later same-line lane re-fetches, yielding **6** external reads — a real
   cache behavior, but an artifact of the chosen addresses rather than a sim
   divergence. Using `(i % 5) * LINE_SIZE` (sets 0–4, no aliasing) isolates pure
   exhaustion and gives the expected 5. The pre-existing
   `test_cache_mshr_merging` ("MSHRFile slot freed this cycle not reusable until
   next") pins the registered free→reuse `+1`.
8. **Tensor orchestrator: FIFO-accept/SMEM-request intra-unit timing, and the
   accept→grant→fill-decision hop count (E1/E6).** **MATCHED — but re-derived
   after the fact once, so held at "consistent" rather than "resolved by
   measurement".** Two links in the E1/E6 chain are flagged: (E-a) whether
   the orchestrator's own SMEM-request/fill logic can observe a FIFO entry
   the same cycle `accept()` pushes it, or only from the following
   (registered-FIFO-visible) cycle, and (E-b) whether the acquire cycle §5.7
   counts in the ownership window is the cycle the grant is staged (one
   registered hop to the fill decision) or the cycle it is committed
   (two hops). The reference fixes both to the "same intra-unit pass" /
   "two hops" reading (§ Group E preamble). Note what a matching completion
   cycle can and cannot settle: the two flags shift the chain in opposite
   directions, so only their **sum** — `FIFO accept → fill decision =
   2 registered hops` — is observable. The split between them stays open. The
   `decision → first read` hop that follows is *not* in that ambiguity: §4.6.1
   states the decide/act split in prose, so it is pinned.

   *History, stated plainly because the doc's clean-room rule requires it.*
   The original derivation predated the operand staging buffer: the array
   streamed straight from the scratchpad, the flagged hop was
   grant→*stream*-start (spec text at the time: "streams start the cycle
   after the grant commits", since deleted), and the derived completion was
   **40**, which `sim/tests/test_reference_traces.cpp`'s `RefTrace E1`
   measured exactly, blind and with no adjustment. The staging buffer
   (§4.6.1) then inserted a 4-cycle fill ahead of the stream and moved
   ownership to the fill window (§5.7), so E1/E5/E6 were **re-derived**
   against the current spec text: fill `7..10`, `S = 11`, completion
   **44**. Two later §4.6.1 constant changes then shifted that completion
   again without touching a hop — `L` 17 → 35 (2026-07-30, the RTL column-flow
   traversal plus the 3-stage MAC), then `+ tmem_rmw_pipeline_depth` (the
   accumulate read-modify-write behind the array) — landing on **65**. The
   RTL timing campaign then added the array's beat-bus input stage (`L`
   35 → 36) and, uniquely among these changes, one genuine extra *hop*: the
   fill's decide/act split, which separates the decision from its first read
   and moves residency (not admission) one cycle later. Together those land on
   **67**, which is what `RefTrace E1` asserts today, with `RefTrace E2`/`E3`
   (doc E4/E5) chaining off the same `C` at `C+4 = 71`. That agreement is
   real but was *not* obtained blind, so flags E-a and E-b are recorded as
   **consistent with the simulator**, not as independently resolved by it;
   the original blind match on the pre-buffer chain remains the stronger
   evidence for the hop count itself, which the re-derivation carries over
   unchanged. E6's `tensor_stream_smem_blocked_cycles == 6` cross-check is
   invariant to E-b (it pins the window's width, not its placement). A second,
   unit-level arm's-length corroborator exists for the shape of the chain:
   `sim/tests/test_tensor_stage_buffer.cpp`'s start-gate and grant-window
   cases work the same `accept → +2 → decide → 4 reads → stream start` offset
   and the same 6-cycle grant window on a directly-ticked orchestrator fixture,
   and additionally pin the negative — the grant is released while the tile
   is still streaming and the op still in flight, not because the work
   finished.
   The counter-decrement-visibility rule reused in E4/E5 (`C+1`) was
   already independently corroborated by the pre-existing
   `twait_release_cycle == completion + 1` convention in
   `test_tensor_orchestrator.cpp`/`test_twait_interlock.cpp`.

### Residual open items

1. **Attribution of the single `miss→fill` wrapper cycle** to submit-vs-admit vs.
   response-read (item 2/3 above). The net is pinned; splitting it needs memory-
   interface `in_flight_` instrumentation, which neither the public accessors nor
   the contract currently expose. This one is a *measurement* limit, not a spec
   silence.
2. **Read-ordering screen granularity** — submission-only vs. whole-command defer
   (C5c). A spec silence, distinguishable by MSHR occupancy on the held cycle.
3. **Coalescer entry-to-entry turnaround** (C5c). A spec silence that decides
   whether a minimal store→load pair falls inside the screen's one-cycle window;
   it moves the counter, never the ordering guarantee.
4. **Written-around-store counter attribution** (C5b). A spec silence about
   counter definitions, not about timing.
5. **`fixed`-backend write-completion latency** (C5/G2). A spec silence with no
   cache-side observable, reachable only through kernel-completion timing.

Items 2–5 arrived with the no-write-allocate policy change; the load-side
scenarios (C1/C2/C3/C6) are unaffected by it and remain measured.
