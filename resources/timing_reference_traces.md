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
| `multiply_pipeline_stages` (`STAGES`) | 4 | §4.6 |
| `DIVIDE_LATENCY` (max iterations per lane-group; early-out; 4-lane narrow datapath, 8 sequential groups; decoupled compute/writeback) | 32 | §4.6 |
| `SFU_OCCUPANCY` (raw `TLOOKUP` and PWL `SFU` alike; `ceil(32/num_sfu_lanes)` drain groups + the 8-stage lane pipeline, at the default 2 lanes) | 24 | §2.3.4, §4.6 |
| `external_memory_latency_cycles` (backend `fixed`) | 17 | §5.6 |
| cache line / policy | 128 B, direct-mapped, write-through + **no-write-allocate (write-around)**; read misses allocate, store misses allocate only as secondaries onto an in-flight same-line fill | §5.3 |
| MSHRs | 4 | §5.3.1 |
| `line_port_beat_lanes` | Group C: 32 with `l1_banked_line_port = false` — the degenerate one-beat anchor. Group D: the shipped banked quarter port, 8 lanes/beat. See the pin note below | §5.3, §5.3.1 |
| `num_ldst_units` | 8 → addr-gen walk `ceil(32/8)=4` beats; the AGU accepts one entry every 4 cycles (its drain cycle runs in a rank of its own) | §4.3, §5.1 |
| instruction-buffer depth | 3 | §4.2 |
| front end | three registered edges from the image's address to the buffer (fetch register, decode rank, buffer); the ALU's redirect and the ECALL retirement registered ONCE at the front end's boundary and applied the cycle after; sequential prefetch with squash; the capacity gate reads **committed** buffer occupancy | §4.2 |
| issue stage | three ranks — **ELIG** (the evaluation that judges every warp's candidate from committed state plus the pick in flight), **SELECT** (the round-robin pick over the registered verdicts ANDed with the live terms: residency, the barrier planes, the branch shadow, the `TMEMRD` parity gate, the buffer being empty now; the pop and every issue-side side effect land here), **ACT** (publishes the picked record onto the issue face). The face stands the cycle after ACT and the unit accepts the cycle after that | §4.3, §4.7 |
| warp size | 32 lanes | §3 |

Registers `x1`–`x6` are preloaded kernel arguments and `x7`–`x31 = 0` at launch
(§6.3); none are scoreboard-pending at launch.

**Line-port pin.** The lane↔line network's phased beat count `N` is the one
configuration term the memory schedules carry, and the two memory groups are
derived at the two pins their subjects run:

- **Group C** (subsystem-direct) is derived at the degenerate **one-beat
  anchor** — the unconditional whole-line port at `line_port_beat_lanes = 32`
  (`l1_banked_line_port = false`), where every operation's `N` is **1**
  (§5.3.1 *Port model*) and a crossing's effect lands on the single beat it is
  granted.
- **Group D** (through the full pipe) is derived at the shipped **banked
  quarter port** — 8 lanes/beat against one of the line's four 32-byte
  quarters, beats formed by §5.3's fixed phased walk, so a crossing costs
  `N = Σ_p max(1, quarters touched by phase p)` with `N ∈ [4, 16]`. Every trace
  here uses a quarter-aligned unit-stride warp, which puts each lane phase
  inside exactly one quarter and therefore costs the walk's **four-beat floor,
  `N = 4`**. A fill is always exactly four beats at this pin, one at the other.

Converting a trace between the pins is substitution, not re-derivation. `N`
enters §5.3's schedule in exactly three places — a crossing's result lands at
`grant + N + 3`, a store's write record is staged at `grant + N + 4`, and a
fill's install completes at `grant + N_fill + 3` — plus the client-face
cadence, `max(6, N)` for any port-consuming command, load or store (the face's
own six-cycle recurrence, bounded below by the port's `N`-cycle regrant). Every
other constant in P5 is `N`-independent. A request whose lanes straddle a quarter
within one phase costs more, up to the 16-beat dense worst case; no trace here
uses one, and the per-shape charge is pinned at unit level by
`sim/tests/test_l1_bank_cost.cpp` (the walk's own beat count) and
`sim/tests/test_line_port_beats.cpp` (the charge, the grant cadence, and the
FILL > secondary drain > HIT regrant priority) rather than re-derived per trace.

---

## Derived timing primitives

These are the foundation. Audit them first — every table is built on them.

### P1 — First-issue cycle (clean single-warp launch) and the ELIG anchor

**The anchor.** Every absolute cycle in this document is anchored on an
instruction's **evaluation cycle `E`** — the cycle §4.3's ELIG rank judges it
as a candidate. The issue stage is three ranks deep, so a candidate judged at
`E` is picked at `E+1` (SELECT: the pop, the functional execute, the scoreboard
set, the counters and `total_instructions_issued` all land here), published at
`E+2` (ACT), stands on the issue face at `E+3` (the operand collector reads it
there, and the `ISSUE` boundary-trace record carries this cycle), and is
accepted by its unit at `E+4` — the cycle a `WritebackEntry` stamps as
`issue_cycle`:

```
E      ELIG    the scan judges the candidate (committed state + the pick in flight)
E+1    SELECT  the pick: pop, execute, scoreboard set, counters, issued total
E+2    ACT     the picked record is published
E+3    face    current_output() stands; operand collect; the ISSUE trace record
E+4    accept  the unit takes it — the stamped issue_cycle (opcol at E+3)
```

"Issues at `E`" throughout this document means "is judged at ELIG `E`"; the
stamped `issue_cycle` is always `E+4`, and every §4.7 offset is measured from
`E`. Issue *differences* between two ops are therefore ELIG differences, and
the stamped span `commit − issue_cycle` is the datapath depth measured from
the unit's accept (ALU 4), unchanged by how deep the issue stage is.

**The clean launch.** Fetch I0 @1; the word stands in the fetch register @2
and loads the decode rank; the rank pushes @3 (buffer occupant committed at
end of cycle 3); the buffer holds I0 @4 and the ELIG rank judges it that
cycle — three registered edges from the image's address to the buffer (§4.2)
— so I0's `E = 4`: picked @5, published @6, on the face @7, accepted @**8**
(stamped `issue_cycle` 8). The first `ISSUE` face record is at cycle 7.

**Steady-state cadence of a lone streaming warp.** The frontend delivers one
decoded instruction per cycle, capped per warp by §4.2's capacity gate at
depth 3, which counts the buffer's **committed** occupancy plus the two
in-flight slots (fetch register, decode rank) and refuses a fetch when that
count reaches 3. The pop lands at the SELECT edge — one cycle after the ELIG
that judged the entry — so the head the scan judges at `E` is still counted
by the gate during `E` **and** `E+1`. Walking the gate by hand for
back-to-back independent ops:

| Cycle | fetch register / decode rank / buffer (committed) | gate count | fetch | ELIG |
|---|---|---|---|---|
| 1–3 | — | 0, 1, 2 | I0, I1, I2 | — |
| 4 | I2 / I1 / {I0} | 3 | closed | I0 |
| 5 | — / I2 / {I0, I1} (I0's pop lands at this edge) | 3 | closed | I1 |
| 6 | — / — / {I1, I2} | 2 | I3 | I2 |
| 7 | I3 / — / {I2} | 2 | I4 | — |
| 8 | I4 / I3 / {} | 2 | I5 | — |
| 9 | I5 / I4 / {I3} | 3 | closed | I3 |
| 10 | — / I5 / {I3, I4} | 3 | closed | I4 |
| 11 | — / — / {I4, I5} | 2 | I6 | I5 |

The gate closes for **two** cycles per period (the judged head is still
committed occupancy on its pick cycle), so a lone warp fetches three words,
idles two, and issues **3 of every 5 cycles**: ELIG @4, @5, @6, @9, @10, @11,
@14, … — faces @7, @8, @9, @12, @13, @14, … and stamps @8, @9, @10, @13, @14,
@15, @18, …. With two or more ready warps the stage issues 1/cycle. Where a
scenario's own instruction count is short enough not to reach the fourth
slot, or a shadow/RAW wait re-fills the buffer, the naive +1 spacing holds:
the fourth op of a run lands at `E+5` of the first, not `E+3`.

### P2 — Issue → writeback-arbiter-consume offset

For an op judged at ELIG cycle `E`:

```
arbiter_consume(E) = E + 4 + ExecLatency
    ExecLatency = 4 (ALU, CSR reads) | 24 (TLOOKUP / SFU)
        ALU: a FOUR-STAGE fully pipelined unit (spec sec 4.6) — EX0 (operand
        /control broadcast rank), EX1 (lane compute: every result candidate
        and every raw compare), EX2 (select + reduce), EX3 (branch/JOIN
        resolution and the result buffer). The four stages are pipeline
        DEPTH, not spacing: one op is accepted every cycle with four in
        flight, so back-to-back independent ALU ops still issue 1/cycle and
        retire 1/cycle.
        MUL: STAGES + (ceil(32/LANES) - 1). The multiply unit is
        num_multiply_lanes wide (spec sec 4.4, default 4); a warp drains
        through its front end in ceil(32/LANES) groups, the last entering the
        STAGES-deep pipeline (groups - 1) cycles after accept. Default
        STAGES=4 (the lane multiplier's three registers plus the result
        rank, sec 4.6), LANES=4 -> ExecLatency = 4 + 7 = 11. Consecutive MULs also
        issue at most once per ceil(32/LANES) = 8 cycles (spec sec 4.3).
    DIV is DECOUPLED compute/writeback on a NARROW datapath (§4.6): the
        warp's 32 lanes drain through 4 iterative lanes in 8 sequential
        lane-groups. Each group with an active lane charges INIT + k_g +
        FIXUP cycles, where k_g (leading-zero-skip early-out) = clamp(max
        over the group's active lanes of (msb(|dividend|) + 1), 1, 32),
        divisor-independent; dividend==0 -> 1; groups with no active lane are
        skipped. The per-warp COMPUTE count is K = Σ over active groups of
        (k_g + 2); a UNIFORM fully-active warp with per-lane count k gives
        K = 8·(k+2), worst case (any 32-significant-bit dividend, e.g.
        INT_MIN) K = 272. Compute occupancy is K + 2 (the accept/face cycle
        and the operand SELECT cycle), and the finished rank then traverses
        the divide's single PUSH completion stage (§4.6) into its ONE
        completion slot. The divide reserves a worst-case writeback slot at
        E + (272 + 7) = E + 279, but drains its completion slot
        OPPORTUNISTICALLY into any idle writeback cycle; the unit stays BUSY
        until the drain (no completion overlap). With a SINGLE warp / idle
        port, the opportunistic drain lands at the first cycle the slot is
        occupied = E + 7 + K (the same observable as a variable
        arbiter-consume), so for those traces ExecLatency = K + 3. For the
        WORST case K=272 there is no opportunistic window: the result is DUE
        at its reserved slot the moment it appears, draining at E + 279
        (= E + 7 + 272), i.e. ExecLatency = 275 either way.
```

Cycle positions: ELIG @E → SELECT @E+1 → ACT @E+2 → face / operand-collect
@E+3 → unit input @E+4 → execute → arbiter consumes the result per the
formula. On the ALU the execute span is itself four cycles, so the chain reads
ELIG @E → pick @E+1 → ACT @E+2 → operand-collect @E+3 → **EX0 @E+4** (the
accept, the stamped `issue_cycle`) → **EX1 @E+5** → **EX2 @E+6** →
**EX3 @E+7** (resolution, redirect assertion, `JOIN` outcome consumption) →
**arbiter consumes @E+8**. This reproduces the spec's offset table (§4.7)
exactly:

| Unit | Spec offset (§4.7), from ELIG | `4 + ExecLatency` | from the stamp (`E+4`) |
|---|---|---|---|
| ALU / CSR (also `TMEMRD`) | 8 | 4+4 | 4 |
| Multiply | STAGES + 4 + (groups−1) = 15 | 4+11 | 11 |
| Divide (reserved slot at E+279; opportunistic early drain) | 279 (reserved); actual = 7 + K | 4 + (K + 3) (worst 279) | K + 3 |
| TLOOKUP / SFU | 28 | 4+24 | 24 |
| SHLD, reserved fast path (§4.3, §5.1, §5.7) | **14** is the bitmap slot claimed; the completion lands at **16** = 4 (ELIG→accept) + 5 (addr-gen walk + drain) + 2 (push, admission) + (1 BRAM + 3 fast-load service) + 1 (present) | — | 12 |

The `SHLD` row is derived from §5.1's and §5.7's schedules rather than from
`4 + ExecLatency`: ELIG @`E` → LD/ST accept @`E+4` → the AGU's walk
occupies `E+4..E+8` (four beats and the drain cycle of its two-rank walk,
§5.1's occupancy `ceil(32/8) + 1 = 5`) → the completed entry is pushed
into `shared_mem_fifo_` @`E+9` and is head-visible @`E+10` → §5.7's
admission rule (poppable at push + 2) puts the pop @`E+11` → a fast load's
`n = PHASES + 1 = 3` service cycles plus the 1-cycle BRAM latency → the
result first presented @`t + n + 2 = E+16`. The bitmap slot a reservable
`SHLD` claims is `E+14` (§4.3), **two cycles ahead of that natural
completion**: the slot is what the bitmap excludes fixed writebacks from, not
where the result lands, so the completion is presented at `E+16` and preempts
like any LDST-typed source (D2, §4.7). The unit holds nothing, so a
writeback-stall freeze elapsing anywhere inside `[E, E+16)` — the bitmap
freezes, the scratchpad does not — lands the completion one logical cycle
early per frozen cycle.

Four registered forward edges on the issue path (`ELIG→SELECT→ACT→face→accept`,
the operand collector's single cycle being one of them) plus the unit→arbiter
edge; the unit's own internal stage boundaries contribute the remainder (§4.7,
timing_discipline row 7). For the ALU that remainder is exactly the three
boundaries EX0→EX1→EX2→EX3, which is the whole of its offset `8 = 4 + 3 + 1`.
Measured from the unit's accept the datapath depths are what they are on any
issue-stage depth: ALU 4, multiply `STAGES + (groups − 1)`, SFU its
occupancy, divide `K + 3`. `TMMA`/`TMEMLD`/`TMEMZ` present **no** entry here — they are off-arbiter
(§4.6.1, §4.7) and their completion timing is governed entirely by the tensor
orchestrator's own schedule, not this table. See Group E below. `TMEMRD` is the
one TMEM-adjacent op that *does* retire through this table, as an ordinary
ALU-path op (§4.7) — see E4.

**Which constants carry evidence.** §4.6/§4.7 specify a **4-stage, fully
pipelined** ALU (EX0/EX1/EX2/EX3) with branch resolution in EX3, and a
three-rank issue stage (§4.3) whose four issue-path edges are the `+4` in every
row above. P2, P3's producer gaps, P4's resolve cycle and every scenario
downstream of them are derived with those constants — the arithmetic done from
the primitives, not transcribed from the simulator. Per this document's
clean-room discipline that makes them a derivation against the spec, not
independent evidence for the constants: the constants' evidence is the RTL
datapath's stage count (§4.6) and the RTL issue stage's rank count (§4.3).
Throughput is untouched (1 op/cycle), so nothing that depends on ALU *rate*
rather than ALU *depth* moves.

### P3 — Scoreboard set/clear visibility (§4.7, §8)

- `set_pending(rd)` — staged by the SELECT rank at the pick `E+1`, committed
  end of `E+1`, **visible to the ELIG scan from `E+2`**. The ELIG rank that
  runs concurrently with the pick already folds the pick's own set into its
  judgement of the same warp's next entry, so a same-warp dependent is never
  judged eligible against a stale plane.
- `clear_pending(rd)` — the arbiter consumes the result at `G =
  arbiter_consume(E)`; its decision registers into the committed writeback
  pulse that stands during `G+1`; the double-buffered scoreboard clears the
  bit in its next buffer during `G+1` and commits it at the end of that
  cycle, so the clear is **visible to the ELIG scan from `G+2`** (§4.7 —
  cleared on *commit* through two registered edges, not when the unit buffer
  becomes valid).
- ⇒ A dependent (RAW **or** WAW) op is judged eligible at
  `clear_visible = arbiter_consume(E) + 2 = E + 6 + ExecLatency`, and (single
  warp, nothing else competing) issues at that ELIG: picked at `+3`, on the
  face at `+5`, stamped at `+6` past the consume. For an **ALU producer** that
  is `E + 10` (`E+8` consume, `+2` clear visibility) — the same-warp RAW/WAW
  gap through the scoreboard, and the ELIG-to-ELIG distance the stamped
  `issue_cycle`s reproduce (stamps 10 apart). For a **MUL producer** it is
  `E + 17`; for a **DIV producer** `E + 9 + K` (worst case `E + 281`).

The scoreboard tracks **RAW** (source pending) and **WAW** (destination
pending). It does **not** track WAR (§8). `x0` is never tracked (§7).

### P4 — Branch resolution / redirect (§4.2, §4.3; rows 5/12/17)

A branch/JAL/JALR judged at ELIG `T` is picked at `T+1`, and the pick sets
`branch_in_flight` (a per-warp bit the SELECT rank reads **live** — it is not
an ELIG term — so it is seen set from the SELECT at `T+2`; the warp cannot be
picked while it is set). Resolution is the ALU's **final** pipeline stage, EX3
(§4.2, §4.6), which is **seven cycles after the ELIG** — ELIG @T → pick @T+1 →
ACT @T+2 → operand collect @T+3 → EX0 @T+4 → EX1 @T+5 → EX2 @T+6 → EX3
@**T+7**. The `RedirectRequest` is asserted from EX3 as a
**combinational-backward** wire; the front end registers it **once** at its
boundary (§4.2 misprediction step 1) and applies it the cycle after.

- **Correct prediction:** the ALU clears the shadow @T+7 (REGISTERED → the
  SELECT at T+8 sees it clear). No flush. The word behind the branch is
  judged by the ELIG rank regardless of the shadow — at ELIG `T+7` it holds a
  verdict already — so the SELECT at `T+8` picks it the first cycle the
  shadow reads clear: **the shadow instruction's `E` is `T+7`**, its pick
  `T+8`, its stamp `T+11`. The warp is refused at the SELECTs `T+2 … T+7`
  (six cycles). `branch_flushes += 0`. A correct-resolve spacing is therefore
  **7** ELIG-to-ELIG, one less than a re-judgement would cost, because the
  shadow is consumed live by the pick rather than by the scan.
- **Misprediction:** the redirect is registered @T+7 and applied @T+8 —
  instruction buffer flushed at that edge, PC ← actual next PC, the word
  standing in the fetch register doomed, and the shadow bit cleared *by fetch*
  (visible @T+9; the SELECTs from `T+9` find the buffer empty anyway — the
  flush voids any verdict the ELIG rank registered for the discarded head).
  Redirected fetch @T+9 → fetch register @T+10 → decode rank @T+11 → buffer
  @T+12 → first correct-path ELIG @**T+12**, stamp `T+16`. `branch_flushes
  += 1`, `branch_mispredictions += 1`. The redirected warp stays in the fetch
  scan during @T+7 and @T+8 and may win either slot from its stale PC; those
  words are doomed at their arrival and cost nothing on a lone warp (it has
  nothing else to fetch).

The redirect-application, refetch, decode and re-issue distances *after* the
resolve are fixed by the front end alone; every branch-resolve-dependent
distance in this document therefore decomposes as the ELIG→EX3 resolve span
(the four issue-path edges plus the ALU's three internal boundaries, §4.3/§4.6)
plus that fixed five-cycle front-end tail (registered apply, fetch, fetch
register, decode rank, buffer).

Static policy (§4.2): backward conditional = taken; forward conditional =
not-taken; `JAL` = taken to `PC+imm` (always correct); `JALR` = predicted
fall-through `PC+4` (always mispredicted).

### P5 — Memory edge accounting, `fixed` backend (§5.1–§5.6.1; rows 9/10/11/15)

The memory path's cycle schedule is stated normatively — §5.1's walk occupancy,
§5.2's slot schedule, §5.3's controller schedule table — so most of P5 is those
tables re-expressed as edges, with two hops that live outside them (§5.2.1's
writeback request pipeline and §5.6.1's screen warm-up) added at the ends.

**Symbols.** `A` = the cycle the LD/ST unit accepts the op; `X` = the cycle the
entry's meta head becomes visible to a free coalescer slot; `C` = the cycle the
cache accepts a line request; `B` = the cycle the fill FSM takes a fetched line;
`N` = the operation's own phased beat count (`N_fill` for an install);
`W` = the cycle a crossing writes its lanes; `BEATS = ceil(WARP_SIZE /
num_ldst_units) = 4`. **A cycle name is the cycle the event's logic runs; its
committed result is readable the cycle after** (§11 Principle 7).

**P5.1 — Front end (§5.1, §5.2).**

| Cycle | Event |
|---|---|
| `A` | the LD/ST unit accepts the op (`A = E + 4` for an op judged at ELIG `E`, P2; the AGU accepts one entry every `BEATS = 4` cycles, its drain cycle running in a rank of its own, so back-to-back global LDST issues from one warp space at 4) |
| `A .. A+BEATS-1` | the beat selects, one lane slice per cycle |
| `A+BEATS` | the drain cycle — the walk's occupancy is `BEATS + 1` |
| `A+BEATS+1` | the final beat record, carrying the entry's meta, reaches the decoupling FIFO |
| `X = A+BEATS+2` | the FIFO is show-ahead, so the meta head is visible to a free slot here; the coalescer's start decision rides the same cycle |
| `X+1 .. X+BEATS` | the unload beats; the last pops the meta, seeds the residual mask and arms a load's gather claim (`busy` visible `X+BEATS+1`) |
| `X+BEATS+1` / `X+BEATS+2` | ELECT (the leader's line address registers) / MATCH (the 32 parallel compares register the group) |
| `C = X+BEATS+3` | the line request stands at the cache's client face, which is where the cache accepts it |

Cold start `A → C` = **13** cycles at `BEATS = 4`; `X → C` = **7**.

**P5.2 — What the cache does with an accepted command (§5.3, controller schedule).**

| Flow | Hops |
|---|---|
| Load hit | lookup `C`, verdict `C+2`, act `C+3`, **grant `C+4`**, lanes written **`C+N+7`**; outcome published `C+5` |
| Load miss (primary) | verdict `C+2`, **MSHR allocated `C+3`**, the primary's read published to the transport `C+4` — its screen warm-up cycle — and the read takes the wrapper face `C+5`; outcome published `C+4` |
| Store, hit or written around | **grant `C+4`**, compose taps `C+8 .. C+N+7`, **write record staged `C+N+8`**; outcome published `C+5` |
| Chained store miss | secondary allocated `C+3`, its payload columns filled over the four cycles after; drained at its chain turn; outcome published `C+4` |

The outcome channel carries **two** cycles, not one: a port-consuming command's
outcome is registered off its grant and lands at `C+5`, an allocate-only
command's off its allocate and lands at `C+4`. Nothing is allocated on the
accept cycle — a store that allocated before its verdict could not be recalled.

> **Flagged (sub-cycle).** §5.3's miss row reads "the MSHR publishes its read at
> `C+4`, which then spends the transport screen's warm-up cycle", which admits
> two placements of that cycle: the published cycle **is** the head's one
> ineligible cycle (taken here — the read takes the face at `C+5`), or the
> warm-up follows publication (the face at `C+6`, `+1` on every miss-side cycle
> in this document). The reading taken here is the one that needs no unexplained
> extra register: §5.6 stages a read slot "in one cycle and admits it to internal
> queuing the next", and the act cycle `C+3` is where the MSHR file issues, so
> `C+4` is exactly the transport-side visibility of a request staged at `C+3`.

**P5.3 — Fill and chain (§5.3, §5.3.1).** The read takes the wrapper face at
`C+5` and the `fixed` backend returns the line `MEM_LATENCY` cycles later, so

```
B = C + MEM_LATENCY + 5
```

| Cycle | Event |
|---|---|
| `B` | the fill FSM takes the line (descriptor read) |
| `B+4` | pin-defer verdict |
| `B+5` | **install granted** |
| `B+6` | the chain pin is set (early, so no competing fill is decided against a set whose install is in flight) |
| `B+8 .. B+N_fill+7` | the install's array writes, beat *b* installing quarter *b* |
| `B+N_fill+8` | the install completes and **the tag installs** |
| `B+N_fill+9` | **the primary's own GATHER replay is granted** — the install extracted nothing |
| `B+N_fill+10` | the primary's MSHR entry release is **presented** (a release rides its drain's *grant*); the file is registered, so the slot is first reusable the cycle after that |
| `B+N_fill+N+12` | the primary's **lanes are written** |

Each subsequent chain member is granted its predecessor's `N` cycles after that
predecessor's grant, lands its lanes at `grant+N+3` (load secondary) or stages
its write record at `grant+N+4` (store secondary), and has its entry's release
presented at `grant+1` and its slot reusable at `grant+2`. The chain pin rides
the last member's release. So the MSHR and pin occupancy
counters are **leading indicators of data arrival**: a set
reads pinned before it holds the tag the pin protects, and an entry reads free
while the data its drain is delivering is still inside the array's pipeline.

**P5.4 — Gather buffer → writeback (§5.2.1, §4.7).** For lanes written at `W`:

| Cycle | Event |
|---|---|
| `W` | the crossing's final beat writes the slots; completion is evaluated here |
| `W+1` | the registered completion level is **first readable**; the round-robin pick occupies this cycle |
| `W+2`, `W+3` | the value store's two-cycle read |
| `W+4` | the **writeback request stands** with its data face already stable, and the writeback arbiter consumes it that same cycle (§4.7 — an LDST-typed source is consumed on the cycle it presents) |
| `W+5` | the scoreboard clear is visible (P3) |

There is no further registered edge between the buffer and the arbiter: the
three-cycle request pipeline already contains it. **Only one request is in
flight**, so a second buffer completing meanwhile has its pick fire the cycle
after the previous request is accepted, and its own request stands three cycles
after that pick. An `x0`-destined load pays none of this — it is dropped at
`W+1`, asserting no request and consuming no writeback-port cycle.

**P5.5 — Write-through to the port (§5.3.2, §5.6).** For a record staged at `R`
(= `C+N+8` for a client store, `grant+N+4` for a store secondary):

| Cycle | Event |
|---|---|
| `R` | the compose tap stages the masked store record into the write buffer |
| `R+1` | the entry is **committed** — resident, and visible to the read-ordering screen — and its drain is staged into the transport's registered write slot (the screen's scan includes an entry whose drain was already staged this cycle) |
| `R+2` | the memory interface admits the write — the transport's command register (§5.6); the burst's first beat stands at the port on `R+3` |
| `R+5` | the burst's final beat is accepted: the write completes, and the port is free for the next record (a queued record drains on `R+6`, admitted `R+7`) |
| `R+6` | the completion is consumed; the interface reads idle from here (the RTL's `transport_idle`) |

On the `fixed` backend the only backward stall is the burst's port occupancy
(`R+2 .. R+5`), so a lone entry's residency window is exactly the one cycle
`R+1`; a stream of records drains one per **five** cycles, and the buffer
absorbs the difference between that and the cache's own record cadence.

**P5.6 — Client-face cadences (§5.2, §5.3).**

- **Within one entry**, the next group's request stands **one** cycle after the
  outcome: its ELECT/MATCH pair already ran in the SHADOW of the predecessor's
  attempt — the residual it is elected from, `residual & ~mask`, is settled from
  that attempt's MATCH edge through its outcome — so the outcome edge only
  PROMOTES the standing pair. The intra-entry cadence is therefore the cache's
  own client recurrence: **`C+6`** after a hit, **`C+5`** after an allocate-only
  miss. A scattered load whose groups all miss still turns over one cycle faster
  per group than one whose groups all hit; what changed is that the election is
  no longer the pacer at all.
- **Across entries, distinct warps**, the successor's unload and first election
  already ran underneath the incumbent, so it is accepted the cycle after the
  incumbent's retire (`grant+1 = C+5`, or `allocate+1 = C+4`) or at the client
  face's own cadence — `max(6, N)` port-consuming, load and store alike (the
  two-record write path: a record occupies a slot for `N+5` cycles and the two
  slots sustain one per `ceil((N+5)/2)`, at or under that cadence at every `N`,
  so the record path does not set a store's period), `5` allocate-only —
  whichever is later. Banked pin: **6 / 6 / 5**. One-beat anchor: **5 / 5 / 5**.
- **Consecutive entries of the same warp** serialize at **12**: the whole
  turnaround stacks on the attempt window (outcome `C+5`, then `BEATS` unload
  beats, ELECT, MATCH and the command edge).

> **Flagged (rate formula below the design point).** §5.3's sustained rates are
> stated as `N`-linear formulas calibrated at the shipped four-beat geometry. At
> the one-beat anchor `N+2 = 3` falls under the attempt pipeline itself
> (accept → grant is 4, outcome is grant + 1), and the spec does not say which
> binds. This reference takes the pipeline as the floor, as tabled above.

**Composites** (`MEM_LATENCY = 17`), measured from the cache's accept cycle `C`:

| Quantity | General | one-beat (`N=1`) | banked (`N=4`) |
|---|---|---|---|
| coalesced hit, cmd → lanes written | `N+7` | 8 | 11 |
| coalesced hit, cmd → writeback request | `N+11` | 12 | 15 |
| coalesced miss, cmd → `B` | `MEM_LATENCY+5` | 22 | 22 |
| coalesced miss, cmd → lanes written | `MEM_LATENCY+17+N_fill+N` | 36 | 42 |
| coalesced miss, cmd → writeback request | `MEM_LATENCY+21+N_fill+N` | 40 | 46 |
| store, cmd → write-through staged at the port | `N+9` | 10 | 13 |

The miss's `MEM_LATENCY`-independent overhead is **`21 + N_fill + N`** cycles,
of which 5 are ahead of the backend (allocate, publish, warm-up) and the rest
are the install/replay split: a fill installs the line and **extracts nothing**,
so every waiting lane is served by a second, ordinary read of the installed row.

---

## Group A — Scoreboard conflicts

### A1 — RAW, ALU → ALU *(exact)*

```
I0: ADD x5, x1, x2     # writes x5
I1: ADD x6, x5, x3     # reads x5  (RAW)
```

`ExecLatency(ALU)=4` (EX0/EX1/EX2/EX3). I0 `E=4` (P1): picked @5 (`set x5`
committed end of 5, visible @6); `arbiter_consume=4+4+4=12`; `clear x5`
visible to the scan @14 (P3). I1 is buffered @5 and is first judged at ELIG
@5 — with I0's set already folded in — and sees x5 pending @5…@13 → stalls;
judged eligible @**14**, picked @15, accepted @18.

| Cycle | Fetch | Register → rank → buf | ELIG | SELECT / ACT | Face / opcoll | ALU pipe | Arbiter | Scoreboard |
|---|---|---|---|---|---|---|---|---|
| 1 | I0 | — | — | — | — | — | — | — |
| 2 | I1 | I0 in the fetch register | — | — | — | — | — | — |
| 3 | I2 | I0 in the rank → buf; I1 in the register | — | — | — | — | — | — |
| 4 | — (gate closed) | I1 in the rank → buf | **I0** eligible | — | — | — | — | — |
| 5 | — | — | I1: RAW (I0's set folded in) | **pick I0** | — | — | — | set x5 (vis 6) |
| 6 | — | — | I1: RAW | ACT I0 | — | — | — | x5 pending |
| 7 | — | — | I1: RAW | — | I0 on the face; opcoll | — | — | x5 pending |
| 8 | — | — | I1: RAW | — | — | I0 EX0 (stamp 8) | — | x5 pending |
| 9 | — | — | I1: RAW | — | — | I0 EX1 | — | x5 pending |
| 10 | — | — | I1: RAW | — | — | I0 EX2 | — | x5 pending |
| 11 | — | — | I1: RAW | — | — | I0 EX3 | — | x5 pending |
| 12 | — | — | I1: RAW | — | — | — | I0 → WB (consume); pulse registers | x5 pending |
| 13 | — | — | I1: RAW | — | — | — | committed pulse stands | clear x5 staged (vis 14) |
| 14 | — | — | **I1** eligible | — | — | — | — | x5 clear |
| 15 | — | — | — | **pick I1** | — | — | — | set x6 (vis 16) |
| 16 | — | — | — | ACT I1 | — | — | — | |
| 17 | — | — | — | — | I1 on the face; opcoll | — | — | |
| 18–21 | — | — | — | — | — | I1 EX0/EX1/EX2/EX3 (stamp 18) | — | |
| 22 | — | — | — | — | — | — | I1 → WB; clear x6 (vis 24) | |

**Observables:** I1 `E` = 14 (stamped `issue_cycle` 18 against I0's 8 — 10
apart); RAW stall = 9 refused evaluations (@5–@13); `total_instructions_issued`
= 2 from the pick @15. Committed `CycleTraceSnapshot`: warp rests on a
scoreboard/RAW reason at the SELECTs @6–@14 (a stall is attributed at the
SELECT that consumes the refusing verdict, one cycle after the ELIG that
judged it).

### A2 — RAW, MUL → ALU *(exact)*

```
I0: MUL x5, x1, x2
I1: ADD x6, x5, x3     # RAW
```

`ExecLatency(MUL) = STAGES + (ceil(32/LANES) - 1) = 4 + 7 = 11`. I0 `E=4`;
`arbiter_consume=4+4+11=19`; `clear x5` visible @21. I1 issues at ELIG
@**21** (stamp 25). (The 4-lane front end drains the warp over unit cycles
8–15; the last group exits the 4-stage pipeline @18; result consumed @19.)

**Observables:** I1 `E` = 21; stamps 17 apart; RAW stall = 16 refused
evaluations; per-unit MUL count = 1.

### A3 — RAW, DIV → ALU *(exact)*

```
I0: DIV x5, x1, x2     # x1 = INT_MIN (0x80000000), x2 = 1  -> 32 iterations/group
I1: ADD x6, x5, x3     # RAW
```

Divide is decoupled compute/writeback on the 4-lane narrow datapath (§4.6);
this trace pins `x1=INT_MIN, x2=1` so every lane's dividend has 32 significant
bits and each of the 8 lane-groups computes its **worst case** of 32
iterations (`msb(|INT_MIN|)=31` → `31+1=32`, divisor-independent):
`K = 8·(32+2) = 272`. Hand-derivation (I0 at ELIG @4):

- accept @8 (ELIG @4 → pick @5 → ACT @6 → opcoll @7 → unit @8); the face
  and SELECT cycles and the 8-group INIT/iteration/FIXUP schedule span
  @8–@281 (K+2 = 274 cycles), the PUSH completion stage follows @282, and
  the slot load is committed at end of @282 — the arbiter, reading committed
  state, sees the slot occupied @283.
- For the worst case there is **no opportunistic window**: the reserved slot
  is `E + 279 = 283`, and the result's deadline has arrived the moment it
  appears, so it is **due** @283 and drains at its reserved slot @283
  (`arbiter_consume = 4 + 4 + 275 = 283`).
- `clear x5` visible @285. I1 issues at ELIG @**285** (stamp 289).

With a smaller dividend the result finishes earlier and drains
**opportunistically** into the idle port, so the RAW stall shrinks
proportionally (see A4, where dividend `10` → 4 iterations per group, `K=48`,
and the opportunistic drain lands at `E+7+48`).

**Observables:** I1 `E` = 285; stamps 281 apart (`K + 9`); RAW stall = 280
refused evaluations; per-unit DIV count = 1.

### A4 — WAW, asymmetric latency *(exact)*

```
I0: DIV x5, x1, x2     # x1 = 10, x2 = 2  -> 4 iterations/group (variable early-out)
I1: ADD x5, x3, x4     # independent sources, same destination x5  (WAW)
```

`10/2`: `msb(|10|)=3` → `3+1=4` iterations in each of the 8 lane-groups
(divisor-independent), `K = 8·(4+2) = 48`. Hand-derivation (I0 at ELIG @4,
decoupled compute/writeback §4.6):

- accept @8; the face and SELECT cycles and the group schedule span @8–@57
  (K+2 = 50 cycles), the PUSH completion stage follows @58, and the slot load
  is committed at end of @58, so the arbiter sees the slot occupied @59.
- The reserved slot is `E + 279 = 283`, far away, so the result is NOT
  yet due @59. But the writeback port is **idle** (single warp; the dependent
  ADD is WAW-stalled on x5, ECALL writes nothing), so the arbiter
  **opportunistically drains** the slot @59 — the earliest cycle it is
  occupied. This is `arbiter_consume = 4 + 4 + 51 = 59 = E + 7 + K`.
- `set x5` visible @6; `clear x5` visible @61. I1's sources `x3,x4` are not
  pending, **but its destination `x5` is pending** (WAW), so issue is held until
  x5 clears: I1 issues at ELIG @**61** (stamp 65; not @5).

**Why it matters (§4.6, §8):** without the WAW guard the ALU `ADD` would be
judged eligible @5 and reserve `arbiter_consume(5)=13`, while the divide's
opportunistic drain is first ready at `E+7+K` — and the group schedule's
floor (`K ≥ 24` for any fully-active warp) puts that at `35` or later, after
@13 for **every** dividend, so §4.7's priority lattice gives the *reserved*
fixed writeback the port — the `ADD` would write x5 first and the `DIV`
drain behind it, the two writes retiring **out of program order** and
corrupting x5. The scoreboard's destination check prevents the second writer
from issuing while the first is outstanding. (The opportunistic drain
preserves the early-exit latency: the WAW dependent wakes at the divide's
ACTUAL drain @59, not at its worst-case reserved slot @283.)

**Observables:** I1 `E` = 61 (stamps 57 apart, `K + 9`); final architected
`x5` = the `ADD`'s result (program-order-last writer), confirming no
reordering.

### A5 — WAR is not a hazard *(exact, negative control)*

```
I0: ADD x5, x1, x2     # reads x1
I1: ADD x1, x3, x4     # writes x1  (WAR vs I0's read of x1)
```

`x1` is a preloaded arg with no in-flight write, so it is **not** scoreboard-pending;
the scoreboard does not track WAR (§8). I1's sources `x3,x4` are not pending and
its destination `x1` is not pending → I1 issues at ELIG @**5** (stamp 9), no
stall.

Correctness still holds without WAR tracking: in-order issue means I0 reads `x1`
at its operand-collect (@7) before I1 writes `x1` at `arbiter_consume(5)=13`.

**Observables:** I1 `E` = 5 (stamps 1 apart); zero stall cycles;
`branch_flushes` untouched.

### A6 — Independent ops, no false stalls *(exact, negative control)*

```
I0: ADD x5, x1, x2
I1: ADD x6, x3, x4
I2: ADD x7, x1, x3
```

All independent. ELIG @4, @5, @6 (stamps 8, 9, 10); `arbiter_consume` @12,
@13, @14 (three distinct cycles — the ALU is fully pipelined, so ops in flight
retire on consecutive cycles and the scheduler's writeback bitmap sees no
fixed-vs-fixed collision, §4.7). Clears visible @14, @15, @16. (A fourth
independent op would be judged @9, not @7: §4.2's capacity gate, read against
committed occupancy while the pop lands at the SELECT edge, leaves a lone
streaming warp two empty slots in every five — P1.)

**Observables:** ELIG cycles 4,5,6 (stamps 8,9,10); zero stalls; confirms the
scoreboard does not over-stall.

### A7 — Latency hiding via warp switching *(2W, spot)*

```
W0: DIV x5, x1, x2 ; ADD x6, x5, x3 ; ECALL        # RAW chain, stalls on the divide
W1: ADD x10,x1,x2 ; ADD x11,x10,x3 ; ... ; ECALL    # independent ALU chain (no divide)
```

While W0 is blocked (its `DIV` is outstanding and the dependent `ADD` is
RAW-stalled on x5 for up to ~281 cycles for a worst-case divide whose result
drains at its reserved slot, A3), the scheduler issues **W1's ALU ops** in the
otherwise-idle issue slots. The divide latency is *hidden* by W1 work rather
than idled (§11 Principle 4). Note: W1's ALU writebacks compete with W0's divide
for the writeback port. Because the divide reserves its slot at `E + 279` and
does **not** preempt a fixed unit, an ALU writeback never triggers a
divide-induced stall; the divide simply waits in its completion slot, draining
opportunistically whenever the port has slack or at its reserved slot otherwise.

**Observables (spot):** W0.`DIV` is judged at ELIG @4 (with two warps at launch
phase 0 the SELECT at 5 scans from pointer 4 and wraps to warp 0 first, §4.3);
W1 ALU ops occupy issue slots across the divide window; `total_cycles` is
materially less than the sum of the two warps run alone. The divide unit
itself is **not** shared productively here — see A8 for why a *second divide*
would not overlap.

### A8 — Structural hazard on the non-pipelined divide unit *(2W, spot)*

```
W0: DIV x5, x1, x2     # x1 = INT_MIN, x2 = 1 -> K = 272; ELIG @4
W1: DIV x15,x1, x2     # wants the single DIVIDE unit
```

`DIVIDE` is a single non-pipelined unit with **no completion overlap**. The
scheduler blocks a second DIV while the divide unit reports busy — a backward
busy signal (`current_busy()`, **full occupancy**: compute, the PUSH
completion stage, and the buffered result awaiting its writeback drain,
§4.6), read as committed state by the ELIG rank — plus an issue→accept travel
window (`kDivideTravelWindow = 5`, §4.3): W0's divide is accepted at `E+4`
and its `busy_` is first readable at `E+5`, so the evaluations `E+1 … E+4`
are refused by the window and every later one by the wire. This trace pins
`INT_MIN/1` so W0's divide runs the full `K = 272`-cycle group schedule. W0's
divide occupies the unit from its ELIG @4 until its result drains at the
reserved slot @283 (A3 — the worst case has no opportunistic window); the
busy wire falls with that drain and reads clear from @284, which is the first
evaluation that admits W1's divide: it is judged eligible @284, picked @285,
accepted @**288** — `E_W1 − E_W0 = 280 = K + 8` for these worst-case operands.
The two divides **serialize** end-to-end; warp-switching cannot hide latency
through the single-slot unit. (Because the latency is operand-dependent, the
test asserts the serialization as a lower bound,
`W1.issue - W0.issue ≥ 272`, rather than an exact cycle.)

**Observables (spot):** W1.`DIV` `E` ≈ 284 (stamp 288; operand-dependent);
two divides serialized (not overlapped); per-unit DIV count = 2 over ≈ 2×281
cycles for these worst-case operands.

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

I0 `E`=4, I1 `E`=5, I2(branch) `E`=**15** (T=15 — I2 reads `x1`, which I1
writes, so it is RAW-bound to I1+10 per A1, not the back-to-back slot).
Predicted taken (backward): the branch word's prediction corrects the warp's
PC one cycle after it stands in the fetch register (§4.2), so fetch resumes
at 0x04 speculatively; the two sequential-guess words behind it are
squashed. The branch is picked @16, which sets `branch_in_flight` (seen by
the SELECT from @17). The branch reaches EX3 @T+7=22: taken == predicted →
correct, shadow cleared @22 (the SELECT sees it clear @23). **No flush.**

The warp is refused at the SELECTs @17 … @22 (shadow); the
speculatively-fetched (and correct) 0x04 sits buffered, judged eligible by
the ELIG rank @22. The SELECT @23 picks it → next iteration's I1 issues at
`E`=**22** (= T+7), stamped 26.

**Observables:** `branch_flushes = 0`; `branch_mispredictions = 0`;
`branch_predictions = 1`; 6-cycle single-warp issue bubble between the two
picks (@16, @23; no other warp to fill it); committed snapshot shows the warp
resting on a branch-shadow reason @17–@22; `fetch_squashed_words = 2` per
taken pass.

### B2 — Mispredicted forward branch (taken) *(exact)*

```
I0: ADDI x1, x0, 5
I1: BEQ  x1, x1, target   # forward → predicted NOT-TAKEN; x1==x1 → actually TAKEN (mispredict)
I2: ADDI x2, x0, 1        # fall-through = wrong path
...
target: ADDI x3, x0, 9
```

I0 `E`=4, I1(branch) `E`=5 (T=5), picked @6. Predicted not-taken → fetch
keeps fetching the fall-through (I2, …) which is buffered but blocked from
the pick by the shadow. The branch reaches EX3 @T+7=12, detects the
mispredict and asserts the redirect @12; the front end registers it. @13
fetch applies it: flushes the buffer, sets PC ← `target`, and clears the
shadow (the SELECT sees it set through @13, clear @14 — and the buffer empty
from @14 in any case). Redirected fetch @14 → fetch register @15 → decode
rank @16 → buffer @17 → first correct-path `E`=**17** (= T+12), picked @18,
stamped 21.

| Cycle | Fetch | Issue stage | Branch/redirect |
|---|---|---|---|
| 1 | I0 | — | — |
| 2 | I1 (branch) | — | — |
| 3 | I2 (fall-through, wrong) | — | — |
| 4 | — (three in flight) | ELIG I0 | — |
| 5 | — (I0's pop lands at this edge; still counted) | pick I0; ELIG I1 | — |
| 6 | I3 (wrong) | **pick I1 (branch)**; ELIG I2 | shadow set (seen from 7) |
| 7 | I4 (wrong) | ACT I1; SELECT refused (shadow) | — |
| 8 | — (gate closed) | — (shadow) | branch on the face; operand collect |
| 9 | — | — (shadow) | branch in EX0 |
| 10 | — | — (shadow) | branch in EX1 |
| 11 | — | — (shadow) | branch in EX2 |
| 12 | — | — (shadow) | **EX3 resolve → mispredict**; redirect asserted, registered at the front end |
| 13 | — (buffer full; nothing doomed) | — (shadow) | **apply**: flush; PC←target; shadow clear staged (seen 14) |
| 14 | target | — (buffer empty) | — |
| 15 | target+4 | — | target in the fetch register |
| 16 | target+8 | — | target in the decode rank |
| 17 | — | **ELIG target** | buffer ← target (committed end of 16) |
| 18 | — | pick target | — |
| 19–21 | — | ACT; face; accept (stamp 21) | — |

The wrong-path fetches at 6–7 fill the depth-3 gate (nothing is popping), so
fetch idles from 8 until the flush; the exact cycle the buffer saturates is not
load-bearing, because every wrong-path entry is discarded @13 regardless. On a
lone warp the redirected warp wins no doomed fetch during @12–@13 because its
gate is already closed.

**Observables:** `branch_flushes = 1`; `branch_mispredictions = 1`; first
redirected `E` = 17 (stamp 21, 13 after I0's 8); no wrong-path instruction
ever issues (the shadow blocked them, then the flush discarded them).

### B3 — JAL, predicted-taken and correct *(exact)*

```
I0: JAL x1, target    # predicted taken to PC+imm (always correct); writes x1 = PC+4
...
target: ...
```

JAL `E`=4 (T=4), picked @5. Predicted taken: the JAL word is fetched @1,
stands in the fetch register @2, its arrival corrects the PC @3, and fetch
goes to `target` @4 (correct) — the guesses fetched @2 and @3 are squashed
(§4.2). The pick sets the shadow (seen from @6) and stages `set x1` (visible
@6 too). The JAL reaches EX3 @T+7=11: direct target == predicted → correct, no
flush, shadow cleared @11 (the SELECT sees it clear @12). The return-address
writeback: `arbiter_consume(4)=12`, `clear x1` visible to the scan @14.
The `target` word has been buffered since @7 and holds a verdict from ELIG
@11, so the SELECT @12 picks it → `target` issues at `E`=**11** (= T+7),
stamped 15.

The two events coincide by construction rather than by accident: resolution is
EX3 and the writeback is the cycle after it, so the cycle the SELECT first
sees the shadow cleared (@12) is exactly the cycle the return-address writeback
commits; only the scoreboard clear trails, by the arbiter's registered pulse
and the scoreboard's own latch (two cycles).

**Observables:** `branch_flushes = 0`; `fetch_squashed_words = 2`; `x1`
scoreboard-pending @6–13, clear visible @14; a `target`-side instruction that
reads `x1` would RAW-stall until ELIG @14 (a non-reader issues at @11: stamps
7 apart from the JAL's).

### B4 — JALR, always mispredicted *(exact)*

```
I0: JALR x2, x1, 0    # x1 = preloaded target address; predicted fall-through PC+4 → always mispredict
```

JALR `E`=4 (T=4), picked @5. Predicted fall-through → fetch continues PC+4
(wrong). Shadow set (seen from @6); writes `x2`. The JALR reaches EX3
@T+7=11: actual target `x1+0 ≠ PC+4` → **mispredict**, redirect asserted @11
and registered; fetch flush + PC ← `x1` @12, shadow clear seen @13.
Redirected fetch @13 → fetch register @14 → decode rank @15 → buffer @16 →
first target `E`=**16** (= T+12), stamped 20.

**Observables:** `branch_flushes = 1`; `branch_mispredictions = 1`; redirect
target = `x1+imm`; first target `E` = 16 (stamps 12 apart). (JALR is
mispredicted **every** time by policy — a useful always-on flush probe.)

### B5 — Once-per-branch dedup across a writeback freeze *(2W, spot)*

The corner from §4.2 / timing_discipline row 17: branch resolution is
combinational (not clock-enabled), so a branch held at the ALU resolve stage by
a multi-cycle **writeback freeze** re-runs `evaluate()` each frozen cycle. The
once-per-branch side-effects (predictor update, shadow-bit clear, mispredict
counter, redirect assertion) are deduped via the arbiter's REGISTERED
previous-edge-frozen bit, `current_was_frozen_last_cycle()` — one rank behind
the registered stall: they fire on the *first* cycle the op is presented in EX3
and are skipped on every frozen re-presentation.

**Construction sketch.** Two warps arranged so that a W1 **load** gather-buffer
writeback preempts a fixed-latency unit's writeback (§4.7) at cycle `N`, on or
just before the cycle W0's branch reaches the ALU's resolve stage. The stall is
computed at `N` and consumed at `N+1`: the freeze domain — including the ALU
mid-resolve, the operand collector and the scheduler — holds its state at the
edge ending `N+1`, so the branch is presented again at `N+2` with exactly the
same opcoll hand-off.

**Derivation of the dedup.** `was_frozen(N+1) = stall(N)` is still low (nothing
was frozen at the edge ending `N`), so the branch's first evaluation — whether
it lands at `N` or at `N+1` — fires the side-effects and asserts the redirect.
`was_frozen(N+2) = stall(N+1)` is high, so the identical re-evaluation at `N+2`
is suppressed. The frontend is not in the freeze domain: it registers the
redirect on that first (non-repeat) cycle and applies the flush on the next,
frozen or not.

**Observables (spot):** despite the freeze, `branch_flushes = 1` (not 2),
`branch_mispredictions = 1` (not 2); the redirect is applied exactly once; the
frontend flush happens the cycle after the first (non-repeat) cycle.
`fixed_writeback_preempted_cycles ≥ 1`, and `writeback_frozen_cycles` matches it
(one frozen cycle per preemption event). Exact alignment requires tuning issue
cycles (see D2); this scenario's value is the invariant, not the absolute cycle.

---

## Group C — Memory timing (subsystem-direct)

These bypass fetch/decode/issue: the driver seeds an address-generation FIFO
entry (32 addresses, warp id, dest reg, op type) plus the relevant L1 residency
state, then ticks the memory subsystem. Group C is derived at the **one-beat
anchor** (`N = 1`, see the line-port pin), and its cycle origin is `X = 1` — the
cycle the seeded entry's meta head is first visible to a free coalescer slot.
The first line request therefore stands at the cache's client face, and is
accepted, at **`C = 8`** (P5.1), and every scenario below inherits that front
end. Where a scenario's own edges are what matters, read the `C`-relative
offsets rather than the absolute cycles.

### C1 — Coalesced load hit *(exact)*

Driver: load FIFO entry, all 32 addresses within one resident 128-B line L;
target warp's gather buffer free.

| Cycle | Event |
|---|---|
| 1 | the meta head is visible; the start decision claims a slot (§5.2) |
| 2–5 | the unload beats; the last (5) pops the meta, seeds the residual to all 32 lanes and arms the gather claim (visible 6) |
| 6 / 7 | ELECT / MATCH — one line request for the whole warp, lane mask `0xFFFFFFFF` |
| 8 | the request stands at the client face and is accepted: `C = 8`, tag lookup |
| 10 | the tag verdict: **hit** |
| 11 | the disposition is registered — the act stands |
| 12 | the act wins the array command rank and is **granted** the lane↔line network |
| 13 | the attempt's outcome is published (registered off the grant); the residual is empty, so the entry is complete and its slot frees |
| 16 | the array answers the GATHER: all 32 slots written and **visible atomically** (`C+N+7`) |
| 17 | the registered completion level is readable; the gather file's round-robin pick fires |
| 20 | the **writeback request stands** (`W+4`), and the writeback arbiter consumes it that same cycle in the full pipeline (LDST consume timing is unaffected by the writeback-stall register, §4.7) |
| 21 | scoreboard clear visible (full pipeline) |

**Observables:** cmd → lanes = `N+7` = 8; cmd → writeback request = `N+11` = 12;
external reads = 0; cache hits = 1; exactly one gather extraction;
`unique_lines_histogram[0]` += 1 (one unique line). The same shape run at the
banked pin also records `l1_fixed_phase_histogram_quarter[0]` += 1 — the phased
walk's four-beat floor — and moves the two cmd-relative numbers to 11 and 15.

### C2 — Coalesced load miss → fill *(exact)*

Driver: as C1 but line L **absent**.

| Cycle | Event |
|---|---|
| 8 | `C`: the request is accepted, tag lookup |
| 10 | verdict: **miss** |
| 11 | the MSHR file acts: **primary allocated** (`is_store = 0`), the same-line scan having found no match; the primary's read is issued |
| 12 | the read is **published** at the transport and spends the screen's warm-up cycle; the attempt's outcome (allocate-only) is published, so the entry is complete |
| 13 | the read takes the **wrapper face** |
| 30 | `B = C + MEM_LATENCY + 5`: the fill FSM takes the returned line |
| 34 | pin-defer verdict |
| 35 | the **install is granted** |
| 36 | the chain pin is set |
| 38 | the install's array write (one beat at this pin) |
| 39 | the install completes and **the tag installs**; the line is resident |
| 40 | the primary's own **GATHER replay is granted** — the install extracted nothing |
| 41 | the primary's MSHR release is presented (slot reusable @42); the chain being empty, the pin clears with it |
| 44 | the replay's **lanes are written** (`grant+N+3`) |
| 45 | completion readable; pick |
| 48 | the **writeback request stands**; arbiter consumes (full pipeline) |
| 49 | scoreboard clear visible (full pipeline) |

**Observables:** `cmd→allocate = 3`; `cmd→B = MEM_LATENCY + 5 = 22`;
`B→install-grant = 5`; `install-grant→lanes = N_fill + N + 7 = 9`;
`lanes→writeback-request = 4`; net `cmd→writeback-request = MEM_LATENCY + 23 = 40`.
External reads = 1; cache misses = 1; the MSHR is occupied from 11 to its **own
drain** at 40 — an install does not free it, because its metadata is what the
replay replays.

### C3 — Fully scattered load → 32 line requests *(exact)*

Driver: 32 addresses spread across **32 distinct** resident lines (one lane per
line). Leader-election coalescing (§5.2) issues one line request per unique line
— here every election matches only its own lane, so 32 single-lane requests
drain one at a time, each a hit extracting **one** gather slot.

All 32 groups belong to **one entry**, so the two-slot overlap cannot help
them — but the **shadow election** does: each successor's ELECT/MATCH pair runs
under its predecessor's attempt, off `residual & ~mask`, which is settled from
that attempt's MATCH edge to its outcome, so the outcome edge only *promotes* a
pair that is already standing and the successor presents at `OUTCOME+1` (P5.6).
The group cadence is therefore the cache's **client recurrence**, not the
election's: every group here is a granted hit with outcome `C+5`, so it is
**6 cycles per group**:

- group *k* accepted at `8 + 6k`; its single slot written at `16 + 6k`.
- last group (*k* = 31) accepted @194, its slot written @202 — `filled_count`
  reaches 32 there; completion readable @203; writeback request stands @**206**.

**Observables:** writeback request @206 vs @20 for the fully-coalesced hit (C1)
— a **186-cycle** penalty, 6 per extra unique line, which *is* the cost of fully
scattered access (§5.2); cache hits = 32; one extraction per group, each holding
the network for its own `N`; `unique_lines_histogram[31]` += 1.

The cadence is **disposition-sensitive**, and this is the cheapest place to see
it: the same scatter over 32 **missing** lines turns over at **5** cycles per
group, because an allocate-only command's outcome lands one cycle earlier than a
granted one's (§5.3). A partially-coalesced load — 32 lanes across **two** lines
— costs exactly 2 requests (accepted @8 and @14), not 32, and records
`unique_lines_histogram[1]` += 1.

### C4a — Same-line MSHR merging, load secondaries *(spot)*

Driver: two **separate** load accesses to the same **missing** line L while the
first is outstanding — warps W0 and W1 each issue a load whose lanes alias L.
(Distinct warps are used so the two accesses are unambiguously separate entries;
**one warp reaches the same shape** now that §5.2.1 gives it `gather_entries`
buffers — its second load claims a free entry and issues while the first's fill
is in flight, so it merges as a secondary rather than waiting for the install.
Lanes *within one* access that alias L are grouped by leader election into one
request and one MSHR — they do **not** produce a secondary.)

- W0's request is accepted @8 and misses; **primary** MSHR allocated @11, which
  issues the single external read; allocate-only outcome @12.
- W1's request is accepted @13 — the across-entry handoff after an allocate-only
  incumbent (P5.6) — misses, and the same-line scan finds the matching
  `cache_line_addr`, so it allocates a **secondary** @16 chained to the primary,
  **with no external read**.
- the primary's fill lands at `B` = 30 (P5.3): install granted @35, pin set @36,
  tag installs @39, and the **primary's own replay** is granted @40, writing W0's
  lanes @44.
- the secondary is granted the chain's next turn — its predecessor's `N` after
  that predecessor's grant, so @41 — and writes W1's lanes @45. Its release,
  presented @42, empties the chain and clears the pin.
- W0's completion is readable @45 and its request stands @48; W1's completion is
  readable @46 but the gather file holds one request at a time, so its pick
  fires @49 (the cycle after W0's request is accepted) and its request stands @52.

**Observables (spot):** external reads for L = **1** (not 2); the secondary's
lanes land exactly one lane↔line period after the primary's; chain order =
allocation order = the order the two accesses were accepted (§5.3.1); the pin is
set at the install's grant and cleared when the last member's release is
presented — both *ahead* of the data they protect (§5.3).

### C4b — Store secondary on a load primary's chain: RAW across a miss *(spot)*

Driver: a load `L0` to line L (miss, **no** MSHR outstanding for L), then a store
`S` whose lanes alias L, then a second load `L1` to L — the latter two arriving
while `L0`'s fill is still outstanding. Three distinct warps, so neither the
gather-buffer hazard nor §5.2's same-warp start gate perturbs the spacing; the
chain's order is then allocation order, which §5.3.1 makes observationally
consistent.

Under write-through + no-write-allocate a store never owns an external fetch, so
the chain can only be built load-first: **chain primaries are always loads**
(§5.3.1). The store's presence in the chain is the *mandatory* exception to
write-around (§5.3) — writing around an in-flight fill would let the fill install
a copy of the line that external memory produced *before* the store, leaving the
resident line stale.

| Cycle | Event |
|---|---|
| 8 | `L0` accepted; **primary** allocated @11 (`is_store=0`), read issued; outcome @12 |
| 13 | `S` accepted; its miss finds the matching `cache_line_addr` @16, so it does **not** write around: a **secondary** (`is_store=1`) is allocated there and its payload columns fill over the next four cycles. No external read; outcome @17 |
| 18 | `L1` accepted; **secondary** (`is_store=0`) allocated @21, chained after `S`; outcome @22 |
| 30 | the fetched line reaches the fill FSM (`B` = 30) |
| 35 / 36 / 39 | install granted / pin set / tag installs — one array write, every byte enable asserted |
| 40 | the primary's **GATHER replay** granted; `L0`'s lanes written @44; its release presented @41 |
| 41 | the **store secondary** is granted — a SCATTER replaying its recorded lanes — merging into the resident line; its masked write record is staged @46 and its release is presented @42 |
| 42 | the **load secondary** `L1` is granted, extracting from the **post-store** resident line, so it observes `S`'s value (§5.4 same-line RAW-across-miss); its lanes are written @46, its release presented @43, and the chain pin clears with it |
| 47 / 48 | `S`'s write-buffer entry is committed and its drain staged / admitted at the port (P5.5) |

> **Flagged (spec silence — the row-qualified turnaround).** The two drain
> cycles above take §5.3.1's chain rule literally: each member is granted its
> predecessor's `N` after that predecessor's grant. The spec states a
> reader-waits-for-writer rule only for the **install** case, where the primary's
> replay is granted the cycle after the install completes rather than at the
> install's own regrant. If the same qualification covers a *store compose* —
> the row `L1` reads is the row `S` is composing into — `L1`'s grant moves to
> `S_grant + N + 3` (@45 here) and its lanes to @49, while every other cycle in
> the table stands. Nothing about the RAW guarantee moves either way: both
> readings put `L1`'s array read strictly after `S`'s array write, which is what
> §5.4 promises. The observable that separates them is the trailing secondary's
> grant cycle, and `line_port_wait_drain_cycles` on the same construction.

**Observables (spot):** external reads for L = **1** (`L0`'s primary; `S` and
`L1` inherit it — a store contributes no external read on this path); `L1`
returns post-store data; chain order = load→store→load = allocation order; the
chain pin is set at the install's grant and cleared when the last secondary's
release is presented; the store produces no gather-buffer use, no writeback and
no scoreboard clear.

**Insertion-order corollary (§5.4, "Not guaranteed").** `S`'s write-buffer entry
is inserted at its *drain* (@46), not at its cache cycle (@16), so a younger
store to a **different** line — which inserts at its own `C+N+8`, whether it hit
or wrote around — reaches external memory ahead of it. Cross-line store→store
order is not preserved; same-line order is (a same-line successor either hits the
installed line or chains behind `S`).

### C5 — Store hit, write-through *(exact cmd path; spot completion)*

Driver: store hitting a resident line L.

| Cycle | Event |
|---|---|
| 8 | `C`: the store cmd is accepted (§5.2; stores are sequenced in place, no gather buffer) |
| 10 / 11 | verdict **hit** / the disposition is registered |
| 12 | **granted** the lane↔line network; the store's payload beat bus starts here (`dtake`), beat *p* standing at `grant+p` |
| 13 | the attempt's outcome is published |
| 16 | the compose tap: the per-byte AND-OR merge lands in the data array under its byte enables, and publishes the same products to the write path (`C+8 .. C+N+7`) |
| 17 | one **masked** write record — the bytes this store's lanes named, every other enable clear (§5.3.2) — is staged into the write buffer (`C+N+8`) |
| 18 | the entry is committed, and its drain is staged into the memory interface's registered write slot, gated on the COMBINATIONAL-backward `next_request_stall()` (hardwired clear on the `fixed` backend, §5.6) |
| 19 | the memory interface admits the write |
| ~ | the **write completion** returns on the separate write-completion channel and is drained unconditionally, ≤ 1/cycle (§5.3.3), carrying **no cache-side accounting** — it retires the write from the backend's outstanding set, which is what kernel completion waits on (§5.6.1). Timing per backend — flagged |

**Observables:** the store produces **no register writeback and no scoreboard
clear** (§5.2, §8); write-buffer occupancy 1 for exactly one cycle (18) then
drains; **nothing is pinned** — under write-through + no-write-allocate a queued
write-through pins nothing (§5.3.1 *Line pinning*), and the §5.4 store→load
ordering a residency lock would have bought is provided at the external port
instead (C5c). The fixed-backend write-completion latency is not pinned by the
spec — flagged.

### C5b — Store miss, write-around: the compose-only pass *(exact cmd path)*

Driver: store whose line L is **absent** from L1, with **no** MSHR outstanding
for L. This is the design's dominant store form (§5.6.1).

Every cycle is C5's, unchanged: accepted @8, verdict @10, act @11, granted @12,
outcome @13, tap @16, record staged @17, drain staged @18, admitted @19. The
three differences are all off the cycle axis:

- at @11 the same-line MSHR scan (§5.3.1) finds no match, so the fork taken is
  **write-around**: no MSHR, no external read, no tag install, no pin;
- the @12 grant runs a **compose-only pass** — the per-byte lane merge still
  resolves and still feeds the tap, but the array write is suppressed because
  the line is not resident (§5.3.1 *RTL note*);
- the staged record's byte enables are a strict subset of the line rather than
  all 128 — the one externally visible difference from C5's entry.

The compose-only pass costs a store hit's occupancy **exactly**: §5.3's beat
sequencer has no population-dependent early exit and no residency term, so the
same lane group costs the same whether or not the line is resident — one beat at
this anchor, and the phased charge `N ∈ [4, 16]` at the shipped banked pin (4 for
the unit-stride store this trace uses). Write-around is a *policy* saving on
allocation and external reads, not a cycle saving on the line port.

**Observables:** external **reads = 0** and MSHRs allocated = **0** — the store
touches neither gate that could stall it on cache state: `MSHR_FULL` is
unreachable (it consumes no MSHR) and `LINE_PINNED` is unreachable (it installs
no tag), so it is admitted on write-buffer depth and lane↔line availability alone
(§5.3.1 *Allocation*). `WRITE_BUFFER_FULL` backpressure and the coalescer retry
path are identical to a store hit's (§5.3). L1 residency for L is **unchanged**:
a subsequent load to L misses and fetches.

> **Flagged (counter attribution).** The spec does not say whether a
> written-around store increments the cache **miss** counter. It is a miss by the
> tag lookup's verdict, but it allocates nothing and fetches nothing, so a
> counter defined as "misses that generate external read traffic" would exclude
> it. §5.3 calls the path a "write miss" and Appendix B.2 contracts "cache
> hit/miss and external-memory traffic counters" without splitting them. This
> reference takes the tag-verdict reading (`cache_misses += 1`,
> `external_reads += 0`) and flags it; a simulator divergence here is a counter
> definition to settle, not a timing finding.

### C5c — Store miss then same-line load: the read-ordering screen *(exact)*

Driver: the write-around store of C5b to line L, followed by a load whose lanes
alias L. This is the §5.4 store→load scenario in its post-write-allocate form:
with nothing allocated, nothing installed and nothing pinned, the ordering rests
entirely on **submission order at the external port** — §5.3.2's read-ordering
screen plus §5.6.1's same-port rule.

§5.4's guarantee is *within a warp*, so the load is the store's same-warp
successor and §5.2's same-warp serialization sets its acceptance: `C' = C + 12`.

| Cycle | Event |
|---|---|
| 8 | store cmd accepted (`C`) |
| 12 | store granted; compose-only pass |
| 17 | the store's masked record is staged into the write buffer |
| 18 | the record is committed (occupancy 1 — its **whole residency window**) and its drain is staged into the transport's write slot |
| 19 | the memory interface **admits the write** |
| 20 | the load's cmd is accepted (`C' = C+12`, the same-warp cadence) |
| 22 | verdict: L is absent — the write-around installed nothing — so **load miss** |
| 23 | primary MSHR allocated; its read is issued |
| 24 | the read is published at the transport and spends its warm-up cycle. The screen scans the **committed** write buffer, which has been empty since 19: **no match**, `read_screen_hold_cycles += 0` |
| 25 | the read takes the wrapper face — six cycles behind the write, which is what §5.4's invariant asks for |
| 42 | `B` (`C'+MEM_LATENCY+5`); the rest of the fill follows P5.3, the writeback request standing @60 |

**The screen is slack on this shape, and on this shape only.** The store's record
is admitted at the port @19, five cycles before the load's read is published @24,
so the screen has nothing to match and holds nothing. That slack belongs to the
*same-warp* spacing this scenario is derived at (`C' = C + 12`), not to the
ordering guarantee, and it must not be read as the guarantee — a tighter spacing
removes the slack without removing the ordering.

**What orders the two at every spacing.** Two mechanisms tile the window, and
neither is a schedule coincidence:

- **While the record is still inside the cache** — being composed from the array
  tap, parked in the second record slot, or merely reserved by a scatter in the
  command rank — a same-line miss's *allocate* is held, and with it the external
  read that allocate issues (§5.4's RTL note). This is the half a schedule
  argument used to stand in for: at the store cadence this block was first
  derived against (`N+6`), a cross-warp load's read landed one cycle behind the
  record's departure and nothing had to hold it; at the two-record cadence
  (`N+2`) the same load lands its allocate *inside* the compose run, and the hold
  is what orders it. The margin moved; the guarantee did not, because it no
  longer rests on the margin.
- **From the cycle the record reaches the write slot**, where the transport can
  see it, §5.3.2's read-ordering screen takes over — the mechanism this scenario
  exercises — and past submission the port's same-address rule (§5.6.1) finishes.

The hold releases on the cycle the screen becomes responsible for the same
record, so a read is never outside both at once.

> **Sim-vs-RTL note.** Both sides carry the hold. The earlier reading — that the
> model needs none, because its screen sits inside `L1Cache` on the same side of
> the boundary as the record — does not survive: the model's screen scans the
> *write buffer*, not the compose pipeline that feeds it, so a record still
> reserved by an accepted scatter or accumulating over its tap is invisible to
> it there too, exactly as it is in RTL. What used to order the pair in the model
> was the old store cadence alone, and shortening it opened the same window.
> `L1Cache::record_blinds_read()` is the analogue of `lsu_l1.sv`'s record
> ledger, holding the allocate on the same terms and counting
> `record_read_hold_cycles`. The trace above is unchanged by the hold at this
> spacing — nothing is held on either side — and a tighter-spaced variant shows
> the allocate deferred by up to the record's compose run in both.

**What the screen is for, then.** It covers the window a write *sits* in the
buffer, which on this backend is one cycle and in general is however long the
drain is blocked — `next_request_stall` asserted (DRAMSim3's write region
saturated), or several entries queued ahead. Widening that window is the only
way to exercise the hold, and it is what the unit suites do
(`test_cache_write_around.cpp` blocks the drain outright). Past submission the
ordering is the port's job (§5.6.1). Screen and port tile the whole window from
the record's arrival in the buffer onward, with no hole and no overlap — which is
why the design needs neither a residency lock nor a write-completion wait to
close store→load. In RTL, where the record spends a run of cycles inside the
cache before it arrives, the allocate hold prefixes the pair.

**Why no same-cycle race is left.** The cache accepts one command per cycle
(§5.3.3), so an earlier same-line store's cache cycle is always strictly before a
later load's, and every hop downstream of it — grant, tap, record, drain — is a
fixed offset from that cycle. The screen reads *committed* occupancy, so it can
never look at an empty buffer that is about to contain the store. What it CAN do
is look at an empty buffer while the record is still upstream of it — reserved by
an accepted scatter, or accumulating over its compose tap. That window exists on
both sides, because a screen that scans the write buffer does not cover the
pipeline feeding it, and on both sides it is the window the allocate hold covers.

**Observables:** external reads = 1, external writes = 1, with the **write
admitted first** (@19 against the read's @25); MSHRs allocated = 1 (the load's
primary only — the store allocated none, so this is *not* a chain and nothing is
pinned); `read_screen_hold_cycles == 0`; the load's returned value reflects the
store (§5.4 same-address store→load, closed by submission order plus §5.6.1's
same-port ordering rather than by residency).

> **Flagged (sub-cycle).** The spec does not say whether the screen defers only
> the *read submission* or the whole miss command. §5.3.2 words it as an external
> **read submission** being "ineligible that cycle", and §5.3.3 classes it as a
> combinational-backward qualification of a forward edge "with no extra cycle when
> it does not fire" — which reads as gating the staging of the read request, not
> the command. This reference therefore fixes the choice that the **MSHR is
> allocated on the act cycle (`C'+3`) and only its external read slips**. The
> alternative reading — the command is refused and re-staged by the coalescer —
> produces the identical read/fill cycles for this scenario but differs
> observably in two places: MSHR occupancy over the held cycle, and what a
> *second* same-line access presented meanwhile finds (a merge target under the
> chosen reading, no MSHR at all under the alternative). A divergence at those two
> observables is a finding to triage against this flag, not automatically a
> reference error.
>
> The flag is about the **transport's** screen and stands. §5.4's RTL note adds a
> second, cache-side hold covering the window before the record is visible to the
> screen at all, and that one *does* defer the allocate — not as a reading of
> §5.3.2 but because inside the cache the read has no existence apart from the
> allocate that issues it. The two are distinguishable: the cache-side hold ends
> when the record reaches the write slot, and neither one bounces the command.

### C6 — MSHR exhaustion stall *(spot)*

Driver: scattered load whose lanes address **> 4** distinct missing lines (4
MSHRs), one lane per line so each leader election produces a single-lane request.

- the groups are paced by the coalescer's within-entry miss cadence of 7
  (C3): accepted @8, @15, @22, @29, @36; the four primaries allocate @11, @18,
  @25, @32 and each issues a read.
- the 5th group's act @39 finds **no free MSHR** → **`MSHR_FULL`** (§5.3.1). The
  attempt **waits in place**, re-tested each cycle against the verdict already in
  hand (§5.3) — the coalescer is held by `cmd_stall` and re-elects nothing.
- an entry is freed by its **own drain**, not by its install: the first
  primary's fill lands `B` = 30, its replay is granted @40, the release is
  presented @41, and the registered file makes the slot reusable @42. The held
  command allocates ≈@42.

**Observables (spot):** stall reason `MSHR_FULL` over ≈ cycles 39–41, and
`mshr_stall_cycles` accordingly; external reads = one per unique line, never
more (address layout permitting — see the aliasing note in the resolutions); the
per-cycle stall counter attributes the bubble to MSHR exhaustion, not the
frontend. Note what makes this window *narrow* on this shape: the file is now
occupied from allocate to drain, which is much longer than a fill-freed file, but
the coalescer's 7-cycle group cadence has already spread the four allocations
over 24 cycles, so the fifth request arrives most of a fill later than the first.

### C7 — Gather-port contention, FILL > secondary > HIT *(spot, optional)*

When more than one of {fill install, secondary drain, hit-path extraction} is
ready at a regrant of the single lane↔line network, priority is
**FILL > secondary drain > HIT** and the losers retry (§5.2.1, §5.3.1 *Port
model*). Two properties of the shipped arbitration matter more than the cycle:

- the priority is evaluated at the **command rank's load** and **never
  re-decided**, so an operation already in the rank is committed — a fill that
  becomes ready behind a waiting hit takes the network *after* it rather than
  displacing it;
- a loser waits for the next **regrant**, which is the occupant's own `N` beats,
  not a fixed cycle: one at this anchor, four at the banked pin's floor.

**Observables (spot):** on a constructed collision the hit path is refused
(`PORT_BUSY`, re-staged by the coalescer) for the occupant's `N`, and the
per-loser port counters move — `line_port_wait_cmd_cycles` for a refused client
command, `line_port_wait_fill_cycles` / `line_port_wait_drain_cycles` for a
deferred fill or chain drain — against `line_port_busy_cycles`. (The distinct
`fill_conflict_retry_cycles` counts the *tag array's* same-cycle fill/lookup
retry, §5.3, not this network's contention.) Deterministic
construction in isolation requires landing a fill on the exact cycle a serialized
hit wants the port — flagged as hard to reproduce by hand.

---

## Group D — Memory through the full pipe

Group D is derived at the shipped **banked quarter port** (`N = 4` for the
quarter-aligned unit-stride warps used here — see the line-port pin), which is
the configuration the full timing model runs.

### D1 — Load-use: scoreboard clears via gather writeback *(exact)*

```
I0: LW  x5, 0(x1)     # x1 preloaded base; all 32 lanes in one resident line (coalesced hit)
I1: ADD x6, x5, x3    # RAW load-use on x5
```

LW `E`=4, picked @5; `set x5` visible @6. The load is **variable-latency** —
its scoreboard clear is driven by the gather buffer's writeback (§5.2.1, §8),
**not** by a fixed P2 offset. Every hop is pinned by P5, front end included:

| Phase | Cycle | Note |
|---|---|---|
| ELIG | 4 | judged eligible |
| pick (SELECT) | 5 | set x5 pending (visible 6) |
| ACT / face | 6 / 7 | operand collect reads the base register @7 |
| LD/ST accept (`A`) | 8 | P2's ELIG → unit-input offset (`E+4`); the stamped `issue_cycle` |
| addr-gen walk | 8–11 | the four beat selects, `BEATS = ceil(32/8)` (§5.1) |
| addr-gen drain | 12 | occupancy is `BEATS + 1` |
| meta reaches the FIFO | 13 | the final beat record carries it |
| meta head visible (`X`) | 14 | show-ahead FIFO; the coalescer's start decision rides it |
| unload beats | 15–18 | the last pops the meta and arms the gather claim (visible 19) |
| ELECT / MATCH | 19 / 20 | one line request for the whole warp |
| cache accepts (`C`) | 21 | `C = A + 13` |
| verdict / act / grant | 23 / 24 / 25 | tag hit, disposition registered, network granted |
| lanes written | 32 | `C+N+7`, all 32 slots visible atomically |
| completion readable; pick | 33 | registered per-buffer level |
| **writeback request stands; arbiter commits** | 36 | `W+4`; the committed pulse stands @37; clear x5 visible to the scan @38 |
| dependent I1 judged eligible | **38** | RAW released (P3: consume + 2); picked @39, accepted @42 |

**Observables:** ELIG → dependent ELIG = **34** cycles for a hit (stamps 8 →
42); the load's scoreboard clear is tied to the gather writeback, not to any
fixed offset; committed snapshot shows the warp resting on a load-use RAW
reason through the whole window. The front end is **13 of those cycles before
the cache is even addressed** (`A → C`), which is the single largest term at
a hit and the reason a hit's issue-to-use latency is dominated by address
generation and election rather than by the array; the four issue-path edges
ahead of the accept and the two behind the commit add six more.

**The same trace on a cold line** — the shape the full-pipeline harness actually
runs, since a first touch cannot hit — replaces the `C+N+7` row with P5.3's fill
chain: allocate @24, read on the face @26, `B` @43, install granted @48, tag
installs @55, the primary's replay granted @56, its lanes written @63, request
stands and the arbiter commits @**67**, clear visible @69, dependent judged
eligible @69 (stamped 73).
A miss therefore costs `MEM_LATENCY + 14` = 31 cycles more than the hit, of which
`MEM_LATENCY` is the backend and 14 is the install/replay split plus the read's
publish and warm-up.

### D2 — Load preempts fixed-latency writeback: writeback freeze *(2W, spot)*

Construct W0 and W1 so a load gather-buffer writeback and a fixed-latency unit's
`arbiter_consume` fall on the **same cycle** `N`. Per §4.7 (timing_discipline
row 16): the variable load wins the port at `N`; the fixed unit is
**preempted**; the arbiter computes the **writeback stall** at `N` and registers
it, so the freeze lands at `N+1` — the freeze domain (the units, the operand
collector, the scheduler) holds its state at the edge ending `N+1`, the
scheduler early-returning and freezing its bitmap/countdowns/RR pointer.

The preempted result is not lost to the intervening unfrozen edge: at the edge
ending `N` the producing unit's **skid rank** captures what the result rank's
overwrite would have discarded, and while the registered stall is high the
arbiter presents that skid rank. So at `N+1` the now-uncontested fixed writeback
takes the port — **the same real cycle it takes today** — and the next due
writeback follows from the result rank at `N+2`. The port schedule is unchanged;
what moved is which cycle the domain sits out.

**Construction sketch.** The load's writeback cycle is no longer soft: a
coalesced **hit** judged at `Tload` stands its request — and is consumed by the
arbiter — at `Tload + 32` (D1), so aligning it against an ALU op
(`arbiter_consume = Tfix + 8`) means judging the ALU op at `Tfix = Tload + 24`.
Aligning against a **miss** additionally needs `MEM_LATENCY` in the arithmetic
and is not worth the fragility; the hit form is the deterministic one.

**What does not freeze.** The LDST unit is outside the domain (§4.7): its
share of the freeze is the dispatch shim's consume-once gate, so an LDST op the
frozen operand collector holds across `N+1` is accepted on the first unfrozen
cycle, while an address walk already in flight, a finished entry's FIFO push,
the coalescing unit, the cache and the gather file all advance through `N+1`
as on any other cycle. A load mid-walk at `N+1` therefore reaches its FIFO on
the same real cycle it would have without the stall.

**Observables (spot):** `fixed_writeback_preempted_cycles ≥ 1` and
`writeback_frozen_cycles` equal to it (one frozen cycle per event); `total_cycles`
is exactly 1 greater than the same workload with the collision removed; on the
frozen cycle `N+1` the scheduler issues nothing and `total_instructions_issued`
does not advance; the preempted fixed result writes back at `N+1` out of the skid
rank. A load
preempting a **due divide** (a divide whose reserved slot is this cycle) is the
other case that increments `fixed_writeback_preempted_cycles` and is the ONLY
other writeback-stall source — a divide finishing alongside a fixed retire does
not preempt it (it waits in its completion slot instead).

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
tile start = 1`. A trace that matches E1 exactly still says nothing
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

### E1 — Single TMMA from idle: fill, activation stream, completion identity *(exact, two flagged hops)*

Let `S` be the cycle the tile starts (idle array — no scheduled entry ahead
of it). §4.6.1's pinned formulas (`a_start = S+1`, `array_dim = 16`,
in-array latency
`L = array_input_stage_depth + mac_pipeline_depth + sum_pipeline_depth
= 1 + 3 + 2 = 6`, accumulate read-modify-write depth
`R = tmem_rmw_pipeline_depth = 3`):

```
tile start:          S
activation stream:   S+1  .. S+16   (16 rows, one per cycle at the array port; a_start = S+1)
weight commit:       S+2            (the weight tile is captured on the edge closing
                                     S+1+array_input_stage_depth, with activation row 0)
output rows exit:    S+7  .. S+22   (row i at (S+1+i) + L; each presents its accumulate READ addr)
accumulated writes:  S+10 .. S+25   (R = 3 cycles behind the exit)
completion (last output row, i=15): (S+1+15) + 6 + 3 = S + 25
```

Setting `S = 0` gives activation 1–16 and completion 25 — §4.6.1's
idle-array identity restated symbolically, independent of how `S` itself is
reached upstream (that's E-follow-on below). The weight tile is not streamed:
it is committed to the array in one cycle, so it occupies no row of the
schedule beyond its commit edge.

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
`S + 54`, and the concrete instantiation's absolute completion with it, by
the same three cycles.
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
the fill, and its absolute completion with it (it stood at `A + 62` for an
accept at `A`, **70** at the clean-launch anchor). As with the earlier
passes, this is a **re-derivation against a changed spec, not independent
evidence** for either constant.

**Re-derivation note (2026-11-25, fourth pass).** §4.6.1 now builds the array
from `array_dim` dot-product units fed by a broadcast activation row, with the
weight tile committed in one cycle rather than streamed. The in-array latency
loses its `2·array_dim` traversal term and gains the adder-tree depth:
`L = array_input_stage_depth + mac_pipeline_depth + sum_pipeline_depth` =
36 → 6, so completion moves `S + 55` → `S + 25`. Every other term is held: `S`,
`a_start = S + 1`, the 16-cycle cadence, the fill, the start gate and the move
offsets. It is a **pure additive shift** — no hop of the chain below moves,
and E2/E3's relative identities are untouched — and, like every pass before
it, a **re-derivation against a changed spec, not independent evidence** for
the constant.

**Concrete instantiation (ties `S` to a full-pipeline issue cycle).** Eight
hops, each tied to a spec sentence; the two the prose does not pin are
flagged.

1. **Issue (P1).** Clean single-warp launch: `TMMA` is judged at ELIG
   `E = 4`, picked @5, published @6, on the face @7.
2. **Accept (§4.4, P2).** `TMMA` completes operand collection in the same
   1 cycle as any other op (no third GPRF port, no extra opcoll cycle), so by
   P2's generic `ELIG → face → unit-input` offset the orchestrator accepts
   it into the FIFO at `A = E + 4 = 8`. Everything from here on is anchored
   on `A`: the issue stage's depth reaches the orchestrator only through the
   accept cycle.
3. **Request (§5.7).** The streamer "requests the grant only when it has a
   fill to run (or a `TMEMLD` burst to issue)" and, before asserting it,
   "reads the `SharedMemoryUnit`'s **committed** stream-port-busy state
   (`current_stream_port_busy()`)". From an idle SM that predicate is
   trivially false, so the request condition is first true the same cycle the
   op is accepted: `X = A = 8`. **FLAGGED (E-a)** — this equates the
   FIFO-accept cycle with the earliest cycle the orchestrator's own fill logic
   can see the entry, an intra-unit sequencing detail §11's cross-*stage*
   discipline doesn't separately pin.
4. **Grant (§5.7).** A REGISTERED grant (`Reg<bool>`, "one cycle to acquire,
   one cycle to release"): staged during `X`, committed (readable) at
   `X + 1 = 9`. §5.7's COMBINATIONAL backward acquire wire
   (`next_smem_acquire`) closes the one-cycle acquisition race during the
   evaluate of `X` itself and costs no cycle.
5. **Fill decision (§4.6.1, decide/act split).** "Deciding that a fill starts
   ... is a wide decision cone. *Acting* on it drives the scratchpad address
   port. The two are split by a register." The decision needs the grant, so it
   lands at `10`. **FLAGGED (E-b)** — §5.7's "one acquire cycle plus the fill's
   own cycles" pins the window's width but not whether the counted acquire
   cycle is `X` (decision at `9`) or `X+1` (decision at `10`); this reference
   takes the two-hop reading.
6. **Fill reads (§4.6.1, operand staging buffer).** The array is *not* fed from
   the scratchpad: the streamer fills the buffer with "aligned bank-row reads"
   of `shared_mem_banks × 4` bytes — this trace is derived at
   `shared_mem_banks = 32` (the shipped RTL geometry; the architectural
   default is 16), so 128 B rows and a 256 B tile at
   `256 / (shared_mem_banks × 4)` = **2** reads per operand — and "A and B are
   fetched on **separate cycles**, never concurrently". Every fill fetches
   both tiles, giving a **4-cycle fill** at this geometry (8 at the 16-bank
   default), presented "on consecutive cycles from the cycle after its
   decision": reads at `11, 12, 13, 14`.
7. **Tile start — the start gate (§4.6.1).** A `TMMA`'s tile may only
   **start** once **both** of its operands are fully resident in the
   buffer, and §4.6.1's lookahead identity places that at
   `S = F + 1 + max(fill_reads, readout_depth)` for a fill decided at `F` —
   `10 + 1 + max(4, 3) = 15`. The read-out depth does not bind at this geometry
   (the clamp is inactive), so this is just "one cycle past the last read":
   the last read retires at the end of cycle 14, so full residency is committed
   state from 15 (§11 Principle 7's registered read). (A forwarding path letting
   the array consume a row on the cycle its read retires would give `S = 14`;
   §4.6.1 offers none, and its framing of the fill as a *start gate* rather than
   a mid-stream stall reads as a residency test, not a bypass.)
8. **Array and completion (§4.6.1, pinned).** Unchanged by the buffer — the
   symbolic identity above applies from `S`.

```
E = 4        TMMA ELIG (P1); picked 5, face 7
A = 8        orchestrator FIFO accept (P2: E + 4)
X = 8        SMEM grant requested (fill pending, read ports free)  [FLAG E-a]
9            grant committed
10           staging fill DECIDED (slot claimed, no scratchpad read) [FLAG E-b]
11 .. 14     staging fill reads: 4 aligned bank rows (B: 2, then A: 2)
S = 15       tile start (both operands resident)
16 .. 31     activation stream (a_start = S+1)
17           weight commit (edge closing S+1+array_input_stage_depth)
22 .. 37     output rows exit the array; accumulate READ addresses presented
25 .. 40     accumulated WRITEs presented (R = 3 behind)
40           completion: S + 25
```

So `S = A + 7 = E + 11` and completion `= A + 32 = E + 36 = 40`. The
staging buffer costs this scenario the fill's **decide cycle plus its 4
reads** against a chain that streamed straight from the scratchpad
(`S = A + 2`); no other term in the identity moves. The completion cycle
pins the composite `accept → fill decision = 2`, `decision → first read = 1`
and `last read → S = 1`, not the internal split flags E-a and E-b argue over
(§ Group E preamble).

*Corollary (not an observable of this program).* The fill length is a
constant of the geometry, so this offset does not vary with the operand bases:
a second `TMMA` sharing the first's activation base costs the same 4 reads
(§4.6.1), and its start is governed by E2's back-to-back tile cadence
rather than by its own fill.

**Observable:** the `TMMA`'s completion cycle — the cycle `tensor_mma_count`
increments — is **40** for `{TMMA_LO; TWAIT; ECALL}` issued from a clean
single-warp launch.

### E2 — Back-to-back TMMA pair: steady-state +16 *(exact, relative)*

Consecutive `TMMA`s start back-to-back at the `array_dim` cadence (bubble-free:
each tile's weights are committed on the same edge as its own activation
row 0, one edge after the previous tile's row 15, §4.6.1), so the second
tile's start is `S₂ = S₁ + array_dim = S₁ + 16` regardless of `S₁`'s absolute
value (i.e. independent of the E1 accept/grant chain above):

```
S₂ = S₁ + 16
completion₂ = S₂ + 25 = (S₁ + 25) + 16 = completion₁ + 16
```

This identity is **invariant to the completion constant**, and deliberately
so: every term of `L` and the accumulate-RMW depth `R` are rigid feed-forward
shifts that move both completions by the same amount, so no re-derivation of
the constant changes anything here. The `+25` above is written out only to
keep the arithmetic legible. Nor does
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

### E4 — TMEMRD: counter-ungated, ordinary ALU offset-8 *(exact)*

`TMEMRD` executes on the `ALU` as an ordinary fixed-latency op — the ALU's
4-cycle `ExecLatency`, offset 8 from P2's table, identical to any other ALU op
(§4.7) — and it carries **no counter-driven issue gate** (§4.3): the per-warp
outstanding-tensor counter gates `TWAIT` and nothing else. Ordering a
`TMEMRD` against the issuing warp's own queued TMEM writes is software's
`TWAIT` discipline; a read of a row one of those writes still targets is
UNPREDICTABLE (§7.1), which is a *data* contract with no timing content.
There are therefore two derivations, and both are pinned by spec text alone.

**The one structural gate, and why it is inert here.** §4.3 gives `TMEMRD`
one **structural** issue gate: TMEM is banked into two row-parity slices and
the `TMMA` accumulate read-modify-write owns one parity's read port per drain
cycle, so a `TMEMRD` whose row parity would collide at the cycle it claims
that port — its **EX0** cycle, `E + 4`, the ALU's first stage (§4.3) — is
held out of the pick for that cycle. The gate is a SELECT-rank live term
queried with lookahead `k = 3` (§4.3: the SELECT at `E+1` asks which parity
the drain reads at `E+1+3 = E+4`, exactly the candidate's EX0). **Both
derivations below are numerically unaffected by it**, and the reason is
checkable from E1's chain rather than assumed: with `E = 4` the `TMMA`'s
accumulate-read window is `[S+7, S+22] = [22, 37]`, while (a)'s `TMEMRD`
claims its read port at EX0 = cycle 9 (ELIG 5 → face 8 → EX0 9) and (b)'s
claims it past the completion entirely — neither is inside any accumulate
window, so the gate is inert in both and the issue cycles stand as derived.
Nothing about the gate is *evidenced* by this scenario; a program that does
exercise it is a separate observable (`tmemrd_parity_gate_cycles`), not
derived here.

**(a) No counter gate — the read issues in program order.** With nothing else in the
warp's way, a `TMEMRD` following a `TMMA` is judged on the next ELIG cycle
(P1's back-to-back independent-issue spacing of 1), *regardless* of the
`TMMA`'s outstanding count:

```
ELIG(TMMA)              = E          (= 4 on a clean single-warp launch, P1)
ELIG(TMEMRD)            = E + 1
unit-input / EX0 (P2)   = E + 5      (the stamped issue_cycle: 9)
arbiter-consume         = E + 9      (ALU ExecLatency = 4: EX0/EX1/EX2/EX3; 13)
```

For this to be a *legal* program the `TMEMRD` must name a row disjoint from
the 16 rows the `TMMA` sweeps (§7.1) — e.g. `TMMA` at row 5 (rows 5–20) and
`TMEMRD` at row 40. That disjointness is what makes the trace observable
without the simulator's hazard checker aborting the run.

**(b) With the software drain — `TWAIT` supplies the ordering.** The
contract-conformant readback is `{TMMA; TWAIT; TMEMRD}`. `TWAIT` is judged
eligible at `C + 1` per E5 (`C` = the last outstanding op's completion; the
orchestrator's backward decrement writes the counter's `next_` state at `C`
and the double-buffered scoreboard makes it visible at `C+1`, §4.6.1/§8),
picked and issue-consumed at `C + 2`; the ELIG rank running alongside that
pick judges the entry behind it, so the `TMEMRD` is judged the cycle after
the `TWAIT`:

```
ELIG(TWAIT)             = C + 1      (picked C + 2)
ELIG(TMEMRD)            = C + 2      (picked C + 3)
unit-input / EX0 (P2)   = C + 6      (the stamped issue_cycle)
arbiter-consume         = C + 10     (ALU ExecLatency = 4)
```

**Observable:** (a) for `{TMMA_LO row 5; TMEMRD row 40; ECALL}` the
`TMEMRD`'s stamped `issue_cycle` is `ELIG(TMMA) + 5 = 9` — it does *not*
wait for the completion, which is the whole content of the gate's absence;
(b) for `{TMMA_LO row 5; TWAIT; TMEMRD row 5; ECALL}` the stamped
`issue_cycle` is `completion + 6`. In both, `commit_cycle - issue_cycle == 4`
— the stamp is the unit-accept cycle (`E + 4`) and the commit is `E + 8`, so
the stamped span is the ALU's own four pipeline stages — and
`source_unit == ALU`: the "ordinary ALU op" claim, independent of any
ordering mechanism.

### E5 — TWAIT: consumed at the first pick after the counter reads 0 *(exact)*

`TWAIT` carries the counter's *only* eligibility rule (§2.5: "`TWAIT imm` is
ineligible while the counter is `> imm`"; `imm = 0` is the full drain — E4(b)
reuses this release cycle), and it is issue-consumed (§4.3/§4.9
gate, like `BARRIER`) rather than dispatched — no operand collection, no
execution unit, no writeback slot, no face record. Given the last outstanding
op completes at `C`:

```
ELIG(TWAIT) = C + 1     (the first evaluation at which the committed counter reads 0)
pick        = C + 2     (issue-consumed here; the buffer pops at this edge)
```

The next (independent, already-buffered) instruction is judged by the ELIG
rank that runs alongside the `TWAIT`'s pick, at `C + 2`, and is picked at
`C + 3`; its own unit-accept (2-operand ALU op, P2) is `C + 2 + 4 = C + 6`.

**Concrete instantiation** (`{TMMA_LO; TWAIT; ADDI; ECALL}`, single warp,
clean launch): `C = 40` (E1, unperturbed — `TWAIT`/`ADDI` neither touch SMEM
nor enter the tensor FIFO, so they perturb neither the preceding `TMMA`'s
staging fill nor its array schedule). The `ADDI`'s stamped
`issue_cycle = 46 = C+6`.

**Observable:** the first independent instruction after `TWAIT` has stamped
`issue_cycle == completion + 6`. (Directly corroborates the dedicated tensor
suite's `twait_release_cycle == completion + 1` convention — E5 just carries
that one cycle further through an ordinary dependent ALU op and the four
issue-path edges to get an arbiter-observable number.)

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
   read — which by E1's start gate is the cycle the tile *starts*. The
   whole `[S, S+25]` array + drain interval therefore runs with the scratchpad
   read ports free, and a queued `SHLD` waits at most one fill window rather
   than a tile period: §5.7's "`SHLD` starvation under a tensor stream is
   therefore **no longer a characteristic of the design**". Consecutive fills
   that become startable back-to-back keep the grant without yielding (§5.7),
   so the bound is one fill *run*, not one fill.

**Concrete instantiation** (single `TMMA` from idle, `E = 4`, `A = 8`):
`X = A = 8` (E1) → grant committed `9` → fill decided `10` → fill reads
`11..14` → release `15`, the same cycle the tile starts → activation
`16..31` → completion `40` (E1). Ownership is held for
exactly **6** cycles (`9..14`), against a 25-cycle array-plus-accumulate
latency and a 16-cycle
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
the primitive's ELIG cycle `T`.

- **DP1 — `SETRPC` (ALU-like arm, no shadow).** ELIG @`T`; the next instruction
  is judged @`T+1` (back-to-back, like any independent ALU op). Arms `rpc` at
  its ALU resolve — EX3, @`T+7` — visible @`T+8` (mask/stack visibility = P4
  redirect timing). No redirect, no flush, no shadow. Because `SETRPC` sits
  immediately before its branch, its resolve (@`T+7`) is exactly one cycle
  *before* the branch's resolve (@`T+1+7`) — the two ops occupy adjacent
  slots of the same pipeline, so the lead is a property of the pipe, not of
  the latency — and `rpc` is always armed in time. *(Flagged: the exact
  arm-visibility sub-cycle — fixed to registered visible-next-cycle.)*
- **DP2 — divergent conditional branch.** ELIG @`T` (picked @`T+1`,
  `branch_in_flight` seen by the SELECT from @`T+2`; the warp cannot be
  picked); the branch resolves in EX3 @`T+7` → push `E`, `active &= ~taken`,
  **flush** + redirect to fall-through, registered at the front end and
  applied @`T+8`. Redirected fetch @`T+9` → fetch register @`T+10` → decode
  rank @`T+11` → buffer @`T+12` → **first narrowed-path ELIG @`T+12`**.
  `branch_flushes += 1`. Offsets identical to P4 mispredict; flushes even
  when statically predicted not-taken (policy note 3).
- **DP3 — `JOIN_SWITCH`** (`TOS.rpc == A`, `other_mask != 0`). ELIG @`T`, the
  pick @`T+1` enters the shadow; resolves in EX3 @`T+7` → **flush** +
  redirect to `other_pc` (applied @`T+8`), `active ← other_mask`, entry
  retained with `other_mask ← 0`. **First switched-path ELIG @`T+12`.**
  `branch_flushes += 1`. = P4 mispredict.
  A switch reached through a spent run of **N ≥ 2** same-`rpc` entries (a
  parked group that re-diverged at its own `rpc`, §2.6) pops the run first —
  the resolve cycle takes one pop and the warp's drain walk the other N−1 —
  and its redirect leaves the stack's registered slot the cycle after the
  walk's final pop, behind the ALU's own redirect if one claims that cycle:
  **first switched-path ELIG @`T+12+N`** plus any channel wait, the shadow
  held throughout. A run of 1 is the plain switch above.
- **DP4 — `JOIN_MERGE` / `JOIN` no-op** (`TOS.rpc == A` & `other_mask == 0`, restoring
  `restore_mask` and popping — draining further same-`rpc` entries in the same resolve
  [**FLAGGED**]; **or** stack empty / `TOS.rpc != A`, a pure no-op). ELIG @`T`,
  the pick @`T+1` enters the shadow; resolves in EX3 @`T+7` correct
  (fall-through predicted), **no flush**, shadow cleared @`T+7` (the SELECT
  sees it clear @`T+8` and picks the next instruction, whose verdict the ELIG
  rank registered @`T+7`). **Next ELIG @`T+7`** (its pick @`T+8`).
  `branch_flushes += 0`. = P4 correct-prediction — a 6-cycle single-warp
  shadow bubble between the two picks, hidden by warp-switching with ≥2
  resident warps. A multi-merge popping `N` entries holds the ALU `N−1`
  extra cycles **from the EX3 resolve** (the resolve pops one, the warp's own
  drain walk the rest, one per unfrozen cycle), pushing each of the numbers
  above out by `N−1`. Walks are per warp: a second warp's multi-merge
  resolving during the first's walk is charged its own full run.
- **DP5 — uniform branch under `SETRPC`.** = P4 verbatim (correct → +7 to the
  next ELIG; mispredict → +12). No stack entry, no mask change. The `SETRPC`
  (DP1) and `JOIN` (DP4 no-op) contribute only their own issue slots and the
  `JOIN` shadow bubble.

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
0x0000_FFFF`. Branch ELIG `T_br = 5`; JOIN#1 ELIG `T_j1 = 26`. (`x1`/`x2` are
preloaded here; a shape that computes the lane condition with a leading
`CSRRS` moves `T_br` to the RAW slot behind it — `CSRRS + 10` per A1 — and
every later cycle by the same amount, see the comparison table.)

| Cycle | Fetch | ELIG (pick the cycle after) | Mask@issue | Divergence / redirect event |
|---|---|---|---|---|
| 1 | I0 `SETRPC`(0x00) | — | — | |
| 2 | I1 `bne`(0x04) | — | — | I0 in the fetch register |
| 3 | I2(0x08, pred n/t) | — | — | I0 in the decode rank; I1 in the register |
| 4 | — (three in flight) | I0 `SETRPC` | M | arms `rpc=0x18` @resolve 11 (vis 12); no shadow (DP1) |
| 5 | — (I0's pop lands at this edge) | I1 `bne` | M | branch `T_br=5`; fwd pred not-taken; picked @6, shadow seen from 7 |
| 6 | I3(0x0c) | — (I2 judged; the SELECT @7 refuses it: shadow) | — | `SETRPC` published |
| 7 | I4 `j`(0x10) | — (shadow) | — | `bne` published; `SETRPC` on the face |
| 8 | — (three in flight) | — (shadow) | — | `bne` on the face; `SETRPC` in EX0 |
| 9 | — | — (shadow) | — | `bne` in EX0; the `j`'s arrival corrects the PC to 0x18 (unused: the gate is closed) |
| 10 | — | — (shadow) | — | `bne` in EX1 |
| 11 | — | — (shadow) | — | `bne` in EX2; `SETRPC` resolves @11 — one cycle ahead of its branch, as DP1 requires |
| 12 | — | — (shadow) | — | `bne` resolves in EX3 @12 **DIVERGENT** (DP2): push `E{rpc 0x18, other_pc 0x14, other_mask T, restore M}`; `active←Mif`; redirect fall-through 0x08 asserted, registered at the front end; `branch_flushes+1` |
| 13 | — (flush) | — (shadow) | — | the registered redirect applies: buffer flushed, PC←0x08; shadow cleared by fetch (seen 14) |
| 14 | 0x08 I2 (if A) | — | — | redirected fetch |
| 15 | 0x0c I3 (if B) | — | — | I2 in the fetch register |
| 16 | 0x10 I4 `j` | — | — | I2 in the decode rank |
| 17 | — (three in flight) | I2 (if A) | **Mif** | first narrowed-path ELIG `= T_br+12` |
| 18 | — (I2's pop lands at this edge; the `j`'s arrival corrects the PC to 0x18) | I3 (if B) | **Mif** | |
| 19 | 0x18 I6 `JOIN` | I4 `j` (JAL) | Mif | JAL pred-taken→0x18; picked @20, shadow seen from 21 |
| 20 | 0x1c I7 | — (shadow) | — | JAL published |
| 21 | 0x20 | — (shadow) | — | JAL on the face |
| 22–25 | — | — (shadow) | — | JAL walks EX0 / EX1 / EX2 / EX3: resolves @26 correct |
| 26 | — | I6 `JOIN` #1 | Mif | `T_j1=26` (= JAL+7: its verdict stands from this ELIG, the SELECT @27 sees the shadow clear); `TOS=E`, `rpc` matches |
| 27–32 | — | — (shadow) | — | `JOIN` picked @27; walks ACT / face / EX0 / EX1 / EX2 |
| 33 | — | — (shadow) | — | `JOIN` resolves in EX3 @33 **JOIN_SWITCH** (`other_mask=T≠0`, DP3): redirect `other_pc 0x14` registered; `active←Melse`; `E.other_mask←0` (entry retained); `branch_flushes+1` |
| 34 | — (flush) | — (shadow) | — | the registered redirect applies; shadow clear seen 35 |
| 35 | 0x14 I5 (else C) | — | — | redirected fetch |
| 36 | 0x18 I6 `JOIN` | — | — | |
| 37 | 0x1c I7 | — | — | |
| 38 | — | I5 (else C) | **Melse** | first switched-path ELIG `= T_j1+12` |
| 39 | — | I6 `JOIN` #2 | Melse | JOIN `T=39`; picked @40 (shadow seen from 41); `TOS=E` |
| 40–45 | 0x20; — | — (shadow) | — | `JOIN` walks ACT / face / EX0 / EX1 / EX2 |
| 46 | — | I7 (next) | **M** | `JOIN` resolves in EX3 @46 **JOIN_MERGE** (`other_mask=0`, DP4): `active←restore M`; pop `E`; no flush; the SELECT @47 picks the reconverged I7 (full mask) |

The JAL's own chain is the DP-arithmetic spelled out once: ELIG @19, EX3 @26,
shadow clear seen by the SELECT @27, so the `JOIN` behind it issues at ELIG
@26 = `19 + 7` — a correct-resolve spacing, not a flush.

**Observables:** the reconverged instruction issues at ELIG @**46** (stamp
50); `branch_flushes += 2` (the divergent `bne` and the `JOIN_SWITCH`); peak
stack depth **1** (a single entry, retained across the switch, popped at the
merge); the `JOIN` static instruction is issued **twice** (SWITCH then
MERGE); mask sequence `M → Mif → Melse → M`. The divergent path costs **18
cycles** over the uniform pass of the same binary (F2's @28): **5** for the
divergent `bne`'s flush against F2's correct resolve (`T_br+12` vs
`T_br+7`), and **13** downstream of the shared `JOIN` — 12 for the
`JOIN_SWITCH` refill plus 1 for the second `JOIN`'s issue slot, against the
single correct resolve F2 pays there.

### F2 — Uniform not-taken branch through the instrumented shape: instrument-all overhead *(exact)*

Same binary as F1, but the `bne` is **uniform not-taken** (all active lanes fall
through). Per DP5 the branch is pure P4 (correctly predicted not-taken → no flush);
`SETRPC` arms `rpc` harmlessly; the `JOIN` sees an **empty stack** → no-op (DP4). The
else body is never fetched.

| ELIG cycle | Instruction | Mask | Event |
|---|---|---|---|
| 4 | I0 `SETRPC` | M | arms `rpc` (no effect); no shadow |
| 5 | I1 `bne` | M | uniform, fwd pred not-taken; picked @6, shadow seen from 7 |
| 12 | — (shadow) | — | `bne` resolves in EX3 @12 **correct** (DP5); no flush; no push; no mask change; the SELECT @13 sees the shadow clear |
| 12 | I2 (if A) | M | `= T_br+7` (verdict from ELIG 12, picked @13) |
| 13 | I3 (if B) | M | |
| 14 | I4 `j` (JAL) | M | pred-taken 0x18; picked @15, shadow seen from 16 |
| 21 | — | — | JAL resolves @21 correct; the SELECT @22 sees the shadow clear |
| 21 | I6 `JOIN` | M | `T=21`; picked @22 (shadow seen from 23); stack empty |
| 28 | — (shadow) | — | `JOIN` resolves in EX3 @28 **no-op** — like a correctly-predicted branch (DP4); no flush |
| 28 | I7 (next) | M | reconverged; picked @29, stamped 32 |

**Bare comparison** (identical code with the `SETRPC`/`JOIN` removed): `bne`
ELIG @4 (P1), correct @11, `if A`@11, `if B`@12, `j`@13, `next`@**20**
(stamped 24).

**Overhead of instrument-all on a uniform branch = 8 single-warp cycles** (28 − 20):
`SETRPC`'s issue slot (+1) + the `JOIN`'s issue slot (+1) + the `JOIN`'s 6-cycle
shadow bubble (+6). The six shadow cycles are the *only* part that vanishes with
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
region (contrast the stale two-entry-per-region spec text; see flags). Key ELIG
cycles (each divergent branch and each `JOIN_SWITCH` is a DP2/DP3 **+12**
refill; each `JOIN_MERGE` and each `j` a correct EX3 resolve, so the
instruction behind it issues **+7**): `SETRPC Jo`@4, `bne_o`@5 →
`SETRPC Ji`@17, `bne_i`@18 → `inner_if`@30, `j Ji`@31 → `JOIN(Ji)#1`@38 →
`inner_else`@50, `JOIN(Ji)#2`@51 → `j Jo`@58 → `JOIN(Jo)#1`@65 →
`outer_else`@77, `JOIN(Jo)#2`@78 → **next @85**.
Four sub-paths serialized; `branch_flushes += 4` (two divergent branches, two
switches). *(Cycles tagged spot — the full frontend interleave is intricate; the
stack contents and the +12/+7 offsets are the exact invariants.)*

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

W0's divergent region (ELIG cycles 4–46, F1) contains **34** idle issue slots —
the DP2 refill (bne @5 → if A @17, idle @6–16), the JAL shadow (@20–25), the
DP3 refill (JOIN#1 @26 → else C @38, idle @27–37), and the second `JOIN`'s
shadow (@40–45). The loose round-robin scheduler (§4.3) finds **W1 eligible**
on every cycle W0 is in a shadow or refill window and issues W1's ALU ops into
those slots.

**Observables (spot):** W0's divergence **serialization latency is hidden** by W1 —
`total_cycles ≪ (W0-alone) + (W1-alone)`, exactly the A7 latency-hiding story
(§11 Principle 4) applied to divergence instead of a divide. During W0's diverged
window a new **active-lane-occupancy** counter reads `popcount(Mif)` then
`popcount(Melse)` (< 32) while W1 contributes full-mask occupancy; the aggregate SM
issue slot utilization stays high even though W0 alone is half-idle. Exact
interleave alignment requires tuning W1's chain length (cf. A7/B5) — the invariant
(W0's bubbles absorbed by W1) is the contracted result, not an absolute cycle.

### F5 — Divergent loop-exit branch (lane-varying trip count) *(key-cycle exact; flagged)*

Do-while loop; lanes `Q` run **1** iteration, lanes `P` run **2** (`M = P ∪ Q`).

```
0x00 loop: ADD body        # writes the trip counter the bne reads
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

Key ELIG cycles (per-iteration `SETRPC`): `body`@4, `SETRPC`@5, `bne#1`@**14**
— the `bne` reads the counter the `body` just wrote, so it is RAW-bound to
`body + 10` (A1), not to its back-to-back slot — (DIVERGENT, DP2 +12 flush →
exit) → `JOIN#1`@26 (SWITCH, DP3 +12 flush → loop) → `body`@38, `SETRPC`@39,
`bne#2`@48 (`body + 10` again; uniform backward, pred-taken **mispredict** →
exit, P4 +12) → `JOIN#2`@60 (MERGE, DP4 +7 no-flush shadow) → **next @67**.
The relative chain the scenario claims is therefore `bne = body + 10`,
`JOIN#1 = bne#1 + 12`, iter-2 `body = JOIN#1 + 12` (i.e. `body + 34`),
`bne#2 = body' + 10`, `JOIN#2 = bne#2 + 12`, `next = JOIN#2 + 7` (i.e.
`body' + 29`). `branch_flushes += 3` (divergent `bne#1`, `JOIN_SWITCH`, and
the ordinary uniform loop-exit mispredict `bne#2`); peak stack depth **1**;
only the *diverging* iteration pushes — the second (uniform) iteration
touches the stack not at all.

> **Measured transcription (`RefTrace F5`, `sim/tests/test_reference_traces.cpp`).**
> The test pads the body with **two independent filler instructions** between
> the counter write and `SETRPC`/`bne` (so that the loop carries a real
> per-lane trip counter without the branch's RAW wait dominating the shape).
> After each flush refill the lone warp is on §4.2's three-of-five cadence, so
> the padded body's `SETRPC` lands at `body + 5` and the `bne`'s natural slot
> at `body + 6` — but the branch is RAW-bound to `body + 10` either way: the
> counter's clear, not the back-to-back slot, is the binding term. That is a
> term on the *loop body*, not on this scenario's divergence claims, and it
> leaves every DP2/DP3/P4 refill offset untouched, so the padded loop's chain
> is the one above verbatim: `iter2_body = body + 34`, `next = iter2_body +
> 29`. Because the setup chain (`CSRRS→SLT→ADDI`) has its own one-time RAW
> stalls, the test anchors on the *measured* first-body cycle and asserts every
> later cycle as a **delta**, rather than hand-deriving an absolute loop-start
> cycle.

**Per-iteration `SETRPC` is benign under v3.** Because `SETRPC` only *arms* a
register (no push), re-executing it every iteration merely re-writes `rpc = exit`;
the stack never over-fills. (Under a two-entry `SYNC`/`DIV` scheme a
per-iteration `SETRPC` would push a fresh `SYNC` each pass and mis-reconverge, which
would force preheader-only placement — the armed-rpc scheme removes that
constraint. This is a genuine functional-correctness property of v3 worth calling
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
   shadow; F2's measured 5-cycle single-warp bubble on a no-op `JOIN` confirms it.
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
   exit merge holding exactly one cycle longer than an N=1 control. The same
   cost is charged on the switch path: a `JOIN_SWITCH` reached through a spent
   run of N ≥ 2 walks the run and its redirect leaves the stack's registered
   slot behind the walk (DP3; `test_frontend_realigned.cpp` pins the run-2
   switch two cycles behind the plain switch, `JOIN + 14` against
   `JOIN + 12`).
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

### G1 — Committed EBREAK: pick-register → observe → inhibit/flush → drain → halt *(registration hops exact; drain spot)*

```
I0: ADDI x31, x0, 0xAB   # panic cause into r31
I1: EBREAK               # PC = 0x04
```

`num_warps = 1`. Per P1, I0 is judged @4 and picked @5 (the functional
`execute()` writes `x31 = 0xAB` at that pick), and I1 (EBREAK) is judged
@5 and picked @**6**. EBREAK is **issue-consumed** like `BARRIER` (§4.9):
the SELECT rank runs `execute()` for it — which reads `r31` lane 0
(= `0xAB`, already written by I0's pick) and latches the panic
`{warp = 0, pc = 0x04, cause = 0xAB}` — pops the buffer, and produces **no**
face record, engages no execution unit, reserves no writeback slot.
`is_panicked()` is now set (latched during @6's pick). The fault registers at
the pick, `E + 1`, because that is the event the functional model executes
at (§4.8.4 point 1).

The observation edge is REGISTERED (one cycle, like P3's scoreboard visibility):
the fault latched during @6 is observed at the **top of @7**, which fires
`trigger_functional(0, 0x04, 0xAB)`, drives the `panic_issue_inhibit_` wire, and
arms `pending_panic_flush_`.

| Cycle | Issue stage | Panic FSM / control |
|---|---|---|
| 4 | ELIG I0 | — |
| 5 | pick I0 (writes x31=0xAB); ELIG I1 | — |
| 6 | **pick I1 EBREAK** → `execute()` latches panic {w0, 0x04, 0xAB}; issue-consumed | `is_panicked()` set this cycle |
| 7 | **— (inhibited: no rank runs)** | top-of-tick: observe `is_panicked()` → `trigger_functional`; drive issue-inhibit (nothing is picked or published); arm flush. Commit @7: scheduler/opcoll/gather/wb `flush()` + branch-tracker reset (the verdict, the picked record and the issue face are dropped, the pointer rewound); FSM `active_←true` (vis @8) |
| 8–12 | (panic branch — no scheduler) | FSM **drain** (step 2): poll `execution_units_drained()`; I0 is still inside the ALU pipe — on the face @7 ahead of the flush's commit, accepted @8, EX3 @11, `arbiter_consume(4)=12` (P2) |
| 13 | (panic branch) | drained → advance toward halt |
| 14… | (panic branch) | mark all warps inactive; `done_`; `STATUS.PANIC` + `STATUS.DONE` set together |

**Observables (exact):** EBREAK is picked @6; `PANIC_WARP = 0`, `PANIC_PC =
0x04`, `PANIC_CAUSE = 0xAB`, `PANIC_LANE = 0`. **No instruction is picked after
@6** — the inhibit wire makes @7 an empty pick slot (contract §4.8.4 point 3a;
the boundary-cycle commit window is closed), and the flush at @7's commit drops
whatever the ELIG rank judged alongside the EBREAK's pick. The registration →
observation gap is exactly **1 cycle**.

**Observables (spot):** drain completes within a small bounded number of cycles
(≤ `MAX_DRAIN_CYCLES`, here just the ALU writeback of I0); `STATUS.DONE` and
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

The branch-shadow live term (§4.3) holds warp 0 out of the pick while the
`JALR` is unresolved, so the EBREAK **cannot be picked** in the shadow — the
ELIG rank may judge it eligible, but the SELECT refuses it every cycle until
the resolve. The ALU resolves the `JALR` in EX3 @T+7 and redirects; fetch
flushes the buffer @T+8 (B4), discarding the EBREAK. It **never issues, never
executes, never latches a panic** — no spurious halt at any warp count
(contract §4.8.4 point 2). This is exactly the defect issue-registration
removes: a decode-registered EBREAK would fire a panic from this wrong-path
position before the branch could resolve.

### G2 — Normal ECALL termination → DONE *(retirement hops exact; DONE-visibility spot)*

```
I0: ADDI x1, x0, 7
I1: ECALL               # retires warp 0; last resident warp → SM done
```

`num_warps = 1`. I0 is judged @4 (picked @5), I1 (ECALL) is judged @**5** and
picked @**6**. Unlike EBREAK/BARRIER, `ECALL` is **not** issue-consumed: it
flows through ACT to the face and to operand collection (§4.9 contrast), and
the whole-warp retirement is applied off the operand collector's committed
output. The functional `execute()` at the pick @6 marks the warp inactive
functionally; the timing-model retirement lags by the issue-path edges
(ACT, the face, the collector's own rank), and the front end registers the
retirement once more at its own boundary (§4.2, §6.5).

| Cycle | Issue stage | Retirement / control |
|---|---|---|
| 4 | ELIG I0 | — |
| 5 | pick I0; ELIG I1 | — |
| 6 | **pick I1 ECALL** → `execute()` sets `is_ecall`, warp inactive (functional) | — |
| 7 | ACT publishes the ECALL | the words fetched ahead of the ECALL, if any are already buffered, may be picked and issue-consumed here and at @8/@9 under §4.8's carve-out; none produces a face record |
| 8 | ECALL on the face (`E + 3`) | opcoll pulls it; opcoll output committed end @8 |
| 9 | — | ECALL-retirement step reads the opcoll output (`E + 4`) → `active_.set_next(false)` + `deactivation_request_` driven; `active_` committed false end @9 — the SELECT's residency term reads the warp inactive from @**10** (`E + 5`); fetch registers the request — warp 0 still stands in the fetch scan |
| 10 | — | the registered retirement stands at the front end: warp 0's word in the fetch register (if any) is doomed; it stands in the scan one last time; fetch's residency drops end @10 |
| 11 | — | warp 0 out of the fetch scan; the word fetched @10 (if any) is doomed at its arrival |

**Termination.** At the end of a tick, the SM halts when `all_warps_done()` **and**
`pipeline_drained()` both hold (spec §4.7 / §6.5). Once warp 0 is inactive
(committed end @9) and I0's ALU writeback (`arbiter_consume(4)=12`) has
drained, the SM raises `STATUS.DONE`.

**Observables (exact):** ECALL is picked @6 (its face @8); the warp is
functionally inactive from @6 and timing-inactive (committed) from @10; no
instruction past the ECALL reaches a unit — a word fetched past the `ECALL`
that reaches the buffer at or after @10 is never picked (the warp is inactive to
the SELECT rank), any picked at @7–@9 is issue-consumed without a face record,
and any fetched @9 or @10 is doomed at the front end.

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
`sim/tests/test_reference_traces.cpp` (full-pipeline groups A, B, D, E, F) and
`sim/tests/test_reference_memory_traces.cpp` (subsystem-direct group C,
ticking coalescing→cache→memory-interface→gather one cycle at a time in the
exact `TimingModel::tick()` order), with the memory groups additionally checked
against `sim/tests/test_memory_path_composed_timing.cpp`, whose four composed
pins run the same chain at the shipped banked port. Every full-pipeline
number below is derived at the ELIG anchor of P1 (first evaluation @4, stamped
`issue_cycle = E + 4`) and compared against the stamped `issue_cycle`s
`PipeRun` records. Groups A, B, D, E and F match the reference with **no
divergence**. The memory groups (P5, C, D) are derived from §5.1–§5.6.1's
normative schedules and match on every edge, at both line-port pins; two hops
in P5 were **fixed by reading rather than derived free** and are recorded as
flags, not as measurements — see
[Ambiguities — resolution](#ambiguities--resolution-against-the-simulator).
Group E's three absolute-cycle cases (E1/E4/E5) match, including the two
flagged sub-cycle hops (the FIFO-accept/SMEM-request intra-unit timing and
the accept→grant→fill-decision two-hop reading); their chain is anchored on
the orchestrator's accept cycle `A = E + 4`, and everything from `A` on is
independent of the issue stage's depth. Highlights, with measured actuals:

| Check | Reference | Measured | Verdict |
|---|---|---|---|
| First evaluation / stamped `issue_cycle` (P1) | ELIG 4 → stamp 8 | 8 (commit 12) | ✅ exact |
| Lone streaming warp's cadence (P1: §4.2's gate against committed occupancy, the pop at the SELECT edge) | 3 of every 5 — stamps 8, 9, 10, 13, 14, 15, 18 | 8, 9, 10, 13, 14, 15, 18 | ✅ exact |
| Independent-issue spacing (short runs) | 1/cycle | 1/cycle | ✅ |
| ALU ELIG→writeback offset (P2); stamped span `commit − issue_cycle` | 8; 4 | 8; 4 | ✅ |
| A1 RAW ALU→ALU (stamp diff = ELIG diff) | 10 | 10 | ✅ |
| A2 RAW MUL→ALU (4-lane drain tail, `6 + ExecLat(4+7)`) | 17 | 17 | ✅ |
| A3 RAW DIV→ALU (`INT_MIN/1` → K = 272, reserved-slot drain @E+279) | 281 | 281 | ✅ |
| A4 WAW hold; final `x5` (no reorder) (`10/2` → K = 48, opportunistic drain @E+55) | 57; ADD-last | 57; ADD-last | ✅ |
| A5 WAR not tracked (stamp diff) | 1 | 1 | ✅ |
| A8 second-divide issue (serialized end-to-end on the single-slot unit, `INT_MIN/1`; busy falls with the drain, travel window 5) | ≥ 272 (≈ K + 8 = 280, operand-dependent) | 280 | ✅ |
| B2 forward-taken redirect (stamp diff from the op ahead of the branch) | 13 (`T+12` from the branch) | 13 | ✅ exact |
| B3 JAL correct, target behind the shadow (stamp diff) | 7 (`T+7`) | 7 | ✅ exact |
| B4 JALR always-mispredict redirect | 12 (`T+12`) | 12 | ✅ exact |
| B-loop predictions / mispred / flush | 5 / 1 / 1 | 5 / 1 / 1 | ✅ |
| P5.1 front end, LD/ST accept → cache accepts | 13 | 13 | ✅ exact |
| C1 coalesced-**hit** cmd → writeback request (`N+11`) | 12 | 12 | ✅ exact |
| C2 coalesced-**miss** cmd → MSHR allocate | 3 | 3 | ✅ |
| C2 allocate → read on the wrapper face (publish + warm-up) | 2 | 2 | ✅ (flagged hop) |
| C2 cmd → `B` (`MEM_LATENCY+5`) | 22 | 22 | ✅ exact |
| C2 `B` → install grant | 5 | 5 | ✅ |
| C2 install grant → the primary's lanes (`N_fill+N+7`) | 9 | 9 | ✅ |
| C2 lanes → writeback request stands (`W+4`) | 4 | 4 | ✅ |
| C2 net cmd → writeback request (`MEM_LATENCY+23`) | 40 | 40 | ✅ exact |
| C3 within-entry group cadence, all-**miss** form | 5 | 5 | ✅ exact |
| C3 within-entry group cadence, all-**hit** form | 6 | 6 | ✅ exact (`test_coalescer_two_slot`, `test_line_port_beats`) |
| Across-entry accept cadence, distinct warps / same warp (banked) | 6 / 12 | 6 / 12 | ✅ exact |
| C5/C5b store cmd → write-through staged at the port (`N+9`) | 13 (banked) | 13 | ✅ exact |
| C5b written-around store: external reads; MSHRs allocated | 0; 0 | 0; 0 | ✅ |
| C5c `read_screen_hold_cycles`, minimal store→load pair | 0 | 0 | ✅ |
| C6 5th distinct miss stalls `MSHR_FULL`; one read per unique line | yes; yes | yes; yes | ✅ |
| D1 cold miss, the load's stamp / arbiter commit / dependent's stamp (banked) | 8 / 67 / 73 | 8 / 67 / 73 | ✅ exact |
| D1 cold miss, LD/ST accept → arbiter commit (banked) | 59 | 59 | ✅ exact |
| D1 dependent judged after the gather writeback | commit+2 (stamped commit+6) | commit+6 stamped | ✅ |
| E1 single-TMMA completion from idle (`E=4`, `A=8`) | 40 | 40 | ✅ exact (chain anchored on the accept; the flagged hops are E-a/E-b, see resolution 8) |
| E4(a) `TMEMRD` behind a `TMMA`, counter-ungated: stamp / span | `ELIG(TMMA)+5` = 9; 4 | 9; 4 | ✅ |
| E4(b) `TMEMRD` unit-accept after the `TWAIT` drain / stamped commit−issue span | `C+6`; 4 | `C+6`=46; 4 | ✅ |
| E5 first post-`TWAIT` dependent stamp | `C+6` | `C+6`=46 | ✅ |
| F1 (the `CSRRS`-led shape: `T_br = CSRRS+10 = 14`) if A / if B / else C / next stamps | 30 / 31 / 51 / 59 | 30 / 31 / 51 / 59 | ✅ exact |
| F1 flushes / mispredicts / predictions | 2 / 0 / 2 | 2 / 0 / 2 | ✅ |
| F2 instrumented next / bare next stamps; overhead | 32 / 24; 8 | 32 / 24; 8 | ✅ exact |
| F1 negative control (uniform condition, `CSRRS`-led): next stamp; vs F2 | 41; +9 | 41; +9 | ✅ exact |
| F3 (`CSRRS`-led) inner_if / outer_else / next stamps; flushes | 43 / 90 / 98; 4 | 43 / 90 / 98; 4 | ✅ |
| F5 iter-2 body − iter-1 body; next − iter-2 body | 34; 29 | 34; 29 | ✅ exact |
| F5-multi exit-merge tail, N=1 / N=2 | 29 / 30 | 29 / 30 | ✅ exact |

**Where the memory numbers come from.** The Group C rows are the subsystem
harness's milestones at the one-beat anchor; its cycle origin coincides with this
document's `X = 1`, so its absolute cycles *are* the ones tabled in Group C:
`t_cmd` 5 (the meta pop), `t_miss` 8 (`C`), `t_extread` 12, `t_fill` 35 (the
install's grant), `t_wb` 47 — the last being the cycle whose commit makes the
request readable at 48. Each milestone is "the cycle whose commit made the
signal visible", which is this document's event cycle for anything registered
that cycle and one less for anything read the cycle after. The banked rows are
`test_memory_path_composed_timing.cpp`'s composed pins, whose tick 1 is the AGU
accept: client face 14, external read 18, write-through 27, hit writeback request
28, miss writeback request 50 — the last two under the same
one-less-than-readable convention. The cadence rows are
`test_coalescer_two_slot.cpp`'s. D1 is the full-pipeline run: the load's stamped
`issue_cycle` (its unit accept) 8, its arbiter commit 67, the dependent's stamped
`issue_cycle` 73 — none of them ALU-depth-dependent: the load's clear is driven
by the gather writeback, and the dependent's stamp is its own unit accept, four
issue-path edges after the evaluation that admitted it (which is itself two
cycles after the commit).

**What is still derivation-only.** C4a and C4b are not measured as whole traces
— their structural facts (one external read per line, chain order, the
freed-this-cycle-not-reusable rule) are asserted by `test_cache_mshr_merging`,
but no test pins their drain cycles, and C4b's trailing-secondary grant carries
the row-turnaround flag. C5c's **positive** screen case is likewise unmeasured on
this shape by construction: the derivation says a free-draining write buffer
cannot produce a hold, and `test_cache_write_around.cpp` corroborates it from the
other side — it has to block the drain outright to open the window. C3's all-hit
cadence is now measured too: `test_coalescer_two_slot`'s two-group entry and
`test_line_port_beats`'s residual case both pin the promoted group at the client
face's own six.

D2 and the remaining Group-C structural facts are asserted by the standing
suite: `test_cache` (coalesced-hit 32-slot fill, MSHR exhaustion),
`test_cache_mshr_merging` (same-line `external_reads == 1`, secondary drain
ordering, the registered MSHR file's free→reuse gap), `test_cache_write_around`
(the write-around fork, the screen, no pin on a write-through),
`test_l1_client_face` (the two outcome cycles, the read warm-up, the row-qualified
store turnaround, the drain-anchored MSHR window), `test_line_port_beats` and
`test_l1_bank_cost` (the phased walk's charge and priority), `test_coalescing`
and `test_coalescer_two_slot` (32-way serialization and the two entry cadences),
and `test_instruction_latency` (load preempts fixed-latency writeback →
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
| C1 | writeback-request cycle (`C+N+11`); external reads=0; cache hits=1 |
| C2 | the five P5 edges (allocate, `B`, install grant, lanes, request); external reads=1; cache misses=1; MSHR occupied to its own drain |
| C3 | writeback-request cycle (+186 vs C1); per-group cadence 6 hit / 5 miss; cache hits=32 |
| C4a | external reads=1 for the shared line; the secondary's lanes one port period behind the primary's; serialized writeback requests |
| C4b | external reads=1 for the shared line (the store contributes none); chain order load→store→load; post-store value at the trailing load secondary; chain-pin lifetime (install grant → last release); the trailing secondary's grant cycle (row-turnaround flag) |
| C5 | no writeback / no scoreboard clear; write-buffer occupancy 1 for one cycle; nothing pinned |
| C5b | identical cycles to C5; external reads=0; MSHRs allocated=0; masked (partial-byte-enable) write-buffer entry; L residency unchanged; neither `MSHR_FULL` nor `LINE_PINNED` reachable |
| C5c | external write admitted before the external read (`C+N+10` vs `C'+5`); MSHRs allocated=1 with nothing pinned; `read_screen_hold_cycles`=0 on this shape; post-store load value |
| C6 | `MSHR_FULL` stall window (act → the first drain's release + 1); one external read per unique line |
| C7 | the hit path refused for the occupant's `N`; the `line_port_wait_*` counter of whichever path lost ≥ 1; priority not re-decided after the rank's load |
| D1 | dependent judged eligible at arbiter commit + 2 (stamped commit + 6); clear-via-gather (not a fixed offset); front end = 13 of the total |
| D2 | `fixed_writeback_preempted_cycles≥1`; `total_cycles` +1; frozen-cycle issue gap |
| E1 | absolute `TMMA` completion cycle from idle (`tensor_mma_count` delta) |
| E2, E3 | relative completion spacing/identity — covered by the dedicated tensor suite, not re-added here |
| E4 | `TMEMRD` stamped `issue_cycle` ((a) `ELIG(TMMA)+5`, counter-ungated; (b) completion+6 behind the `TWAIT` drain); `commit_cycle - issue_cycle` (ordinary ALU offset); `tmemrd_parity_gate_cycles == 0` in both (neither read falls inside an accumulate window, §4.3 gate inert) |
| E5 | first post-`TWAIT` dependent op's stamped `issue_cycle` (= completion+6) |
| E6 | SMEM grant/fill-window timing (`tensor_stream_smem_blocked_cycles`) — covered by the dedicated `test_smem_stream_arbitration.cpp` suite, not re-added here |

---

## Ambiguities — resolution against the simulator

Each was a point where the spec under-determines a sub-cycle boundary and the
reference **fixed a choice**. Status after running the comparison:

1. **First-issue cycle and the anchor (P1).** **RESOLVED — matched.** The
   first instruction is judged at ELIG 4 and its stamped `issue_cycle` is 8:
   fetch @1, the fetch register @2, the decode rank @3, the buffer @4 — the
   front end's three registered edges (§4.2) — then the issue stage's SELECT
   @5, ACT @6, the face @7 and the unit accept @8 (§4.3). **The anchor of every
   absolute cycle here is the ELIG cycle**, the evaluation whose verdict the
   pick consumes; the stamped cycle sits four registered edges behind it.
   Relative to a machine whose scan, pick and face were a single cycle, three
   things sit later on the axis and nothing else does: the two extra ranks
   on the issue path (SELECT and ACT, so every stamp and every unit-relative
   event is `+2` from its ELIG), and the writeback arbiter's registered
   committed pulse ahead of the scoreboard's own latch, which puts a
   dependent's evaluation at `consume + 2` rather than `consume + 1`
   (§4.7/§8 — the RAW gaps in Group A are `+3` from a single-cycle
   scan's, the redirect distances in Groups B and F `+2`, and a
   correct-resolve spacing `+1`, because the shadow is consumed by the pick
   rather than re-judged by the scan). Everything anchored on a unit's accept
   cycle — the whole of P5, Group C, the E-group chain from the orchestrator's
   accept — is untouched by the depth of the issue stage. The lone-warp
   streaming cadence (3 of 5) follows from the same two facts: the capacity
   gate reads committed occupancy and the pop lands at the SELECT edge, so
   the judged head is counted for one cycle longer than a same-cycle pop
   would count it. All of it is measured exactly (`RefTrace calibration`).
4. **Non-pipelined divide structural-hazard gate (A8).** **RESOLVED — matched
   (mechanism updated for the no-overlap narrow divide).** The scheduler
   blocks a second DIV on the divide unit's backward busy signal
   (`current_busy()`, **full occupancy** — held from accept until the buffered
   result drains through the writeback port, §4.6) plus a travel window
   `kDivideTravelWindow = 5` (the ELIG→accept transit before `busy_` is
   observable; derivation: ELIG @E → pick @E+1 → ACT @E+2 → face @E+3 →
   accept sets `busy_` @E+4 → readable by the ELIG rank @E+5, so the
   evaluations `E+1 … E+4` are refused by the window and every later one by
   the wire). For the pinned worst-case operands (`INT_MIN/1`, `K = 272`)
   the busy wire falls with the reserved-slot drain at `E + 279` and reads
   clear at `E + 280`, which is the evaluation that admits the second
   divide: measured stamps 280 apart (`K + 8`); the test asserts the
   serialization as a lower bound (`≥ kDivideWorstCompute = 272`) because
   the latency is operand-dependent. Two same-unit divides serialize
   end-to-end on the single-slot unit.

   **Divide reserved-slot vs opportunistic drain (A3/A4).** **RESOLVED —
   matched.** The decoupled writeback preserves the early-exit drain timing
   for the single-warp/idle-port reference traces: a `K`-cycle divide loads
   its completion slot at `E + 6 + K` (accept `E+4`, compute occupancy
   `K + 2`, the push stage) and, with an idle port, drains OPPORTUNISTICALLY
   the moment the slot is occupied (`arbiter_consume = E + 7 + K`); the
   dependent is judged two cycles after that (P3), so the spacing is
   `K + 9`. A4 (`K=48`) drains @E+55 (early, far before its reserved slot
   @E+279), giving the WAW spacing 57. A3 (`K=272`, the worst case) has no
   opportunistic window — the result is due at its reserved slot the instant
   it appears, draining @E+279, giving the RAW spacing 281. The seed/deadline
   constant (`kDeadlineOffset = kDivideWorstCompute + 2 = 274`, the
   accept→reserved-slot logical-clock offset) is derived cycle-by-cycle and
   cross-checked at both endpoints (K=24 → 248 slots of opportunistic
   window; K=272 → due at load). The measured A3/A4 cycles match the
   hand-derivation exactly.
2, 3. **Memory miss latency (P5's cache↔memory edges).** **RESOLVED — the
   schedule is normative now, and it matches.** §5.3's controller schedule and
   §5.6.1's screen warm-up pin what used to be estimated: the MSHR file acts at
   `C+3`, the read is published at `C+4` and takes the wrapper face at `C+5`, and
   the fill FSM takes the returned line at `B = C + MEM_LATENCY + 5`. From `B` the
   install/replay split is fully stated (P5.3), and the harness measures every
   one of those edges exactly (`t_extread` 12, `t_fill` 35, `t_wb` 47 at `C = 8`).
   Two residues, both narrower than the original item:
   - **Where the warm-up cycle sits** is a reading, not a measurement (the P5.2
     flag). The reference places it on the publication cycle, so the read takes
     the face at `C+5`; a reading that puts the warm-up *after* publication moves
     every miss-side cycle in this document by +1. The reading taken here needs
     no register the spec does not describe, and it agrees with the simulator —
     but it was **fixed after the comparison, not derived free**, so it is
     recorded as consistent, not resolved.
   - **The attribution of the single wrapper cycle** between the face and the
     backend's in-flight set — submit→admit versus response-read — remains
     unobservable from outside the interface. The *net* is firm.

   The old form of this item (the reference over-counting the fill region by one
   cycle because it inserted a registered edge between the fill and the gather's
   request) no longer applies at all: the spec now states the gather file's
   request pipeline explicitly — completion readable at `W+1`, pick, two-cycle
   value read, request standing at `W+4` — and the arbiter consumes the standing
   request in that same cycle, so there is exactly one place for that `+1`-shaped
   cost to live and it is inside the stated three.
5. **Addr-gen → FIFO → coalescing handoff (D1).** **RESOLVED — pinned and
   measured.** What was a soft edge is now a stated schedule: §5.1's `BEATS+1`
   walk plus its meta-push row, the FIFO's show-ahead cycle, and §5.2's
   X-relative slot table give `A → C = 13` cycles with no estimate anywhere in
   it (P5.1). The composed harness measures exactly 13 from the AGU accept, and
   the full-pipeline D1 chains off it. This front end is now the largest single
   term in a hit's load-use latency, so it is contracted rather than parenthetical.
6. **Fixed-backend write-completion latency (C5).** **PARTLY COVERED; the
   pin half is RETIRED.** The harness confirms the store write-through path
   (record staged, no gather use, external write drained) and the composed pin
   fixes its cycle at `C+N+9` — that part stands. The other half of this item used
   to be the write-ack **pin**'s release cycle, and under write-through +
   no-write-allocate that mechanism no longer exists: a write-through pins nothing
   (§5.3.1), the only pin is the chain pin (C4a/C4b), and the write-completion
   channel carries no cache-side accounting at all (§5.3.3). The residual
   ambiguity is narrower than before and purely backend-side: the spec fixes no
   write-completion latency for the `fixed` backend (§5.6 pins
   `external_memory_latency_cycles` for *reads*; §5.6.1's simulator note gives
   DRAMSim3 an explicit `dramsim3_write_commit_latency_tck` and gives the `fixed`
   backend nothing). Since nothing in the cache observes the completion, this is
   unobservable except through kernel-completion timing (G2) — where it is already
   tagged spot. **Flagged, not resolved.**

   **The coalescer's entry-to-entry turnaround (C5c).** **RESOLVED — stated.**
   §5.2's slot schedule and §5.3's outcome channel pin all three turnarounds
   (within-entry `outcome+3`, across-entry `retire+1` bounded below by the client
   cadence, same-warp 12), so the shape sensitivity this item used to carry is
   gone. Its consequence flipped sign in the process: with the turnarounds pinned,
   **no minimal store→load pair can land inside the screen's residency window on
   the `fixed` backend at either line-port pin**, so `read_screen_hold_cycles`
   reads 0 rather than 1 and the ordering is carried by the store record's head
   start at the port. The screen still covers the general case (a blocked or
   backlogged drain); it is simply slack on the minimal shape.

   **Still open: the read-ordering screen's granularity (C5c).** Whether §5.3.2's
   screen defers the read *submission* alone or the whole miss command is not
   stated; the reference fixes the submission-only reading and records the two
   observables that distinguish them (MSHR occupancy on the held cycle, and what a
   second same-line access finds meanwhile). **Open**, and unexercised by any
   trace here since the screen does not fire on them.

   **Still open: written-around-store counter attribution (C5b).** Whether a store
   miss that allocates and fetches nothing increments the cache miss counter is not
   stated; the reference takes the tag-verdict reading. The simulator agrees —
   `write_around_store_misses` is documented as a subset of `store_misses` — but
   that is a counter definition in the model, not a sentence in the spec. **Open.**

   **New: the row-qualified store turnaround (C4b).** The spec states a
   reader-waits-for-the-writer rule only for an **install** (the primary's replay
   is granted after the install completes, not at the install's own regrant) and,
   for the command path, an interlock that keeps a command off the port while an
   install into its row is pending. It does not say whether an ordinary **store
   compose** qualifies a same-row reader the same way. The timing model applies
   one (a same-row read grant lands at `G+N+3`); the reference derives C4b without
   it and flags the difference in place. The observable is the trailing chain
   member's grant cycle plus `line_port_wait_drain_cycles`. **Open.**

   **New: the sustained-rate formulas below the design point (P5.6).** §5.3's
   client-face rate is `max(6, N)` for port-consuming commands, stores
   included (the two-record store path keeps the record path out of the
   store's period), calibrated at the shipped four-beat geometry; at the
   one-beat anchor the six-cycle recurrence is the attempt pipeline itself, so
   the clamp is the rule's own floor. Only the
   regression anchor is affected — at `N = 4` the two readings coincide.
   **Open (anchor-only).**
7. **MSHR free → reuse (C6).** **COVERED + a test-only judgment call
   surfaced.** Exhaustion behavior (distinct missing lines against 4 MSHRs → a
   later miss stalls `MSHR_FULL`) matched, with exactly one external read per
   unique line. **Judgment call:** the *address layout* is itself a
   memory-subsystem variable — a stride of the `(i % k) * LINE_SIZE * 1000` shape
   aliases lines into the **same direct-mapped set** (set = `(addr/128) mod
   num_sets`), so one line conflict-evicts another and a later same-line lane
   re-fetches, inflating the read count — a real cache behavior, but an artifact
   of the chosen addresses rather than a sim divergence. A `(i % k) * LINE_SIZE`
   layout keeps the lines in distinct sets and isolates pure exhaustion. `test_cache_mshr_merging` ("MSHRFile slot
   freed this cycle not reusable until next") pins the registered free→reuse `+1`.

   **Widened by the drain-anchored window.** An entry's occupancy now runs to its
   **own drain**, not to its install (§5.3.1): the release is presented at the
   drain's grant + 1 and the registered file makes the slot reusable one cycle
   after that. The exhaustion *window* is correspondingly wider than a
   free-at-install file's, while the *stall* on this shape is short, because the
   coalescer's 7-cycle within-entry cadence has already spread the four
   allocations across most of a fill (C6).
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
   and moves residency (not admission) one cycle later. Together those landed
   on `A + 62` for an accept at `A` — **70** at the ELIG anchor. The
   dot-product-unit array (§4.6.1) then replaced the `2·array_dim` traversal
   with a 2-stage adder tree (`L` 36 → 6), a pure shift onto `A + 32` —
   **40** at the ELIG anchor (`E = 4`, `A = 8`), which is what `RefTrace E1`
   asserts, with `RefTrace E2`/`E3` (doc E4/E5) chaining off the same `C` at
   `C+6 = 46`. That agreement is
   real but was *not* obtained blind, so flags E-a and E-b are recorded as
   **consistent with the simulator**, not as independently resolved by it;
   the original blind match on the pre-buffer chain remains the stronger
   evidence for the hop count itself, which the re-derivation carries over
   unchanged. E6's `tensor_stream_smem_blocked_cycles == 6` cross-check is
   invariant to E-b (it pins the window's width, not its placement). A second,
   unit-level arm's-length corroborator exists for the shape of the chain:
   `sim/tests/test_tensor_stage_buffer.cpp`'s start-gate and grant-window
   cases work the same `accept → +2 → decide → 4 reads → tile start` offset
   and the same 6-cycle grant window on a directly-ticked orchestrator fixture,
   and additionally pin the negative — the grant is released while the tile
   is still streaming and the op still in flight, not because the work
   finished.
   The counter-decrement-visibility rule reused in E4/E5 (`C+1`) was
   already independently corroborated by the pre-existing
   `twait_release_cycle == completion + 1` convention in
   `test_tensor_orchestrator.cpp`/`test_twait_interlock.cpp`.

### Residual open items

1. **Attribution of the single wrapper cycle** between the port and the backend's
   in-flight set — submit-vs-admit vs. response-read (item 2/3 above). The net is
   pinned; splitting it needs memory-interface `in_flight_` instrumentation, which
   neither the public accessors nor the contract currently expose. This one is a
   *measurement* limit, not a spec silence.
2. **Placement of the read's screen warm-up cycle** (P5.2). A spec silence worth
   ±1 on every miss-side cycle here; the reading taken agrees with the simulator
   but was fixed after the comparison.
3. **Read-ordering screen granularity** — submission-only vs. whole-command defer
   (C5c). A spec silence, distinguishable by MSHR occupancy on the held cycle.
   Unexercised by any trace here, since no minimal shape fires the screen.
4. **The row-qualified store turnaround** (C4b). A spec silence: the
   reader-waits-for-writer rule is stated for an install, not for a store compose.
   Worth 3 cycles on a trailing chain member's grant.
5. **Written-around-store counter attribution** (C5b). A spec silence about
   counter definitions, not about timing.
6. **`fixed`-backend write-completion latency** (C5/G2). A spec silence with no
   cache-side observable, reachable only through kernel-completion timing.
7. **`N`-linear client-face rates below the design point** (P5.6). A spec silence
   that affects only the one-beat regression anchor; at `N = 4` the readings agree.

None of the seven moves a §5.4 ordering guarantee, and none is load-bearing for
the composites in P5: items 1, 2 and 7 are ±1-shaped, items 3–6 are about
counters, silences and one grant cycle in a spot scenario.
