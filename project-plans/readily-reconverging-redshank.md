# readily-reconverging-redshank — the reconvergence stack in RTL

**Unit:** `rtl/core/reconv_stack.sv` — the per-warp active mask, armed rpc and
parked-group stack of spec §2.6.

**Why now.** With the front end landed, `project_status.md` puts the remaining
sim-only SM logic at four items — the host CSR block, the DMA loader, the panic
controller and the reconvergence stack. The other three are control plane; this
is the only one with a datapath, and it is the one whose ports three landed
units already carry as PROVISIONAL:

| Consumer | Face today | Where |
|---|---|---|
| `alu_unit` | `jn_valid`/`jn_outcome`/`jn_next_pc`/`jn_drain_n` in, `dv_push_*` out | `core/alu_unit.sv:105-113,197-203` |
| `warp_scheduler` | `mask_q[NUM_WARPS][LANES]` in, TB-supplied | `core/warp_scheduler.sv:445-451` |
| `issue_cluster` | both hoisted to the cluster edge | `core/issue_cluster.sv:39-41,142-152` |

So the interface was designed against this unit. The work is to build it, not to
negotiate its edges — with the three exceptions recorded under *Decisions* below.

---

## 1. What §2.6 actually requires

Per-warp architectural state, all owned here:

- **Active mask** — 32 bits, all-ones at launch.
- **Armed rpc** — `{valid, addr}`. `SETRPC` sets it; the next instruction
  consumes it (a divergent branch) or clears it (anything else).
- **Parked-group stack** — up to `divergence_stack_depth` (default 32) entries
  of `{rpc, other_pc, other_mask, restore_mask}`.

The drain loop at a `JOIN` at address `A`, read off the functional model
(`sim/src/functional/functional_model.cpp:945-985`), which is the golden model
for this unit:

```
while stack non-empty and top.rpc == A:
    if top.other_mask != 0:          # live
        mask <- top.other_mask ; next_pc <- top.other_pc
        top.other_mask <- 0          # spent, entry STAYS
        did_switch = true ; break
    mask <- top.restore_mask ; pop ; did_merge = true ; merged++
outcome = SWITCH if did_switch else (MERGE if did_merge else NOP)
```

**The load-bearing reading:** a single `JOIN` execution can pop several spent
entries **and then switch** into a live one. The functional model reports that
as `JOIN_SWITCH` with `join_entries_drained` left at 0 — so the timing model
charges it **one cycle**, no matter how many entries popped. This is not an
exotic corner: it is every iteration of the §2.6 worked example 3 (ragged loop),
where the drain pops one spent entry and switches into the next live one.

That single fact drives the whole microarchitecture, because the entry the
switch needs is **buried** below the spent run, and the stack has to be RAM.

---

## 2. Microarchitecture

### 2.1 Why the stack is RAM, and which RAM

8 warps × 32 entries × 134 b (the §2.6 entry plus the `run_below` field of §2.3)
is 34 Kbit. As flops that is 34 K registers against a design already at ~48 K ALM
on a device where ALM binds, so it has to be memory. **Which** memory is the
load-bearing choice, and the first draft got it wrong:

- **One shared `prim_ram_sdp`** (warp-major `{warp, sp}`, ~4 M10K) has one read
  port for eight warps. Every refill, every spent-mark write and every walk step
  contends, and resolving that needs a port arbiter, per-warp staleness bits, a
  posted-write buffer with read bypass, and a pending-resolve record per warp —
  all fabric spent to serialize warps that never interact.
- **A per-warp `prim_ram_mlab`** removes the contention instead of resolving it.
  Eight independent arrays: warp A's multi-entry walk and warp B's resolve
  proceed in the same cycle and never meet. No arbiter, no staleness bit, no
  pending record anywhere in the unit — that absence *is* the design.

The MLAB's **asynchronous read** (the only Cyclone V memory that offers one) is
what makes the refill free: a pop reads the new `nxt` combinationally in its own
cycle, so the cache below is coherent at every edge with no latency to hide. A
registered-read M10K would need a bypass network around a one-cycle refill just
to sustain one pop per cycle.

Cost by `prim_ram_mlab`'s rule ⌈134/20⌉ × ⌈32/32⌉ = 7 per warp, **56 MLAB, 0
M10K, 0 DSP** — derived, and P47 is authored to price it.

### 2.2 The two-deep flop cache

A RAM-resident stack cannot answer a `JOIN` inside the ALU's window
(`jn_valid` must stand at EX3, three clock edges after the dispatch face
presented the `JOIN`). So the top **two** entries of every warp's stack are
mirrored in flops (`top_q`, `nxt_q`; 8 × 2 × 134 = 2,144 flops), write-through to
the MLAB, refilled from it on a pop.

Two-deep is exactly what the §2.6 semantics demand, and one-deep is exactly not
enough — the ragged-loop merge-then-switch reads `nxt_q`. With the pair in flops
every common outcome resolves combinationally at EX3 off registers:

| Top-of-stack state | Outcome | Fields needed | Cycles |
|---|---|---|---|
| empty, or `top.rpc != A` | `JN_NOP` | none | 1 |
| `top` live, `rpc == A` | `JN_SWITCH` | `top.other_pc/other_mask` | 1 |
| `top` spent, run = 1, `nxt` live same-rpc | `JN_SWITCH` | `nxt.other_pc/other_mask` | 1 |
| `top` spent, run = 1, otherwise | `JN_MERGE` N=1 | `top.restore_mask` | 1 |
| `top` spent, run ≥ 2 | `JN_MERGE` N=run | walk (see D1) | run |

### 2.3 `run_below` — how the drain count is known without a walk

`alu_unit`'s `arm`/`drain_q` arms its drain countdown from `jn_drain_n` at EX3, one shot,
no handshake. The count is the length of the maximal run of **spent** entries at
the top sharing the top's `rpc` — up to 31 entries, unscannable in a cycle from
RAM.

It is maintained incrementally instead, from a single small field stored beside
each entry at push time:

```
run_below(E) = (run_q != 0 && top_q.rpc == E.rpc) ? run_q : 0
```

and then

- **push** E: `run_q <- 0` (the new top is live)
- **switch** into the top: it becomes spent, `run_q <- 1 + top_q.run_below`
- **pop**: the new top's run is `spent ? 1 + its run_below : 0`, read with it

`run_below` is **stable once written**: an entry can only become spent while it
is the top, which requires everything above it to have been popped — so no
entry below a live entry can change state underneath it. That is what makes the
one-shot field sound rather than an approximation.

### 2.4 Arm and clear ride the ISSUE stage, not the dispatch face

`SETRPC` arms; **any other instruction** clears. The dispatch broadcast face is
not a complete view of issued instructions — the issue-consumed ops (`BARRIER`,
`TMEMBASE`, …) never reach it, and they clear the arm. The issue stage is the
complete view and is in per-warp program order, so the arm/clear face comes off
`warp_scheduler`'s ACT rank.

The one wrinkle: a conditional branch must **not** clear at issue, because it
consumes the arm at EX3, three cycles later. It is excluded from the clear, and
its own resolve clears the arm whether or not it pushed. This is exact rather
than approximate because the branch shadow keeps the warp ineligible between
issue and resolve, so no younger instruction of that warp can reach the arm in
between.

### 2.5 Panics

`dv_push` arrives at EX3 with no knowledge of the arm or the depth, so both
§2.6 fatal causes are detected here and exported on a panic face (PROVISIONAL —
the panic controller does not exist yet):

- `dv_push && !arm_valid_q[warp]` → cause `0x6` (divergent branch, no armed `SETRPC`)
- `dv_push && sp_q[warp] == DEPTH` → cause `0x5` (stack overflow)

---

## 3. Decisions taken (user, this session)

1. **Placement** — a standalone `rtl/core/reconv_stack.sv`, not folded into the
   front end. `issue_cluster.sv:39` already calls it "the reconvergence unit";
   `warp_scheduler.sv:446`'s "deferred to the front end" is the stale wording
   and is corrected in this changeset.
2. **Drain count** — the incremental `run_below` counter of §2.3, preserving
   `alu_unit`'s `jn_drain_n` face byte for byte. The fit-closed ALU is not
   reopened, and in the end it was not touched at all: the unit identifies a
   `JOIN`'s resolve cycle by shadowing the ALU's own `e0/e1/e2` ranks with the
   ALU's advance rule, which is exactly what `alu_unit`'s `jn_*` input contract
   already asked its future producer to do.
3. **Verification reference** — the **functional model**, not the timing model.
   §2.6 gives the timing model no mask/stack registers at all, so there is no
   stage object to lockstep against. L3 binds to `FunctionalModel`'s
   `active_mask_` / `armed_rpc_` / `div_stack_`, compared at resolve rather than
   per edge. Deferred to the ladder rebuild per the settle-first rule.

### Two interface changes the plan did not anticipate

Both fall out of §2.4 and §2.5 rather than from a preference, and both are
recorded in the spec:

- **`issue_pkg::ib_entry_t.is_setrpc`** (entry width 109 → 110). §4.5 dispatches
  `SETRPC` as an arithmetic ADD with `has_rd = 0`, which makes it
  indistinguishable from `FENCE` and `CPSHAPE` downstream of decode, so the arm
  cannot be identified without a pre-decoded flag. It mirrors `is_cpshape`
  exactly — the same problem, already solved once. The width change invalidates
  P45/P46 as measurements (both parked RED already).
- **`warp_scheduler`'s `ar_*` face and the `rc_hold` / `rc_clear` pair.** The arm
  face is a pure export off the ACT rank; the address travels as its two
  ADDENDS (`ar_pc`, `ar_imm`) rather than as a sum, so the 32-bit adder lands in
  `reconv_stack` — which has a full cycle for it — instead of on a scheduler
  stage with no slack to spend. Invalidates P43/P44 as measurements (also parked
  RED already).

---

## 4. Divergence ledger (spec-vs-RTL, standing small-divergence policy)

**D1 — a spent run of ≥ 2 that terminates in a switch costs `run` cycles in RTL,
one cycle in the timing model.** The functional model reports merge-then-switch
as `JOIN_SWITCH` and leaves `join_entries_drained` at 0, so the sim charges one
cycle regardless of how many entries popped first. RTL cannot: the entries below
the flop-cached pair are in RAM and pop one per cycle. The ALU is told
`JN_MERGE` with `jn_drain_n = run`, holds the shadow `run-1` cycles, and
`reconv_stack` asserts the redirect itself on the final pop when the walk ends
at a live entry.

Reachability: needs a switched-into group to re-diverge at its own `rpc` —
nesting inside a ragged loop. `run == 1` (the ordinary ragged-loop iteration)
is **not** affected: it resolves in one cycle off `nxt_q` and matches the sim
exactly.

Note the divergence is in the conservative direction and the sim is the
optimistic side: §2.6 itself says the RAM-backed stack costs one cycle per pop,
and the sim declines to charge it on the switch path.

**It lands REGISTERED, not accepted.** That is the standing small-divergence
policy — a bring-up divergence is registered in the unit's ledger and realigned
once, at convergence — and it is the same posture every other unit in this tree
took. **The user decision it owes is at that realignment, and it is which side
moves.** The recommendation on file is to move the SIM: the RAM-backed stack
genuinely does cost one cycle per pop, so the timing model's one-cycle
merge-then-switch is the optimistic approximation and the RTL is the honest
number. Nothing forces that reading, and the alternative — keeping the sim and
accepting a permanent RTL-side overcharge on a rare path — is a legitimate call
the user may prefer once the path's real frequency is known.

**Amendment 2026-08-19 (from the post-landing front-end review): the D1
redirect goes out through a REDIRECT-CHANNEL GRANT.** As landed, the plan's
"asserts the redirect itself on the final pop" ignored that §4.2 carries one
redirect per cycle end to end while the walk is decoupled from the ALU pipe.
The review surfaced two reachable collisions — the ALU redirecting for another
warp on the walk's final-pop cycle (a coincidence class `alu_unit`'s `bs_clear`
comment already acknowledged, handled there only because the clear is a per-warp
vector), and two concurrent walks (reachable via D3's drain-busy fallback)
whose switch-ending final pops land together, where the output loop's
last-writer-wins would have silently dropped one warp's flush. The fix: a new
`rdr_busy` input (the ALU's `rdr_valid` at composition) and a lowest-index
grant over the wanting walks; a losing switch-ending final pop defers — no pop,
no state change, `rc_hold` spanning the deferral, `rc_clear` on the real last
pop (the D3 division of labour, reused). Deferral is bounded, merge-ending
final pops never wait, and the two `rdr_*` faces are never concurrent, so they
compose as a plain OR. The deferred cycles fold into this D1 entry. Two
directed smoke cases pin the grant (suite 8/329 → 10/415); both mutation-checked
in a one-off sweep (2/2), with the gate-deletion mutant failing `-Wall` lint
outright.

**D3 — the `rc_hold` / `rc_clear` shadow-clear pair has no sim counterpart.**
`alu_unit`'s drain counter falls back to a one-cycle resolve when a second
multi-merge collides with one in flight. In the timing model that is only an
under-count, because the functional model already drained the stack atomically;
in hardware it would release a warp whose stack has not finished popping.
`reconv_stack` vetoes the scheduler's shadow clear (`rc_hold`) while a warp owes
further drain cycles and pulses the clear itself (`rc_clear`) when the drain
finishes. Both halves are load-bearing — the bring-up review caught the version
with only the veto, which would have hung the warp on the fallback path, where
the ALU's resolve-cycle clear is the only one that warp ever gets. Neither costs
a term in the §4.3 eligibility scan: they gate the clear at the shadow tracker's
input, not the pick network.

**D2 — the mask update is registered.** The new active mask lands at the end of
the resolve cycle and is visible to the scheduler from the next, where the
functional model updates it atomically at execute. This is not new: `dv_push`
already works this way, and `mask_q` is declared REGISTERED forward into the
scheduler. Sound because the warp is in the branch shadow across the window.

---

## 5. Deliverables

- `rtl/core/reconv_stack.sv`, `rtl/reconv_stack.f`, `add_rtl_unit` registration
- `issue_pkg::ib_entry_t.is_setrpc` (mirroring `is_cpshape`) + `decode_unit` export
- `warp_scheduler` arm/clear face out
- `rtl/tb/reconv_stack/` smoke TB, x0 + xunique
- spec §2.6 RTL notes + §4.5 pre-decoded flag; `rtl_arch.md`, `project_status.md`,
  `fpga_resource_budget.md` (the new RAM), `UNTESTED.md` (SYNTH-PENDING + open
  exploration window), the RTL Test-Yield Log
- `rtl/synth/probes/reconv_stack/` fit assertion (P47 — authored, **not yet
  submitted**: `synth_probe_reconv_stack.sv` + `setup.tcl` + `expected.json` +
  `submit_reconv_stack.sh`, gating `mlab == 56` / `m10k == 0` / `dsp == 0` and
  slack ≥ 0)

## 6. Outcome

Landed 2026-08-18. Full regression **793/793**; RTL suite **577/577** (the unit's
own L0 at two shapes, the yosys parse, and the smoke TB in both X modes — 8
cases / 329 assertions).

**Three DUT defects surfaced during bring-up, none of them by the smoke suite** —
the finding the Test-Yield Log exists to record. Two were caught by **review**
(a `prim_ram_mlab` artifact-4 read/write address collision below `sp == 3`, and
a shadow-clear veto that would have hung a warp), one by the **yosys parse gate**
(member access on a packed-struct array element, silently mis-parsed into phantom
wires — the reason every entry in this tree travels as a flat vector). The
smoke's own value was regression coverage, not discovery.

Still owed: the L4 fit (P47 is authored but unsubmitted, so **every resource
number for this unit is derived**), and the full ladder at settle — with L3
binding to the functional model, which is unprecedented in this tree.

Substantial L1/L2/L3 authoring is **deferred** under the settle-first rule
(`rtl/CLAUDE.md` § Test-authoring timing): the unit carries an `UNTESTED.md`
entry until timing closes, the fit is harvested and the sim realignment is done.
