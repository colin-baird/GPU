# tidily-precomputing-turnstone — the reconvergence stack's timing closure

> **What this is.** The timing-closure campaign for `rtl/core/reconv_stack.sv`
> (the spec §2.6 warp-divergence state block) against its P47 leaf gate, run
> under `resources/rtl_timing_closure_playbook.md`. Round 1 (the unit's first
> fit, 2026-08-19) harvested 56 MLAB / 0 / 0 exact and timing RED at
> **−6.286 ns (100 °C) / −6.016 (m40c)** with all 100 worst pairs landing in
> `nxt_q`. This document holds the campaign contract, the round-1 census, the
> lever design and the round table. The unit's bring-up history is
> `project-plans/readily-reconverging-redshank.md`; this plan starts where
> that one's "L4 fit owed" ends.
>
> Alongside the closure, this campaign **finishes the registered-redirect
> transition on the producer side**: the front-end campaign
> (`project-plans/gamely-gating-gannet.md`, ledger D1) registered the §4.2
> redirect once at the front end's boundary; the stack's own walk redirect
> still left this unit as a same-cycle transient computed at the end of the
> resolve cone. Here it becomes a registered slot, the ALU's stale
> "consumed the same cycle" contract text is corrected, and spec §4.2 states
> the registered contract.

## 1. The campaign contract (settled before round 2)

1. **Gate posture.** Leaf unit: `worst_setup_slack_ns >= 0` at 150 MHz,
   HARD, standard effort, `--parallel=1`; resources `mlab == 56`,
   `m10k == 0`, `dsp == 0` exact (unchanged — the entry grows 134 → 135
   bits and `ceil(135/20)` is still 7 blocks per warp).
2. **Cycle identity.** Levers A–C below are cycle-identical: every smoke
   case passes with byte-identical CHECK/REQUIRE lines in both X modes.
   Lever D (the registered walk-redirect slot) is a **divergence on the
   ledger-D1 path only** — one more cycle between a switch-ending walk's
   final pop and its redirect — pre-authorized by the owner on 2026-08-27
   ("I approved making the redirect registered … complete that transition
   here"). The four smoke cases that pin the walk redirect's cycle are
   retimed by exactly that cycle and attributed to D1.
3. **Pre-registered watch classes**, from the round-1 census (§2):
   - (b)+(c) compounded: the resolve terms → per-warp step decode → the
     redirect-channel grant → `mem_waddr` → the artifact-4 deflection
     compare → `mem_raddr` → the MLAB's asynchronous read → `nxt_q`. This
     is the whole top-100. Retired by A + B + D together (the head, the
     tail and the grant, respectively).
   - (a) the JOIN answer path — absent from the top-100 standalone because
     the probe captures `jn_*` directly, but in the composition it feeds
     `alu_unit`'s `rdr_valid`, which feeds this unit's grant. Retired by A
     (the answer becomes flops + one level) and D (the grant no longer
     reaches the walk).
   - The new candidates once those fall: (i) `sp_q` → `mem_raddr` → the
     MLAB read → the `nxt_q` feeder mux — flop-to-LUTRAM-to-flop with two
     levels each side, ~5.5 ns of data delay against the 6.67 ns
     relationship minus ~0.5 ns of skew; (ii) the s1 precompute — `s1_pc_q`
     fanned to eight 32-bit compares, a 1-bit 8:1 select on `s1_warp_q`,
     the verdict AND, ~5 levels; (iii) the resolve decode into the widest
     D-muxes (`mask_d`, `top_q`, `mem_wdata`), 4 levels.
4. **Schedule budget.** Zero pipeline ranks on the resolve path (the JOIN
   answer must stand on the ALU's EX3 cycle — the ALU's `jn_*` contract is
   not reopened). The one authorized schedule change is D. If (i) binds
   after this round, the remedy on file is a registered read address
   (`sp-3` predicted from the step decode a cycle early), which is a
   cycle-identical rewrite only if it carries a bypass for back-to-back
   pops — that is a design round, not a peel, and is flagged before it is
   spent.
5. **Adoption rule.** Cycle-identical (or D1-attributed) + its target path
   class retired from the census → adopt onto the mainline, headline
   movement or not.
6. **Test posture.** The exploration window is open (`UNTESTED.md`); no new
   structure-coupled collateral. TB edits in this campaign: the D1 retimes
   of §1.2 and nothing else.
7. **Sim realignment.** Once, at convergence, with the front end's D1–D7 —
   the walk slot folds into the existing D1 entry (which already prices
   "plus any redirect-channel deferral cycles").
8. **Latency cheap, throughput sacred.** The slot adds one cycle to a path
   taken only by a ≥ 2-entry spent run ending in a switch; no issue-rate
   or bandwidth change anywhere.
9. **Doc churn.** The round ships RTL + the `expected.json` paragraph + an
   `UNTESTED.md` bullet; adoption triggers the trigger table in one pass.

## 2. Round-1 census (job `rtl-reconv-stack`, harvested 2026-08-19)

Worst pair (100 °C): `s2_warp_q[1]` → `nxt_q[4][8]`, **12.239 ns of data
delay** (66 % interconnect, 12 IC hops / 13 cells), −0.544 skew, slack
−6.286. Hop by hop:

| hop | node | what it computes | why it is serial |
|---|---|---|---|
| 1 | `s2_warp_q` → `w_jres[4]` | "warp 4's JOIN resolves this cycle" | the resolve terms fan to eight slices (fanout 239 on one bit) |
| 2 | → `Equal54` (32-bit rpc compare) | `top.rpc == s2_pc_q` | the address is only selected at s2 (`w_addr`) |
| 3 | → `w_nxttake[4]` | `nxt.rpc == A && nxt live` | a second 32-bit compare plus a 32-bit zero-test |
| 4 | → `wk_rdr_want[4]` | the walk wants the channel | the grant reads the walk's final-pop predicate |
| 5 | → `w_last[4]` | the granted final pop | `w_walk` = `!wk_defer`, i.e. the grant's output |
| 6 | → `mem_waddr[4]` | `sp-1` / `sp-2` / `sp` select | chosen by the step |
| 7 | → `Equal96` → `mem_raddr[4]` | the artifact-4 deflection | the READ address waits for the WRITE address |
| 8 | → MLAB `portbaddr` → `portbdataout` | the asynchronous read | 1.36 ns of route to the block, 0.71 ns read |
| 9 | → `nxt_q[4][8]~feeder` → `nxt_q` | the refill | 1.6 ns of route back |

All 100 pairs at both corners are this cone (launches: `s2_warp_q` 68,
`s2_valid_q` 23, `s2_join_q` 4, `wass_q` 5; landing: `nxt_q` 100). Fast
corner −0.426. Hold clean.

Read functionally: the unit **decides a step for the resolving warp**
(needs the compares), **lets that step through the grant** (needs the
ALU's transient), and **refills the cache from the LUTRAM** (needs the
read address). The three are chained where none of them has to be.

## 3. Round 2 — the levers (one fit, four cuts on one serial chain)

The chain has one head, one middle and one tail, so a single fit carries
all four cuts; attribution comes from the census of what remains, and
sibling fits are held in reserve if the census is ambiguous.

**A — the resolve is asked one rank early (the pre-named per-warp
precompute).** The shadow pipe knows the JOIN's warp and address at s1.
Every question the resolve asks of the resolving warp's own state
(`top.rpc == A`, top live, run, `below_take`, the switch target) is asked
at s1 — per-warp compares off flops, a 1-bit select on `s1_warp_q` — and
registered as a verdict beside s2 (`s2_match_q`, `s2_sw0_q`, `s2_rpop_q`,
`s2_deep_q`, `s2_rps_q`, `s2_switch_q`, `s2_drain_q`, `s2_nextpc_q`). The
resolve step is then `jn_fire && (s2_warp_q == w) && <bit>` — two levels
— and the JOIN answer the ALU reads is flops plus one level.
*Exactness:* the resolving warp's stack is quiescent across the s1 → s2
edge because its only mutators (its own push, resolve, walk) all set or
hold its branch shadow (`decode_unit`: `BRANCH`/`JAL`/`JALR`/`JOIN` are
shadow-setting; the walk holds through `rc_hold`), so no younger op of
that warp can be at s1 while one is in flight. Removes hops 1–3 from the
cone (≈ 4.4 ns of data delay).

**B — the read address is a function of `sp_q` alone.** The artifact-4
deflection compared the refill address against the write address every
cycle, serializing the whole decode into the read. The collision only
exists below sp == 3, where the refill is never consumed, so the read is
parked at `DEPTH-1` there (unreachable by any write at sp ≤ 2; DEPTH ≥ 4
is now elaboration-checked) and is `sp-3` otherwise, where the three
write addresses differ from it by arithmetic. Removes hop 7 and starts
the MLAB read at the edge (≈ 1.5 ns, and the read no longer trails the
decode at all).

**C — `below_take`, one bit per entry.** Written at push time — "the entry
beneath me is live and tagged with my rpc" — and exact by the same
stability argument as `run_below`. It replaces the second rpc compare and
the zero-test on `nxt_q` both at the resolve (folded into A's verdict) and
on the walk's final pop, where `w_nxttake` was three levels of flops-to-
compare on the walk cone. Also deletes `wk_rpc_q` (256 flops): the walk no
longer needs the JOIN's address at all. Entry 134 → 135 bits, still 7
MLABs per warp.

**D — the registered redirect slot (the transition).** A switch-ending
final pop completes unconditionally and loads a per-warp slot
(`rs_valid_q`/`rs_pc_q`); the slots present with the ALU first
(`rdr_busy`) then lowest index, from flops through one gate. `rdr_busy`
now reaches only the slot's present/clear; the walk (`w_walk`, `w_last`,
the pops, the MLAB write, the mask update) reads no ALU transient.
`rc_hold` spans the slot's life; `rc_clear` pulses on the grant cycle. In
the composition this makes the walk redirect REGISTERED the way the ALU's
now is (the front end's boundary register is the second rank on the
walk's path, one on the ALU's). Removes hops 4–5.

**Expected, bottom-up.** The old cone's 12.2 ns becomes three parallel
cones: (i) `sp_q` → `mem_raddr` (1 level) → MLAB (2.1 ns incl. route) →
feeder (1.6 ns route + 1 level) → `nxt_q` ≈ 5.3–5.8 ns; (ii) the s1
verdict ≈ 5 levels ≈ 5 ns; (iii) the resolve decode into the wide D-muxes
≈ 4 levels + fan-out ≈ 4.5–5 ns. Against 6.67 − 0.5 skew, the prediction
is **closure or a residual inside −1 ns on (i)** — the MLAB read's two
route hops are placement, not logic.

**What a negative means.** If the census still lands in `nxt_q` launched
from `sp_q` through the MLAB, the LUTRAM's async read is the floor of
this shape at this placement and the registered-read-address round of
§1.4 is next. If it lands in `nxt_q` launched from `s2_*`, the decode →
feeder select is binding and the fix is a kept/replicated `w_pop` per
warp (a replica round, not a design round). If it lands on the s2
verdict from `s1_pc_q`, the per-warp compares want the compare split
(`rpc` high/low halves registered at s0 → s1) — still schedule-free
inside the pipe. A resource deviation (mlab ≠ 56) means the 135-bit slice
did not pack at 20 bits per block and is a wrapper-rule finding.

## 4. Completing the registered-redirect transition

- `reconv_stack`: the walk redirect out is REGISTERED forward from the
  slot (D above); face comments and the header's grant section rewritten.
- `alu_unit`: the `rdr_*` face comment said "fetch/decode consume it the
  same cycle once the front end lands" — corrected to the front-end
  boundary register (the redirect is applied one cycle after EX3).
- Spec §4.2 "On a misprediction" steps 1/3: the redirect is registered
  once at the front end's boundary; the flush, the PC write and the
  shadow-clear (`rdz_clear`) land the cycle after the resolve; the walk's
  redirect goes through the stack's slot. §2.6's grant paragraph: the slot
  replaces the deferral. The timing model still applies the redirect in
  the resolve cycle — that is the front end's D1 entry, priced and owed
  at the one-time realignment; the spec states the RTL contract, as §4.7
  does for the registered writeback stall.
- `sm_outer_cluster`: no RTL change — the plain-OR merge and the
  `rdr_now_oh` deferral of `rc_clear` to `rdz_clear` (front-end D7) hold
  unchanged; its header text names the slot.

## 4b. Round 3 — the s1 verdict cone (pre-registered)

Round 2's census is a single family: the s1 verdict's switch-target select.
Two exact cuts, fitted separately for attribution (E alone) and together
(the adoption candidate):

**E — `toplive_q`, a per-warp registered live flag + a per-warp target
select.** `top.other_mask != 0` is kept as one flop beside the cache, written
at the same three sites as `top_q` (push: the parked mask's zero-test off
the input; switch: 0; pop: `nxt` live unless this pop switched into it) —
an exact mirror, since those are `top_q`'s only writers. The switch target
is selected per warp (`w_nextpc[w] = toplive_q[w] ? top.other_pc :
nxt.other_pc`) BEFORE the s1 warp's 8:1 select, so the flag fans to 32
local muxes rather than one 108-fan-out select. Expected: the zero-test's
two levels and the 1.1–1.3 ns fan-out hop leave the cone — the −0.50 family
retired with ~1.5–2 ns to spare.

**F — the rpc compare asked at s0.** The quiescence argument reaches one
rank further back (a younger JOIN of the warp cannot issue, let alone reach
s0, while its branch/JOIN/walk/slot holds the shadow), so the 32-bit
`top.rpc == A` compare is done against `s0_pc_q` per warp, selected by
`s0_warp_q` and registered as `s1_eq_q`; s1 then sees a 1-bit flop where it
had a 32-bit compare plus an 8:1 select. Targets the −0.4 `s1_pc_q` →
`s2_rpop_q` stragglers, which E does not touch.

**What a negative means (pre-registered; see the round table for what the census actually said — both siblings refuted their pre-registered reading, one as placement spread, one as a real fan-out cost).** If r3e closes and r3ef does not, F's s0 select
(`w_p_eq[s0_warp_q]`, 4 levels after the compare) is the new worst and F is
dropped — E alone is the adoption. If neither closes and the census stays
on `s2_nextpc_q`, the per-warp 32-bit select on `s1_warp_q` itself is the
floor at this placement and the remedy is registering `w_nextpc` per warp
one rank earlier (still exact under quiescence). A new family elsewhere
(the resolve decode into `mask_d`/`mem_wdata`, or the MLAB refill) is read
per the round-2 pre-registration.

## 5. Round table

| round | job | slack 100c / m40c | ALM / regs | census / verdict |
|---|---|---|---|---|
| r1 (bring-up) | `rtl-reconv-stack` | **−6.286 / −6.016** | 4,573 / 5,130 (DUT ≈ 4,085 / 4,206) | 100/100 `nxt_q`; hops 1–9 above |
| r2 (A+B+C+D) | `rtl-reconv-stack-r2` | **−0.501 / −0.439** | 3,751 / 4,933 (DUT 3,435 / —) | 56/0/0 exact; fast corner +2.81; **the whole round-1 family is gone — the MLAB refill cone is absent from the top 100**; 100/100 negative pairs land in `s2_nextpc_q` (98/100 m40c), launched from `top_q.other_mask` → the 32-bit zero-test → the `toplive` select on `s1_warp_q` (fan-out 108, 1.14 + 1.25 ns of route) → the 32-bit target mux: 6.5 ns data, 57 % wire; the two stragglers are `s1_pc_q` → the rpc compare → `s2_rpop_q` at −0.4 |
| r3e (E) | `rtl-reconv-stack-r3e` | **+0.020 / +0.054** | 3,695 / 4,845 | **CLOSED, zero negative pairs at either corner**, hold +0.216, fast +2.74; 56/0/0 exact. `s2_nextpc_q` family gone; top-20 = the walk step and the resolve decode (`s2_join_q → jn_valid → w_switch0 → mem_wdata → MLAB write`, 6.1 ns, three ~1.2 ns route hops) at ≥ 0. **ADOPTED** |
| r3ef (E+F) | `rtl-reconv-stack-r3ef` | −0.359 / −0.176 | 3,700 / 4,827 | 98 / 9 negative pairs — **not F's cone**: the same resolve-decode family as r3e's +0.02 (`s2_valid_q → jn_valid → w_switch0 → mem_wdata → top_q` sclr), i.e. ~0.4 ns placement spread on a family at the edge; F's own targets absent from both fits. F DROPPED (buys nothing, costs an argument) |
| r4 (E + per-warp one-hot verdict) | `rtl-reconv-stack-r4` | −0.422 / −0.314 | 3,782 / 4,883 | **measured negative on its own target**: 35 / 23 negative pairs all on the one-hot verdict flops (`s2_sw0_oh_q` 17…), launched from `s1_warp_q` (fan-out 65) through the s1 selects (`Mux6`, 4 cells, ~4 ns of route) — the one-hot trades one warp compare at s2 for 8× the s1 cone's consumers, which the fitter cannot keep local. NOT adopted; r3e stands. Remaining margin lever on file: per-warp replicas of `jn_fire`/`w_switch0` (replica round) |
| r5 (r3e + the review's three logic dedups) | `rtl-reconv-stack-r5` | −0.244 / +0.010 | 3,704 / 4,818 | confirmation fit of the consolidated source: the SAME resolve-decode family, and the shared spent-`nxt` value is now one fan-out-65 node where r3e had two copies — the duplication was load-bearing. Dedups REVERTED; r3e's netlist ships (comment fixes only) |
| r6 (r3e + kept per-consumer replicas of `w_switch0`/`w_pop`/`w_popswitch`) | `rtl-reconv-stack-r6` | −0.396 / −0.297 | 3,638 / 4,845 | NEGATIVE: synthesis re-merged the replica into a shared `mem_wdata` select node of fan-out 103 (1.8 ns hop) — the same mechanism as r5. The family's route hops are a synthesis-shape floor here; replica lever RETIRED. **r3e stands as the harvest of record.** Structural move on file if margin is ever wanted: per-bit AND-mask spend arms instead of mux arms (design round, unspent) |
