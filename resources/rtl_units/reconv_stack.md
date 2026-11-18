# reconv_stack

`rtl/core/reconv_stack.sv`, the spec §2.6 per-warp active mask, armed rpc and
parked-group stack, owned as architectural state. Its golden model is the
functional model's divergence state (`FunctionalModel::active_mask_`,
`armed_rpc_`, `div_stack_` in `sim/include/gpu_sim/functional/functional_model.h`),
not a timing-model stage: §2.6 keeps no mask or stack registers in the timing
model. The drain walk and redirect slot correspond to `ALUUnit`'s per-warp
`walk_left_` / `walk_switch_` / `slot_valid_` (`sim/include/gpu_sim/timing/alu_unit.h`).

## Contract

- **Launch** (`lch_*`, REGISTERED forward, §6.2). A pulse sets each named
  warp's mask to all-ones and clears its arm, stack, walk and redirect slot.
- **Arm** (`ar_*`, REGISTERED forward). The scheduler's ACT rank: one pulse per
  issued instruction, in per-warp program order. It is the issue stage and not
  the dispatch face because the issue-consumed ops (`BARRIER`, `TMEMBASE`) also
  clear the arm and never reach dispatch. `ar_setrpc` arms with
  `ar_pc + ar_imm` (decode has already sign-extended the B-immediate);
  `ar_hold` marks a conditional branch, which leaves the arm standing.
- **Dispatch snoop** (`dp_*`, REGISTERED forward). The same face `alu_unit`
  reads, shadowed through three ranks with the ALU's advance rule so this unit
  knows which cycle is a JOIN's or branch's EX3.
- **Freeze** (`wb_stall_q`, `was_frozen_q`, REGISTERED backward, §4.7).
  `wb_stall_q` holds the shadow pipe and the walk advance; `was_frozen_q` is the
  once-per-op key shared with `alu_unit`'s `side_fire`: state moves on an op's
  first presentation and never on a frozen re-presentation.
- **ALU resolve faces** (COMBINATIONAL, the EX3 cycle). `dv_push_*` in (a
  divergent branch's parked group; this unit supplies the armed rpc) and `jn_*`
  out (the JOIN answer). `jn_valid` stands through a frozen re-presentation;
  the other fields then carry the held pre-update verdict, and every reader sits
  behind `!was_frozen_q`.
- **Redirect claim** (`rdr_busy`, COMBINATIONAL in). High exactly when
  `alu_unit` drives its own `rdr_*` this cycle.
- **Mask** (`mask_q`, REGISTERED forward, §4.3). Read by the scheduler for the
  issued bundle's `active_mask` and §8's fully-inactive-load suppression.
- **Shadow control** (`rc_hold`, `rc_clear`, COMBINATIONAL backward).
  `sm_outer_cluster` adds the redirecting warp to `rc_hold` and removes it from
  `rc_clear`; the scheduler applies `((bs_clear | rdz_clear) & ~rc_hold) | rc_clear`.
- **Walk redirect** (`rdr_*`, §4.2). Slot flops; only `rdr_valid` is gated, by
  `!rdr_busy`, so it is never high with `rdr_busy` or for two warps. The
  composition ORs the valids and selects the payload ALU-first.
- **Panic** (`pn_*`, §4.8.1). Causes 0x6 (divergent branch, no armed `SETRPC`)
  and 0x5 (divergent branch with `sp == DEPTH`); either suppresses the push.

## Schedule

ELIG is the issue stage's ELIG rank; the dispatch face (EX0) stands at ELIG+4
and EX3 is `ELIG + issue_pkg::WB_OFF_ALU - 1`.

- **EX0 edge.** `s_q[0]` (a `shadow_t`) captures the warp, the PC (a JOIN's
  address is its PC) and the JOIN / branch class bits.
- **EX2 (rank s1).** Each warp's answers about its own top are selected by
  `s1.warp` and registered into the s2 verdict (`s2_match_q`, `s2_sw0_q`,
  `s2_rpop_q`, `s2_deep_q`, `s2_rps_q`, `s2_switch_q`, `s2_drain_q`,
  `s2_nextpc_q`).
- **EX3 (rank s2).** `jn_*` is driven off the verdict flops. A push, a switch,
  the resolve's first pop and the branch's arm clear take effect at the end of
  the cycle; `mask_q` shows the new mask from EX3+1.
- **Walk.** For a run of N >= 2 the resolve takes the first pop and the walk
  owes N-1 more, one per unfrozen cycle (`wk_left_q`). The final pop either
  merges (and `rc_clear` pulses) or loads the warp's redirect slot.
- **Slot.** From the cycle after the load, the lowest-indexed pending slot
  presents on any cycle `rdr_busy` is low; `rc_clear` pulses on the grant.
  `frontend_cluster` registers the redirect like any other.

## Invariants

1. **The drain loop.** §2.6's `JOIN` at address A:

   ```
   while stack non-empty and top.rpc == A:
       if top.other_mask != 0:          // a live parked group
           mask <- top.other_mask ; next_pc <- top.other_pc
           top.other_mask <- 0          // spent; the entry stays
           SWITCH, stop
       mask <- top.restore_mask ; pop ; MERGE, continue
   ```

   One JOIN can pop a run of spent entries and then switch into a live one.
   Every merging pop restores, so a multi-entry merge leaves the deepest
   entry's restore mask. Checked by `tb_reconv_stack` against a clean-room
   transcription of §2.6 (the worked-example 1 and 3 cases, the two-entry and
   deep-drain cases).
2. **`run_q` is the length of the maximal spent run at the top sharing the
   top's rpc.** A push makes it 0, a switch makes it `1 + top.run_below`, and a
   pop sets it to `1 + run_below` of the exposed entry if that entry is spent
   (or this pop switches into it), else 0. Defining the run against the top's
   rpc rather than the JOIN's address makes it a property of the stack; where
   it is read `top.rpc == A` holds, so the two agree. Checked by the deep-drain
   cases of `tb_reconv_stack`.
3. **`run_below` and `below_take` are exact while their entry is on the
   stack.** Both are written once, at push: `run_below(E)` is `run_q` when the
   top shares E's rpc (else 0), and `below_take(E)` is "the entry beneath is a
   live group with my rpc". An entry becomes spent only while it is the top,
   so nothing beneath a stacked entry changes state, and rpcs never change.
   `below_take` answers whether the pop that removes a run's last spent entry
   lands on a live entry to switch into. Unchecked directly; exercised by the
   ragged-loop and concurrent-walk cases.
4. **A warp's stack is quiescent from its JOIN's s1 rank to its resolve.** The
   only mutators of warp w's stack are w's divergent branch, w's JOIN and w's
   walk, and each sets or holds w's branch shadow (§4.3; the walk through
   `rc_hold`), so no younger instruction of w is at s1 while one is in flight.
   A launch of w with a JOIN in the ALU pipe cannot happen (a launched warp is
   inactive). So the verdict asked at s1 is exact at s2. Unchecked directly;
   exercised by the interleaved-warps and freeze cases of `tb_reconv_stack`.
5. **`dv_push` and a JOIN resolve are mutually exclusive.** The ALU resolves
   one op per cycle and a branch is not a JOIN, so each per-warp step is a
   single choice, not an arbitration. Unchecked (structural).
6. **The refill read never meets a write.** `prim_ram_mlab`'s asynchronous read
   requires `raddr != waddr` while `wen` is high. The refill reads `sp-3`; the
   writes are a push at `sp`, a spent-mark at `sp-1` (switch into the top) or
   `sp-2` (switch into `nxt` after a pop). At `sp >= 3` the four addresses are
   distinct by arithmetic. Below `sp == 3` the read is parked at `DEPTH-1`,
   which no write at `sp <= 2` reaches given `DEPTH >= 4` (elaboration guard);
   the parked read is never consumed, since `nxt_q` is read only at
   `sp >= 2`. Unchecked at run time.
7. **The arm is issue-ordered.** `SETRPC` sets it at issue; any other op clears
   it at issue, except a conditional branch, whose own EX3 clears it whether or
   not it pushed (the functional model clears on every non-`SETRPC`). Exact
   because the branch's shadow keeps the warp ineligible from issue to
   resolve, and the resolve-side clear reads the same shadow pipe as the JOIN
   answer. The arm case of `tb_reconv_stack` checks the issue-side set, clear
   and branch exclusion; the resolve-side clear is unchecked.
8. **The mask update is registered.** It lands at the end of the resolve cycle
   where the functional model updates atomically at execute; the warp is in its
   branch shadow across the gap, so no consumer reads the mask in between.
   Unchecked directly.
9. **The shadow stays set for the whole drain.** `rc_hold` stands on a deep
   resolve's cycle, on every walk cycle but the completing pop, on a
   switch-ending completing pop, and on every cycle a slot is pending and not
   granted. `rc_clear` pulses on a merge-ending last pop and on a slot's grant.
   Checked by the deep-drain, slot-hold and concurrent-walk cases.
10. **A redirect slot cannot be reloaded while pending.** The warp's shadow is
    held for the slot's whole life, so no second walk of that warp can end.
    Unchecked directly.
11. **`jn_drain_n` carries every reachable run.** At most 31 entries are on
    the stack, spent ones included (§2.6: every entry, pending or spent, parks
    at least one lane disjoint from the active set and from every other entry's
    parked lanes), so at `DEPTH == 1 << JOIN_N_W` no run reaches `DEPTH`; a
    deeper stack is refused at elaboration (`g_drain_n_width`); the 31-entry
    bound is unchecked. At the default depth the 0x5 overflow is unreachable,
    but a smaller `DEPTH` can overflow on a ragged loop.

## Why this shape

**A two-deep flop cache.** The entry a merge-then-switch needs is the one below the
spent run. At run 1, every iteration of §2.6's worked example 3 (the ragged loop), that
is `nxt_q`; a one-deep cache would put it in RAM and leave the common case unanswerable
inside the ALU's window. Run 1 resolves in one cycle off `nxt_q`; run >= 2 needs a
switched-into group to re-diverge at its own rpc, and walks.

**One RAM per warp.** The stack (`NUM_WARPS x DEPTH x ENTRY_W` bits) is too large for
flops. One shared RAM would make every warp's refill, spent-mark write and walk step
contend for a port, and need an arbiter, per-warp staleness bits, a posted write buffer
with read bypass, and a pending record for each losing resolve. Eight arrays, each
with its own read and write port, remove the contention: warp A's walk and warp B's
resolve proceed in the same cycle. There is no arbiter, staleness bit or pending record
in the unit.

**Asynchronous read.** A pop reads the new `nxt` in the cycle it pops, so the cache is
coherent at every edge with no refill latency. The read address is a function of `sp_q`
alone (invariant 6), so the read starts at the edge and never waits on the step decode.
A registered-read RAM would need a bypass around a one-cycle refill to sustain one pop
per cycle.

**The run is known without a walk.** `alu_unit` arms its drain countdown from
`jn_drain_n` once at EX3, with no handshake. The run can be up to 31 entries,
which no cycle can scan, so it is maintained incrementally (invariants 2, 3).
`below_take` replaces a second 32-bit rpc compare and a 32-bit zero-test on
`nxt_q` at the resolve and on each walk's final pop with one flop.

**The verdict is asked one rank early.** The shadow pipe knows a JOIN's warp
and address two cycles before its resolve. Asking the warp's own state at s1
and registering it (invariant 4) makes each EX3 step `jn_fire && warp match &&
verdict bit`, and the JOIN answer flops plus one level.

**A per-warp registered redirect slot.** §4.2 carries one redirect per cycle. A walk
is decoupled from the ALU pipe, so a switch-ending final pop can collide with the ALU's
own redirect (another warp resolving a mispredict or `JOIN_SWITCH`) or with another
warp's final pop: walks are per warp and concurrent, since a second deep JOIN resolves
into the ALU's drain-busy fallback while this unit still arms its walk. An unarbitrated
output would drop a flush. So the final pop completes unconditionally and parks its
redirect in the warp's slot; the ALU has priority (its redirect cannot be deferred),
then the lowest pending slot. The walk's state moves from this unit's own flops, and
`rdr_busy` reaches only the slot's present and clear and the grant's `rc_*` terms.
Deferral is bounded: each walking warp claims the channel once, and a warp whose
redirect claims a cycle is then absent from EX3 for its refill-and-resolve window, so
the ALU's claim rate stays below one per cycle and a free cycle arrives within a
warp-count-bounded window (unchecked). Merge-ending final pops load no slot.

**A veto and a late clear.** `alu_unit` clears the shadow itself at its drain counter's
final pop, the cycle a merge-ending walk also ends, so the ordinary path needs no `rc_*`
term. On the drain-busy fallback the ALU clears at the resolve cycle and never again:
`rc_hold` vetoes that clear and `rc_clear` replaces it when the walk finishes. A veto
alone would swallow the warp's only clear and hang it. On a switch-ending walk the ALU's
counter fires its final-pop clear while the redirect is still owed, so `rc_hold` stands
there too. Both terms qualify the clear at the shadow tracker's input, not the §4.3 pick
network. The timing model's per-warp walk keeps the shadow set until its final pop and
charges a second multi-merge its full run, the same observable.
