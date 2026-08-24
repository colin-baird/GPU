# Registered Writeback Stall — §4.7 Rewrite and Edge Inventory (design draft)

**Status:** DRAFT — design-session input only. No RTL, sim, or spec change accompanies this
document. The direction (register the writeback stall; per-edge elasticity preserves the
functional contract) was proposed and authorized by the project owner 2026-08-24 after the
first whole-SM fit; full planning and implementation belong to a dedicated session.

**The decision this drafts:** convert §4.7's combinational-backward writeback stall into a
**registered** stall consumed one cycle later by the entire freeze domain, with depth-2
elasticity at the domain's writeback faces. This is a SCHEDULE CHANGE to a spec-documented
contract — the class of change reserved for explicit user decision — and it is a sim+RTL
co-change (both machines adopt the registered schedule; this is not a small-divergence entry
that realignment absorbs later, because the spec itself is what changes).

---

## 1. Why (the measured case)

The P48 whole-SM fit (2026-08-24, `rtl-sm-top-a9` on the Cyclone V A9; see
`resources/project_status.md` § the 2026-08-24 header and `rtl/synth/probes/README.md` P48)
made the stall broadcast the single dominant physical problem twice over:

1. **Routability.** Round 1 PLACED (71.2K ALM) but the router terminated on one congestion
   hot-spot with `wb_stall` — 21,013 endpoints — on general fabric. Promoting it to a global
   network was the difference between no-fit and fit. A combinational cone cannot be
   register-duplicated by the fitter; a registered stall can be, regionally, which dissolves
   both the global-network dependence and the congestion driver.
2. **Timing.** All 100 worst paths (and effectively the whole −834K TNS) are one family whose
   HEAD is the stall: exec-unit completion (`dv_due_q`/`fx_valid_q`) → the arbiter's one-LUT
   stall equation → the broadcast → stall-gated consumers. Segment budget of the worst path
   (23.9 ns data at a 6.667 ns period): ~0.9 ns producer LUT, ~7.9 ns broadcast (round-2's
   double global insertion), ~15.2 ns consumer logic *after* the stall lands. Registering the
   stall removes the head (~8.8 ns) and turns every consumer's stall input into an ordinary
   flop-sourced signal; the remaining ~−14 ns frontend tail (reconv resolve → §4.2 redirect →
   fetch pick → `im_raddr`) is separate work (the parked P46/P47 campaigns) and is out of
   scope here.
3. **Standing verdicts already blamed this net** before P48: the tensor cluster's 133-vs-150
   MHz gate names the stall broadcast as what blocks 150, and the copy-engine campaign's
   −0.65 ns floor names the `stall` broadcast as its dominant residual. Both are expected to
   clear with a registered stall.
4. **The stall is rare by construction.** §4.7's only stall source is an LDST-typed
   retirement preempting a *due* fixed/divide writeback in the same cycle (`wb_arbiter`:
   `wb_stall = ldst_present && (fixed_present || div_due)`); LDST-vs-LDST contention
   deliberately uses loser-holds without freezing. The +1 cycle of freeze lag is paid only on
   stall cycles. **Pre-work item:** measure the duty cycle on the flagships via the
   `--issue-boundary-trace` WB_STALL records (no dedicated `Stats` counter exists today).

## 2. The core argument: register once, skid only at the edges

§4.7's stall freezes a COHERENT DOMAIN — the seven canonical units, the operand collector,
and the scheduler including the writeback bitmap and the tensor-FIFO in-flight accounting.
If every domain member consumes the SAME registered stall, the whole domain freezes one
cycle late TOGETHER, and every intra-domain alignment (EX ranks, opcol's sideband rank, the
bitmap, `sm_top`'s TMEMRD return rank, the §7.1 drain-parity lookahead) is preserved with no
local change beyond the wire swap. Elasticity is needed only where a non-frozen producer can
deliver during the one-cycle lag.

**The depth-2 bound.** Collision at cycle N: the due loser holds in its unit's writeback
buffer (existing hold semantics). The domain is NOT yet frozen at N, so at the N→N+1 edge
the unit's pipe can transfer ONE more completed result into that buffer — hence the
single-entry buffer becomes **two-entry**. At N+1 the domain IS frozen (registered stall),
so no third arrival is possible; consecutive stall cycles keep the domain frozen and admit
nothing further. A one-cycle-registered backpressure needs exactly one slot of added
capacity per face — the classic skid bound, and the reason "functional contract preserved"
is not hand-waving: values, per-face ordering, and the ISA-visible schedule of everything
except stall-cycle timing are untouched.

**Invariant softening.** "Fixed-vs-fixed contention cannot occur" becomes "cannot occur
except at a stall boundary, where one HELD due and one NEWLY-MATURED due may present
together"; the arbiter's runtime assertion changes accordingly. Proposed drain rule:
**oldest held due first** (FIFO within the fixed tier; the lattice's tier order above it is
unchanged). Scoreboard clears already key on arbiter *selection*, not due time, so they
follow automatically. OPEN QUESTION (planning session): confirm oldest-first against the
bitmap's reservation semantics, or argue an alternative.

## 3. Proposed §4.7 spec delta (draft text)

Replace the **"Combinational-backward writeback stall"** bullet with:

> **Registered-backward writeback stall.** When either LDST-typed source takes the port
> while a due reserved-slot writeback must hold, the arbiter asserts the writeback stall
> **into a register**; the freeze domain — the canonical execution units
> (`ALU`/`MULTIPLY`/`TENSOR`/`COPY`/`DIVIDE`/`SFU`/`LDST`-dispatch), the operand collector,
> and the warp scheduler (including the writeback bitmap and tensor-FIFO in-flight
> accounting) — consumes the registered value and holds its state on the **following**
> cycle. The domain freezes and thaws as one, one cycle behind the arbitration event, so
> every intra-domain alignment is preserved. The cycle between assertion and the freeze
> admits at most one additional completion per unit face; each fixed-latency unit's
> writeback buffer is therefore **two entries deep** (§ per-unit writeback buffer), and the
> held-loser mechanic drains the older entry first. At a stall boundary at most two
> due-class results can be pending per face — one held, one newly matured — and the arbiter
> drains the older first; away from boundaries the §4.3 bitmap's one-due-per-cycle guarantee
> stands unchanged.

Consequential edits (same commit as the rewrite, none drafted in full here):
- **"Per-unit writeback buffer"** paragraph: single-entry → two-entry; divide's completion
  slot stays single (the unit stays busy until drain — no second completion can mature; see
  edge table row 5).
- Delete "**The arbiter is sequenced first in the cycle so the stall is visible same-cycle
  to every consumer**" and the same-cycle re-evaluation sentence; replace with the
  registered-consumption sequencing.
- **Design Principle 6** (`AGENTS.md`) and `resources/timing_discipline.md`: the writeback
  stall moves from the COMBINATIONAL-backward list (row 16, the top-of-evaluate Wire table,
  and the worked example, which is built on this exact signal) to the REGISTERED-backward
  class; a new worked example is owed since this one is the doc's canonical illustration.
- **Issue-to-writeback offset table:** unchanged — offsets are defined on unstalled paths
  and the bitmap freezes with the domain; stalled paths lengthen by one cycle per stall
  cycle exactly as today, one cycle later.
- `resources/cpp_coding_standard.md` accessor naming: `next_writeback_stall()` (transient
  read) becomes a `current_*` registered read; the `was_stalled_last_cycle()` idiom and its
  consumers shift by one (edge table row 12).

## 4. Edge inventory

Classes: **A** = domain member, mechanical wire swap (consume registered stall; no local
redesign). **B** = new capacity (the skid). **C** = semantic review required (a per-unit
design pass in the planning session; assume small or no logic change until reviewed).
**D** = exempt today, unchanged. RTL consumer list is from the composed tree
(`sm_top`/`sm_outer_cluster`/`issue_cluster` wiring, 2026-08-24); sim mirror named where it
differs structurally.

| # | Edge / consumer | Class | Notes |
|---|---|---|---|
| 1 | `alu_unit` (all four EX ranks + the JOIN face) | A | Also carries the TMEMRD path. One caveat → row 14. |
| 2 | `multiply_unit`, `sfu_unit` pipes | A | Pure freeze-enables today. |
| 3 | `opcol` (sideband rank + GPRF read enables) | A | The dedup anchor the shims cite; shifts coherently with them (row 10). |
| 4 | `warp_scheduler` (`adv = !wb_stall`; TOTAL freeze incl. bitmap + `ift_q` accounting) | A | The §5.7 issue-gate and drain-parity consumers freeze with it; §7.1's three-ahead parity counts registered edges on both sides, so a uniform shift preserves it — verify in review (row 13). |
| 5 | `divide_unit` completion slot | A | Slot stays SINGLE-entry: the unit is busy until drain, so no second completion can mature during the lag. Confirm the due-cycle presentation against the frozen-late bitmap in review. |
| 6 | Fixed-unit writeback buffers (ALU, MUL, SFU) | **B** | Single → two-entry; oldest-first drain. THE skid. Price via fit — ~3 × (32×32 data + tags) of flops, MLAB-able; the mux-arithmetic lesson says do not project ALM by hand. |
| 7 | `wb_arbiter` (`was_stalled_q`, the stall register itself, the softened invariant + assertion) | B/C | The stall equation's inputs are unchanged; the register is the one new rank. Drain-order rule is the open design point. |
| 8 | `reconv_stack` (branch-shadow freeze + resolve/redirect claimant hold) | A/C | Today's measured cone head. As a domain member the wire swap suffices; REVIEW that the §4.2 claimant-hold (`rdr_busy` grant) tolerates presenting one cycle later under stall — the front end consumes redirects only when presented (row 9), so this is schedule-only, but the §4.3 shadow window must be confirmed to cover the shifted cycle. |
| 9 | Front end (`fetch_unit`, `decode_cluster`, `instr_buffer`) | D | **No `wb_stall` input exists** — the front end already free-runs and synchronizes only through the redirect channel and head/pop faces. No change; the measured stall→fetch paths die with the stall's head, leaving the reconv-launched ~−14 family (P46/P47 work, out of scope). |
| 10 | The four dispatch shims (`lsu_dispatch`, `tensor_dispatch`, `copy_dispatch`; `smem_front` has no pin) | C | Consume-once dedup keyed on "`!wb_stall` fires on the LAST cycle of the hold". Keyed off the same registered stall as `opcol`, the hold shifts coherently — but the FIRST-cycle (`was_stalled_q`) idiom and `copy_dispatch`'s `pipe_delay` enable need line-level re-audit. |
| 11 | `copy_engine` (`cp_stall`) internal freeze/non-freeze boundary | C | The unit's Avalon side free-runs while its formatter freezes — the exact seam the 2026-08-23 `hold_q` defect lived on. A one-cycle shift of the frozen side needs a dedicated review pass; budget a real one. |
| 12 | `tensor_core_cluster` (`stall`) internal boundaries | C | TMEM ports, the S+1/S+2 move-chain alignment, and §6.6's zero-sweep interactions shift with the domain; review confirms nothing inside consumes the UN-registered event. |
| 13 | `sm_top` TMEMRD return rank (advances under `!wb_stall`) | A | Both endpoints (rank and ALU EX3) shift together; grant +2 +1 = EX3 holds. |
| 14 | `alu_unit`'s deliberately NOT-stall-gated arm (header line ~156) | C | An arm exempted from the freeze on purpose; re-derive its coincidence argument against the shifted freeze. |
| 15 | `scoreboard` (commits un-gated; `+ linc − gdec − gxd − edec`) | D/C | No `wb_stall` input by design; its decrement arms come from arbiter grants and freeze-exempt producers. Review only that grant timing shifted by held-due drains keeps every coincidence composing (it should — arms are independent sums). |
| 16 | `lsu_cluster` / `lsu_gather_file` / `smem_unit` | D | No freeze port / §4.7-exempt / loser-holds. The UNEVEN fan-out is load-bearing and stays. |
| 17 | Sim mirror (7 units + `OperandCollector` + `WarpScheduler` read `next_writeback_stall()`; `timing_model.cpp` sequencing) | A/C | The Wire becomes a registered slot read as `current_*`; the evaluate-sweep ordering constraint ("arbiter first") relaxes. Co-change with the RTL, not a divergence entry. |
| 18 | Physical scaffolding | — | Delete the P48 `GLOBAL_SIGNAL` assignment for `wb_stall` (round-3 shape) once registered — the fitter duplicates the register regionally instead. `rst_n`'s global promotion is separate and out of scope. |

## 5. What this does NOT fix

The ~−14 ns frontend tail (reconv resolve → §4.2 redirect → decode compare → fetch
eligibility/rotate/pick → `im_raddr`, 12–13 LUT levels launching from reconv's own flops)
survives untouched, as do the parked P43/P46/P47 leaf campaigns. This document removes the
stall family and the broadcast physics; it does not close 150 MHz.

## 6. Pre-work and validation sketch (for the planning session)

1. Measure stall duty cycle on the three flagships (`--issue-boundary-trace`, WB_STALL
   records); expected rare → the +1-cycle lag is performance-invisible. Add a `Stats`
   counter while there.
2. Round 3 of P48 (single global insertion, in flight at time of writing) is the closest
   measurable proxy for the registered version's residual timing — harvest before designing.
3. Decide the drain-order rule (row 7) and review rows 8/10/11/12/14/15.
4. Campaign shape: spec + sim + RTL in one atomic change per the doc-sync rules; the
   `wb_arbiter`/unit TBs' freeze cases re-derive from the new §4.7; the cross-backend
   differential and flagship `--rtl` goldens are the end-to-end gates; cycle counts SHIFT on
   stall cycles in both machines together, so bit-exactness gates are unaffected and
   cycle-parity expectations update once.

