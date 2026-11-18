# gbar_sync_node

`rtl/core/gbar_sync_node.sv`, the spec §4.9.1 grid-barrier join in a multi-SM
composition (§6.8). Sim mirror: `GbarSyncNode`
(`sim/src/timing/gbar_sync_node.cpp`). No datapath and no memory traffic: three
input flops per SM, plus an armed flag and a per-SM re-arm record.

## Contract

- **Per-SM planes in.** `sm_ready_q` (the SM's §4.9.1 ready), `sm_inactive`
  (its `all_inactive` plane) and `sm_drained_q` (its §6.5 drain conjunction).
  In `soc_top` all three arrive through the outbound `ctrl_pipe`, and ready and
  drained are ANDed with the SM's registered port-seam idle
  (`seam_far_idle_q`) first. The node registers each plane once
  (`rdy_q`, `inact_q`, `drn_q`).
- **Release out.** `release_q`, a one-cycle pulse broadcast to every SM,
  retired ones included. In `soc_top` it crosses each SM's inbound
  `ctrl_pipe` to the scheduler's grant input.
- **Fire condition.** `fire = armed_q && (|rdy_q) && &(rdy_q | done_q)`, with
  `done_q = inact_q & drn_q` (§4.9.1's retired arm: an SM that is DONE, not
  merely empty of warps).

## Schedule

Let D be the number of ungated ranks on each control pipe between the node and
an SM's pins: D = `LINK_STAGES` + 1 in `soc_top` (a capture rank plus
`CTL_STAGES` = `LINK_STAGES` free ranks each way), D = 0 where a harness wires
the node straight to the SM.

- Node cycle F: `fire`. `release_q` and `armed_q` <= 0 commit at edge F.
- R = F + 1 + D: the grant stands at the SM's pin; the scheduler consumes it
  and clears its grid plane at edge R.
- R + 1: `warp_scheduler`'s `gbar_all_arrived_q` is low whatever the plane
  refills to (it is registered with `!gbar_rel_take`).
- R + 2: `sm_top`'s registered ready is low.
- R + 3 + D: the node's `rdy_q` is low and `cleared_q` records it.
- From R + 4 + D: a high `rdy_q` describes a plane filled after the release,
  that is, the next epoch.

A frozen SM (`run` low) delays its consumption of the grant (the scheduler
holds it in its own pending flop), which delays that SM's low and therefore the
re-arm. §4.9.1 leaves release latency unconstrained, so no architectural
behaviour depends on when the node fires.

## Invariants

1. **No fire unless some SM is ready** (`|rdy_q`). `&(rdy_q | done_q)` alone
   holds on a machine in which every SM has retired, where nobody waits and
   there is no epoch boundary to cross. Checked: TB cases "an all-retired
   machine never releases", "an undrained retired SM cannot fire alone".
2. **`ready` and `inactive` name disjoint states.** The SM's ready predicate
   is false at zero resident warps (`warp_scheduler`, `gbar_all_arrived_q`),
   so a retired SM never presents ready and the OR in the fire term is an
   either-or. Unchecked in this unit.
3. **A retired SM holds the grid until drained.** The retired arm is
   `inact_q & drn_q`, not `inact_q`. Checked: TB case "a retired SM holds the
   grid until it has drained".
4. **One fire per epoch.** After a fire, `armed_q` stays low until every bit
   of `cleared_q | ~rdy_q` is set. Checked: TB cases "exactly one pulse per
   epoch while ready lingers", "re-arm needs every SM's ready seen low",
   "successive epochs each release once".
5. **The SM's one-cycle ready low reaches the node intact.** Every rank on
   the release-to-ready loop is an ungated flop (the control pipes are built
   that way), so the low forced at R + 1 keeps its width end to end and a
   writeback stall cannot swallow it. Unchecked in this unit.
6. **Reset leaves the node armed with no release standing** (§6.6). Checked:
   TB case "reset leaves the node armed and silent".

## Why this shape

- **A level AND alone double-pulses.** Every ready is a registered level, and
  a release takes several cycles to reach an SM, clear its plane and return as
  a fallen ready. `release = fire` would fire on each of those cycles, and
  each extra grant would clear a plane the released warps had begun to refill,
  losing arrivals. Hence the arm/re-arm handshake.
- **The re-arm record is per SM and sticky,** not one `!(|rdy_q)` test,
  because two SMs' not-ready windows need not overlap: a fast SM can be parked
  at the next grid barrier before a slow sibling has consumed this release.
  The sticky form asks only that each SM's ready fell at some point after the
  fire, which is the fact that says its ready now describes a new epoch.
- **Only the order matters, not D.** A warp can re-arrive only after its SM's
  plane cleared at edge R, and the forced low already occupies R + 1, so on
  each SM's wire the low reaches the node before any next-epoch high. Because
  the record is per SM and sticky, a different D per SM would not change the
  argument.
- **The fire seeds the record from `~rdy_q`,** so an SM already not ready at
  the fire (a retired one) is cleared at once and never waited for.
- **The release is broadcast, not decoded per SM:** a grant to an SM with an
  empty plane clears nothing, so a per-SM decode would buy nothing.
