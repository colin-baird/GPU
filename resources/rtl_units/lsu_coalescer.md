# lsu_coalescer

The coalescing unit (`rtl/core/lsu_coalescer.sv`). Spec: §5.2, §5.2.1, §5.3,
§5.3.3. Sim mirror: `CoalescingUnit` (`sim/src/timing/coalescing_unit.cpp`).

## Contract

**FIFO heads in (`mh_*_q`, `bh_*_q`), pops out.** `lsu_agen` pushes an
entry's meta record on the cycle of its last beat, so a visible meta head
means all BEATS of its beats are queued; the meta head does not retract
before its `mh_pop`. The unload still qualifies each beat by `bh_valid_q`, so
a producer that broke this stalls the unload rather than latching a phantom
beat. Every active lane's address is naturally aligned for `mh_size_q` and so
lies inside one line (§5.1); inactive lanes are excluded by the residual seed.

**Gather claim out (`gcl_*_q`), busy in (`gb_busy_q`).** One pulse per load
entry with at least one live lane, the cycle after its last unload beat,
carrying warp, chosen entry, destination and expected mask (the residual seed;
no lane can have been cleared before the entry's first acceptance). The claim
face selects by `claim_sel_q`, written on the last-beat edge, so it shows the
filling slot while the cache face shows the senior. `gb_busy_q` reflects a
claim from the cycle after `gcl_valid_q`.

**L1 client face (`cmd_*`).** The slots' registers are §5.3.3's command slot;
each field pin is a 2:1 steered by the registered `senior_sel_q` (`cmd_valid_q`
is one register; `cmd_line_addr_lo_q`/`_hi_q`/`cmd_line_sel_q` are unmuxed).
Acceptance is `cmd_valid_q && !cmd_stall`, equal to `lsu_l1`'s `lu_accept`.
The producer side of the protocol in `lsu_l1.md` (Contract, "Client face"):

- `cmd_valid_q` falls the cycle after acceptance. The cache's `busy_q` clears
  on the edge that raises `cmd_done_q`, so `cmd_stall` can be low on the
  outcome cycle and a valid still standing there would be accepted twice.
- Every data field is held from presentation to the outcome. `lsu_l1` copies
  the record into the MSHR at its allocate and into the array command rank at
  the rank's load, both inside the attempt window, and replays them later.
- On `cmd_done_q`, a retry re-presents the identical command at outcome+1 with
  nothing re-elected; a retire with lanes left re-presents the next group at
  outcome+1 (promote) or outcome+3 (fallback); a retire with an empty residual
  ends the entry and hands the seat over. `cmd_reason_q` is not steered on.

**Payload beat bus (`cmd_wbeat_q`, `cmd_dtake`).** `cmd_wbeat_q` is the async
read of `u_store_words` at the registered address `{slot, dptr_q}`. Beat 0
stands while a command is presented. `cmd_dtake` (the store's array grant or
its chained-miss allocate) starts a walk: beat p stands during dtake+p, then
the pointer returns to 0. A bounce takes no dtake and leaves beat 0 standing.
The cache owes at most one dtake per attempt, stores only, never during a
walk (array regrant period >= BEATS; unchecked, not guarded here).

**Entry-retire out (`eret_*_q`).** One pulse per entry with no gather-file
observable: every store (final retire, or unload if seed-empty) and every
seed-empty load; a live-lane load is retired by the gather file instead.
`scoreboard.sv` decrements the warp's LSU-outstanding count on each pulse; the
timing model publishes the same set (`CoalescingUnit::retire_entry`).

## Schedule

X is the start-decision cycle; BEATS = LANES / BEAT_LANES; C an acceptance
cycle; O an outcome cycle. Unobstructed, the outcome is C+4 allocate-only
(`LSU_COAL_ALLOC_OUTCOME_CYCLES` = `L1_ACT_LATENCY_CYCLES` + 1 = 3+1) and C+5
granted (`LSU_COAL_GRANTED_OUTCOME_CYCLES` = `L1_CLIENT_GRANT_LATENCY_CYCLES`
+ 1 = (3+1)+1), later if it waits (`sim/include/gpu_sim/timing/`).

| Event | Cycle |
|---|---|
| start decision | X |
| unload beats; the last pops meta, seeds the residual, latches meta + entry | X+1 .. X+BEATS |
| claim pulse (`gcl_valid_q`) | X+BEATS+1 |
| ELECT | X+BEATS+1 |
| MATCH | X+BEATS+2 |
| `cmd_valid_q` stands (senior) | X+BEATS+3 |

Per slot, from a committed MATCH cycle M:

| Event | Cycle |
|---|---|
| SH_SEED: `leader_oh_q` <= encode(`residual_q & ~mask_q`), `last_group_q` written | M+1 |
| SH_ELECT: `shadow_line_q` loaded | M+2 |
| SH_MATCH: `shadow_mask_q` loaded | M+3 |
| SH_VALID: pair stands | M+4 |
| earliest outcome of the group presented at M+1 | M+5 |

On a promote at outcome O the chain restarts at SH_ELECT (O+1), standing at
O+3; the promoted group is accepted at O+1 at the earliest, so its outcome is
O+5 at the earliest. A fallback retire walks ELECT at O+1 and MATCH at O+2 and
re-presents at O+3.

Steady state (single-group entries, distinct warps, C = entry k's
acceptance): entry k+1's start decision fires on entry k−1's final-retire
cycle C−1 and its MATCH lands at C+BEATS+1. With BEATS = 4 that is entry k's
granted outcome C+5, so it presents at outcome+1; after an allocate-only
outcome (C+4) it is still in ELECT and presents at outcome+2.

## Invariants

1. **FIFO order, one presenter.** `fill_sel_q` toggles on every admission;
   the seat moves only to the other slot (on the senior's free) or to a sole
   occupant. So `senior_sel_q` names an occupied slot whenever one is
   occupied, and the older one when both are; only the senior raises valid.
   Checked: `tb_lsu_coalescer` "entries are serviced in FIFO order", "a
   parked junior never presents before the senior's ...".
2. **Per-warp blocking.** The start gate refuses a head whose warp matches
   the latched warp of a slot neither EMPTY nor freeing on a final retire;
   stores included. Checked: "consecutive same-warp entries serialize".
3. **The busy-vector lag cannot admit a full set.** The only claim not yet in
   `gb_busy_q` is the one whose `gcl_valid_q` stands this cycle, from a slot
   in ELECT, which is occupied, so its warp is same-warp-blocked. The lag
   otherwise only holds a bit high late. The free-entry choice at the last beat rests on the
   same fact: no claim of the warp can land between its start decision and
   its last beat, and bits only clear in that window. Checked: "randomized
   sweep with the gather hazard live".
4. **Settled residual.** `residual_q` moves only at the slot's last unload
   beat and its retire outcome, so it and `leader_oh_q` are fixed across an
   ELECT/MATCH pair, and `residual_q & ~mask_q` is fixed from the MATCH edge
   to the outcome however many times the attempt bounces. Unchecked.
5. **`leader_oh_q` reuse.** After the MATCH edge `leader_oh_q` is dead for
   the committed election (a retry does not re-elect), so the shadow chain
   reuses it. Unchecked.
6. **Last-group bit.** `last_group_q[s] == ((residual_q[s] & ~mask_q[s]) ==
   0)` on every cycle a retire can read it. Written at SH_SEED (M+1, from the
   settled pair) and on a promote (as `shadow_residual == 0`, the residual
   the promote installs less the promoted group); a retry disturbs neither
   register. The bit is valid from M+2; the earliest outcome is M+5.
   Unchecked directly; a stale bit would end an entry early or never,
   which the request-count checks would see.
7. **Shadow and committed destinations never collide.** SL_ELECT is entered
   only from a last unload beat or a non-promoting retire, both of which force
   the chain to SH_IDLE. Unchecked.
8. **Fields held to the outcome.** The senior's line, mask and meta are not
   written between its MATCH edge and its outcome; the junior's election
   writes only the junior's registers. Checked from acceptance to outcome
   (TB monitor's held-fields check); MATCH edge to acceptance unchecked.
9. **Payload slot stable across a walk.** `dsel_q` captures the seat at the
   dtake edge; the final retire's handover lands mid-walk. Checked: "the seat
   hands over mid-walk ...", "a walk keeps streaming the freed slot's OLD
   entry ...".
10. **No dropped entry-retire.** A final store retire and a seed-empty unload
    can coincide at cycle T (one pulse names one warp), so the seed half
    waits one cycle in `eret_pend_q`. Both slots are free after T. The next
    seed hit needs a fresh start decision, which `unload_idle` refuses at T,
    so it is no earlier than T+BEATS+1; the next final retire needs an
    acceptance at T+1 or later and is no earlier than T+5. T+1 is therefore
    free and the pending register drains into it. Checked: "a seed-empty
    entry retires its own warp beside ...", "the entry-retire pulses balance
    per warp ...".

## Why this shape

**Two slots.** With one slot, an entry's unload and election follow the
previous entry's final outcome, so the turnaround stacks on the cache's
six-cycle client cadence. The junior runs the next entry's unload and first election
under the senior's attempt and parks in SL_READY.

**Election cut at the one-hot and at the line address.** §5.2's election
(fold, priority encode, column select, 32 compares) is too deep for one
cycle. The leader one-hot is encoded on the edge that already loads the
residual (no cycle added), ELECT registers the leader's line, MATCH registers
the group. The column select stays in ELECT: moving it to MATCH would put it
in series with the compare bank. Keeping select and compare parallel would
need a 32 × 32 pairwise line comparator: associative matching, which §11
(principle 5) avoids and §5.2's broadcast compare excludes.

**Seed arms encoded in parallel.** The unload seed (`mh_mask_q`), the shadow
seed / fallback (`residual_q & ~mask_q`) and the promote re-seed (that less
`shadow_mask_q`) each have their own `prio_lowest_oh`, and one three-way
select picks among the encoded one-hots. One encode behind a mask select would put the
select, and the promote's control term, in series ahead of the prefix-zero
network. The unload arm is shared by both slots because the meta head is one
resource.

**Duplicated elections.** Each slot has its own column select and compare
bank; sharing one would put a 2:1 of 32 addresses at the head of both cones.

**Shadow election.** Without it a retire commits the residual and then walks
ELECT/MATCH, standing the successor at O+3 (group cadence eight). Invariant 4
lets the next group be elected under the attempt instead, so the outcome only
promotes it. The shadow seed runs one cycle after MATCH rather than on the
MATCH edge so the encode never sits in series with the compare bank's
combinational output. The shadow has its own compare bank rather than
sharing the committed one behind a 2:1 on the line broadcast, which would
add a level to the deepest cone.

**Last-group bit registered.** The residual-empty test is a 32-input
reduction feeding the seat handover, the start gate's vacancy, the promote,
the state decode and the entry-retire pulse. Registering it makes the
final-retire test (`retire_free`) an AND of registered terms.

**`slot_open` omits the seed-empty arm.** `seed_free` holds only in
SL_UNLOAD, when `unload_idle` already closes the gate, so dropping it changes
no admission and keeps the meta head's `seed_empty` reduction out of the
start-gate cone. `slot_vacant` keeps both arms for `idle_q`.

**Store words as a LUTRAM beat bus.** Every consumer of the payload reads one
eight-lane phase group per cycle (§5.3), so the words live in one
`prim_ram_mlab` of `{slot, beat}` rows, written by the unload beats, and the
pin is one row. The slot bit is part of the address, so the seat selection
happens in the bank's decode rather than as a wide mux.

**Admission applied after the state case.** An admission needs `slot_open`,
which holds only where the case lands SL_EMPTY, so applying it last is
equivalent and keeps the start-gate cone one rank from the state register.
