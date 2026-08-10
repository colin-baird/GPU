# Coalescer entry overlap — memory-system cadence 13 → 6

**Status: OPEN** (implementation round; fit verdict pending)

## Motivation

A perf-sim study found significant flagship degradation unless the steady-state
interval between subsequent fully coalesced, quarter-aligned memory accesses is
**≤ 6 cycles**. The RTL as built delivers **13**: 5 cycles of L1 client attempt
(accept → outcome visible) plus 8 cycles of coalescer turnaround (IDLE
re-arbitration, 4-beat unload, ELECT, MATCH, PRESENT), because `lsu_coalescer`
is strictly serial — one working register, one entry in flight, nothing
overlaps the attempt window. Every component's standalone throughput is already
at or under target (array port 4 at the quarter-aligned floor, L1 client face
6, AGEN 5, addr FIFO 1 beat/cycle); the deficit is serialization, not pipeline
depth. Bandwidth must be preserved; added latency is tolerable.

Target of this plan: steady-state accept-to-accept cadence of **6** (the L1
client face's own cadence) for single-group entries from distinct warps, with
zero change to the L1 client contract.

## Decision record: two-slot ping-pong over FIFO-side retention

Two variants were considered for letting entry k+1's unload/election run under
entry k's attempt:

1. **FIFO-side retention + rewind** (single working register, re-unload on
   retry). **Rejected:** §5.3.3 requires the presented data fields held until
   the *outcome* — in the wait-in-place cases (`PORT_BUSY`, `MSHR_FULL`,
   `WRITE_BUFFER_FULL`) the cache reads the slot arbitrarily late in the
   attempt — so the working register can never be overwritten early and
   retention saves only the IDLE hop (13 → 12). Reaching 6 this way would
   additionally need a cache-side capture register (an `lsu_l1` contract
   change) and a rarely-exercised rewind recovery arm, indefensible while the
   settle-first window defers directed testing.
2. **Two symmetric entry slots** (adopted): coalescer-local, no contract
   change, no rare recovery path; retry re-presents untouched registers exactly
   as today. Cost ≈ +2.2 K flops (second 2,048 b working register + per-slot
   election/presentation state) plus a 2:1 mux on the cache-face pins — priced
   by a fit round before the verdict is final.

## Design

Two symmetric entry slots. Per slot: working register (32 × {addr, data}),
residual mask, leader one-hot, `line_addr` / `mask` presentation registers,
latched meta {warp, dest, is_store, size, signed}, and a slot-state FSM
(EMPTY → UNLOAD → ELECT → MATCH → READY → PRESENT → WAIT → EMPTY). Roles:

- **Senior** — the slot holding the oldest entry. Sole owner of the cache face:
  PRESENT/WAIT, the valid/retry/outcome protocol, and re-elections for
  multi-group entries are bit-for-bit today's behavior, run on the senior
  slot's own registers. `cmd_tag_q` carries the **senior** slot's warp.
- **Junior** — owns the unload path and its own early election; parks at READY.
  Never presents before the senior's final retire (line requests stay in FIFO
  entry order). Its §5.2.1 claim fires at its own `unload_last` — `gcl_*`
  fields come from the **filling** slot (per-slot warp/dest registers; the
  current shared `gcl_warp_q`-doubles-as-`cmd_tag_q` register must split).

**Election duplicated, not muxed.** Each slot has its own ELECT column AND-OR
and MATCH comparator bank reading its own working register. The measured cones
(ELECT 4.54 ns, MATCH 5.55 ns against 6.667) gain no levels; area doubles
instead. The only new mux is the presenting-slot 2:1 on the cache-face pins
(`cmd_off_q`/`cmd_data_q`/`cmd_line_addr_q`/`cmd_mask_q`/meta), steered by a
registered senior-select bit, landing on the flop→rank-load path where slack
exists.

**Start gate** (evaluated when a slot is EMPTY or is freeing on this cycle's
final retire, and the unload path is idle):

```
start = mh_valid_q
      ∧ ¬(¬mh_is_store_q ∧ gb_busy_q[mh_warp_q])      // §5.2.1 hazard, loads
      ∧ ¬(mh_warp_q == any occupied slot's warp)       // §5.2 per-warp blocking
```

The same-warp term is load-bearing twice: it preserves §5.2's per-warp
blocking for stores and loads alike, and it closes the `gb_busy_q`
registered-lag race — only a warp's own just-fired claim can race its gate
read, and that warp is same-warp-blocked regardless.

**Steady-state schedule** (C = senior entry k's acceptance; single-group
entries, hits, distinct warps): junior k+1 starts on k−1's final-retire cycle
C−1, unloads C..C+3, ELECT C+4, MATCH C+5 = k's outcome cycle, presents and is
accepted C+6. Cadence 6, exactly the cache's client cadence. Cold start and
single-entry behavior are unchanged from today (BEATS+2 from first unload
cycle to standing valid).

**Unchanged:** the L1 client protocol (valid falls at acceptance+1, fields
held to outcome, retry re-presents untouched), the addr-FIFO faces and both
load-bearing invariants, the port list, the elaboration guards, seed-empty
completion at unload, x0 claims, the retire→ELECT OUTCOME+3 / retry OUTCOME+1
intra-entry schedules (K3).

## Spec and divergence updates

- `gpu_architectural_spec.md` §5.2 "Blocking per-warp": amended — blocking is
  **per warp** (one warp's transactions complete before that warp's next entry
  starts); the unit may pull a *different* warp's entry while the current
  warp's requests are in flight; line requests still issue in FIFO entry
  order. §5.2 RTL note rewritten for the two-slot shape.
- Registered divergences vs the timing model (module header + `rtl_arch.md`):
  K1 (BEATS+2 first-request latency) and K3 (OUTCOME+3 retired successor)
  unchanged; K2 revised — steady-state client cadence 6 where the sim accepts
  one per cycle; new K4 — cross-warp entry overlap: the FIFO's meta/beat pops
  for entry k+1 precede entry k's outcome, so addr-FIFO occupancy (read by the
  §4.3 issue gate) frees earlier than the sim's blocking pull. All to be
  absorbed at the standing one-time realignment (small-divergence policy).

## Verification (settle-first window OPEN — smoke tier only)

- L0: `verilator --lint-only -Wall`, yosys smoke, all existing lint configs.
- Smoke TB update (`rtl/tb/lsu_coalescer/`, both `--x-assign` modes): existing
  cases retimed; new smoke cases — steady-state cadence 6, same-warp blocking,
  retry during junior overlap, junior-never-presents-early, claim/tag field
  split. Logged in the RTL Test-Yield Log. Directed L1/SVA/mutation/L2/L3
  remain deferred to settle, per the standing window.
- Timing-claim register for the settle-time authoring pass: cadence 6;
  BEATS+2 cold start; OUTCOME+1/OUTCOME+3 intra-entry; per-warp blocking;
  FIFO-order presentation; claim-at-unload_last with filling-slot fields;
  fields-held-to-outcome per presenting slot; early FIFO pops (K4).

## Fit round

`synth_probe_lsu_coalescer` rerun (P25 continuation) on the remote worker:
assert `M10K == 0` (both working registers stay fabric), expect ≈ +2.2 K regs
and roughly doubled ALM (~2.5–3 K), timing gate 150 MHz. `SYNTH-PENDING` in
`UNTESTED.md` until harvested; composed `lsu_cluster` probe (P27 posture)
re-checked at the next composed round.

## Closeout criteria

Cadence 6 demonstrated in the smoke TB; all Tier-1 gates green; fit harvested
with M10K/DSP assertions passing and 150 MHz closed (or verdict escalated);
docs walked per the trigger table; `project_status.md` updated.
