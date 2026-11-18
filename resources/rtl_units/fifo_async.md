# fifo_async

The dual-clock FIFO (`rtl/common/fifo_async.sv`): Gray-coded binary pointers
crossed through `sync_2ff`, storage in a `prim_ram_sdp_dc` instance, and a
show-ahead REGISTERED head on the read side. `avl_axi3_bridge` and
`host_data_bridge` use it for their clock-domain crossings (spec §5.6.2,
§6.7).

## Contract

- **Write domain** (`wr_clk`, `wr_rst_n`): `push` / `push_data` REGISTERED
  forward, illegal while `full_q`, unguarded. `full_q` is REGISTERED and is
  computed against the read pointer's crossed image, two write edges stale, so
  it may report full while entries are draining but never fails to assert when
  the RAM is full: a producer that gates on it never overruns.
- **Read domain** (`rd_clk`, `rd_rst_n`): `head_valid_q` / `head_data_q`
  REGISTERED forward; no combinational path from the RAM or the crossed
  pointers reaches them. `pop` is COMBINATIONAL backward from the head's
  consumer, illegal while `!head_valid_q`, unguarded. There is no read-side
  empty output: an empty FIFO presents no head.
- **Port idiom.** The names follow the single-clock family where the two
  domains permit, but the clock pair and the absence of `size_q`, `pushes_q`
  and `stall` make it deliberately not port-compatible: substituting a
  single-clock FIFO at a domain boundary is a design error, not a
  parameterization.
- **Reset.** Each domain resets its own pointers, `full_q` / `nonempty_q`
  and valid bits to zero, and `sync_2ff` resets the crossed images to zero;
  `head_data_q` and the storage read register are not reset (`head_data_q`
  is read only under `head_valid_q`). Both sides must be held in reset
  together before traffic. In `cl_core` both resets are the CL's power-on
  reset: a §6.6 `CTRL.RESET` does not reach the crossings. A one-sided reset
  misaligns the pointer pair and is not a state this module can detect.

## Schedule

All cycles are `rd_clk` edges.

| Step | Edges |
|---|---|
| write pointer crosses the synchronizer | 2 |
| `nonempty_q` registers the comparison | 1 |
| RAM read issues (`rd_issue`), datum on `rdata_q` | 1 |
| bus datum captured into the head (`cap`) | 1 |

A push into an empty FIFO therefore reaches the head about five read edges
later. That latency is not a contract point: consumers state throughput and
ordering claims only. The simulator's `hbm_f2` model reproduces this
arithmetic through `hbm_cdc_latency_cycles`.

Once the RAM has data, pop-to-next-head is one read cycle at occupancy >= 2
in the output path, and the read pipeline (RAM read bus to head) refills
behind every pop, sustaining one entry per read cycle.

## Invariants

1. **The crossed write pointer feeds exactly one flop, `nonempty_q`.** The
   RAM read enable (the storage wrapper's `WIDTH`-bit read-register enable),
   the pointer advance and the bus and head valid bits hang off that flop,
   its registered companions and the consumer's `pop`, never off the
   synchronizer-plus-compare cone.
   Unchecked (structural).
2. **`nonempty_q` is never optimistic.** It compares the crossed write Gray
   against the read pointer's next-state Gray (`rgray_d`), so a read issued
   this cycle is already subtracted. It asserts only when the pointer the read
   side holds now was strictly behind the crossed write image one edge
   earlier, and that image only advances, so the entry at `rbin_q` is covered
   by a write whose pointer crossed at least three read-domain register stages
   before the RAM is read. Its extra edge of staleness only makes the FIFO
   look emptier than it is, the same conservative direction as the crossing
   itself: a stale "empty" delays the head by one cycle and can never present
   an entry that is not there. This discharges `prim_ram_sdp_dc`'s
   cross-domain access contract (an entry may be read only after the
   write-pointer value covering it has crossed a two-flop synchronizer).
   No dedicated check; exercised end to end by `rtl/tb/avl_axi3_bridge`.
3. **No datum is lost on the bus.** The wrapper's read register updates only
   on `ren` cycles, so an uncaptured datum parks on `rdata_q`; a new read
   issues only when the bus is empty or its datum is captured into the head
   the same cycle (the `fifo_ram` rule). No dedicated check; exercised by
   `rtl/tb/avl_axi3_bridge`.

## Why this shape

- **A registered non-empty term.** Everything wide on the read side is
  driven from flops and `pop`, so the crossing's timing cone ends at one
  flop. Its cost is one edge of latency on an empty FIFO; while entries are
  in the RAM the term holds high and throughput is unaffected.
- **Power-of-two `DEPTH >= 4`.** The pointers carry one wrap bit above the
  address, and the Gray full test inverts the top two pointer bits, which
  needs at least three pointer bits.
