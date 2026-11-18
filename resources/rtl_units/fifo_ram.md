# fifo_ram

The deep member of the show-ahead FIFO family (`rtl/common/fifo_ram.sv`): a
REGISTERED head and skid in front of a `prim_ram_sdp` instance at
`OUTPUT_REG = 0`. It is port-compatible with `fifo_reg` and `fifo_mlab`.

## Contract

- **Push** (`push`, `push_data`): REGISTERED forward. Illegal while `full_q`,
  even when a pop happens in the same cycle. Unguarded.
- **Head** (`head_valid_q`, `head_data_q`): REGISTERED forward. No
  combinational path from `push_data` or from the RAM's read data reaches
  either.
- **Occupancy** (`full_q`, `size_q`, `pushes_q`): REGISTERED forward. `size_q`
  counts every accepted, not-yet-popped entry wherever it sits. `pushes_q`
  wraps; a producer's in-flight count `issued - pushes_q` is exact in modular
  arithmetic.
- **Pop**: COMBINATIONAL backward from the head's consumer. Illegal while
  `!head_valid_q`. Unguarded.
- **Stall**: COMBINATIONAL backward. Every register, both pointers, the
  counters, the valid bits and the head and skid data are enabled by
  `tick_en = !stall`, and both RAM enables are gated with it, so a stalled
  cycle accepts, writes, reads and pops nothing.

## Schedule

```
push -----+--> bypass ------------------------------+
          |                                          v
          +--> prim_ram_sdp --> read bus (rd_s1_q) --+--> first free of [head], [skid]
```

Three slots can hold an entry outside the RAM: the head, the skid behind it,
and the RAM's read-data register (the bus). An entry entering the output path
takes the first slot free after the pop; the skid moves to the head on a pop.

| Event at cycle T | Visible at T+1 |
|---|---|
| push into an empty FIFO | the pushed entry at the head, through the bypass; it never makes the RAM round trip |
| pop at `size_q >= 2` | the next entry at the head, from the skid if it is occupied, else from the bus (invariant 1 rules out the RAM) |
| `rd_issue` | the read datum on `rd_s1_q`, held there until captured |

A push goes to the RAM unless the RAM is empty and the output path has a slot
for it behind any bus datum captured the same cycle. The bus datum is the
oldest entry outside the head and skid, so it takes the first free slot and a
bypassing push the one behind it; both land in one cycle, oldest first, only
when head and skid are both free after the pop.

## Invariants

1. **The RAM is never the second entry:** `ram_cnt_q > 0` implies
   `skid_valid_q || bus_valid_q`. This is what lets a pop at occupancy >= 2
   present the next entry in one cycle at any depth. Two rules preserve it:
   a push bypasses the RAM only when the RAM is empty and the output path has
   room for it behind anything arriving off the bus this cycle; and a read
   issues whenever the RAM holds an unread entry and this cycle's bus datum,
   if any, is being captured. Checked: `fifo_ram_sva` `p_ram_never_second`.
2. **The skid is never occupied ahead of the head.** The path compacts toward
   the head. Checked: `p_skid_implies_head`.
3. **Every accepted entry sits in exactly one place.** Checked:
   `p_slot_accounting`.
4. **No datum is lost on the bus.** A read issues only when the bus is empty
   or its datum is captured into the output path the same cycle; an
   uncaptured datum parks in `rd_s1_q`, which holds while `ren` is low.
   Checked: `p_pop_next_head_from_bus`, `rtl/tb/fifo_ram`, and the
   three-sibling comparison in `rtl/tb/fifo_equiv`.
5. **No same-row read-during-write.** Invariant 1 puts the head and one of
   skid or bus outside the RAM, so `ram_cnt_q <= DEPTH - 2`; a read issues
   only when `ram_cnt_q > 0`, so the read and write pointers cannot coincide.
   `prim_ram_sdp` leaves that collision undefined and this FIFO never relies
   on it. Checked: `p_ram_cnt_bound`, `p_no_rdw_collision`,
   `p_no_read_of_empty_ram`.
6. **A stalled cycle is a no-op.** Checked: `p_stall_no_ram_access`,
   `p_stall_holds_state`, `p_stall_holds_head_data`; `skid_data_q` has no
   property and is covered only end to end, by the freeze-twin case in
   `rtl/tb/fifo_ram`.

## Why this shape

- **`OUTPUT_REG = 0`.** At `OUTPUT_REG = 1` the wrapper's second read stage
  advances on the previous cycle's `ren` with no enable of its own, so a datum
  could move out from under a consumer frozen by `stall`. At `OUTPUT_REG = 0`
  the wrapper's only read state is `rd_s1_q`, written only on a cycle with
  `ren` high, and `ren` is `tick_en`-gated, so the RAM freezes with the FIFO.
  The head and skid data registers are the enabled registers that capture
  `rd_s1_q` before a later read can overwrite it.
- **Three slots outside the RAM.** A short queue never touches the RAM, and
  read-ahead keeps the skid or the bus loaded whenever the RAM holds anything
  (invariant 1), which is what the one-cycle pop-to-next-head promise needs.
  It is also the stated reason `DEPTH` must be at least 4; the requirement is
  unguarded, and that the code depends on it is unchecked.
- **Power-of-two RAM.** The RAM has `2**$clog2(DEPTH)` rows so its pointers
  wrap by truncation; a power-of-two `DEPTH` adds no rounding rows (the RAM
  still never holds more than `DEPTH - 2` entries, invariant 5).
