# fifo_mlab

The wide-shallow member of the show-ahead FIFO family
(`rtl/common/fifo_mlab.sv`): a REGISTERED head in front of one `prim_ram_mlab`
LUTRAM ring. It is port-compatible with `fifo_reg` and `fifo_ram`.

## Contract

- **Push** (`push`, `push_data`): REGISTERED forward. Illegal while `full_q`,
  even when a pop happens in the same cycle. Unguarded.
- **Head** (`head_valid_q`, `head_data_q`): REGISTERED forward. No
  combinational path from `push` or `push_data` reaches either.
- **Occupancy** (`full_q`, `size_q`, `pushes_q`): REGISTERED forward, as in
  `fifo_reg`.
- **Pop**: COMBINATIONAL backward from the head's consumer. Illegal while
  `!head_valid_q`. Unguarded. In the head path it reaches only the capture
  enable, never the LUTRAM address or the data select; it also feeds the
  occupancy and read-pointer next state.
- **Stall**: COMBINATIONAL backward. Every register (head, pointers,
  counters, predicates) is enabled by `tick_en = !stall`, and the ring write
  is `push_fire`, itself `tick_en`-qualified.
- **Parameters**: `DEPTH` is a power of two, because the pointers wrap by
  truncation, and at most 32; a queue that outgrows 32 rows uses `fifo_ram`.
  Both limits are elaboration-guarded (`g_depth_guard`).

## Schedule

Every accepted entry is written into the ring at `wr_ptr_q`. The head entry
lives at `rd_ptr_q` and is mirrored in `head_data_q`; the ring keeps the
head's slot until a pop advances `rd_ptr_q` past it, and a popped slot's
data is never captured again. The ring's asynchronous read port is addressed by
`rd_nxt_q`, the slot behind the head, on every cycle.

The head register loads on exactly two kinds of cycle and holds on every
other:

| Event at cycle T | Head at T+1 | Arm |
|---|---|---|
| push with occupancy net of a same-cycle pop equal to zero (the **bypass**) | the pushed entry | `push_data` |
| pop at `size_q >= 2` (the **promote**) | the slot behind the old head | ring read data |

The arm select is `take_push_x = !(size_q >= 2)`: whenever the ring holds at
most the head, a push accepted this cycle is the next head. A promote never
selects it (it needs occupancy >= 2) and a bypass always does (it needs at
most one entry standing). The capture enable is
`tick_en && (pop ? ((push && size_q == 1) || size_q >= 2) : (push && size_q == 0))`,
with each `size_q` test read from the band's registered predicate.

## Invariants

1. **`rd_nxt_q == rd_ptr_q + 1` on every cycle**; both advance together on a
   pop. The read is combinational off a value that stood at the clock edge, so
   its data is a function of committed state alone, except in a cycle that
   writes the same slot (a push at occupancy 1), where it is undefined and not
   captured (invariant 2). Checked: `fifo_mlab_sva`
   `p_cap_ptr_behind_head`.
2. **No captured same-address read-during-write.** `prim_ram_mlab` leaves a
   same-address read during a write undefined. The ring read is captured only
   on a promote, which reads the slot behind a head with at least one entry
   behind it, while the write targets the slot behind all live entries; the
   two pointers coincide only at occupancy 1, where the read is never
   captured (a same-cycle push there either bypasses, with a pop, or leaves the
   head standing, without one). Checked: `p_no_captured_rdw_collision`.
3. **The live span equals the occupancy:** `wr_ptr_q - rd_ptr_q == size_q`
   modulo the ring. Checked: `p_ring_census`.
4. **`bypass` is exact:** it fires when the pushed entry becomes the head.
   The named net exists for the checker; the banded enables fold the same
   verdict from registered predicates. Checked: `p_bypass_coherent` checks the
   net against its definition only; the head taking the pushed entry is
   checked by `p_push_empty_visible_next_cycle` (empty) and the same-cycle
   push-and-pop case of `rtl/tb/fifo_mlab` (occupancy 1).
5. **Latency clauses and freeze.** Checked:
   `p_push_empty_visible_next_cycle`, `p_pop_next_head_from_ring`,
   `p_stall_holds_state`, `p_stall_holds_head_data`; the three-sibling
   comparison in `rtl/tb/fifo_equiv`.

## Why this shape

- **LUTRAM for wide-shallow.** `fifo_reg` would spend `DEPTH x WIDTH` flops
  plus a full-width shift network; `fifo_ram` spends block RAM on a queue too
  shallow to fill it. Here only the head register holds entry data in flops.
- **A registered read address.** Addressing the ring from `rd_nxt_q` rather
  than from `rd_ptr_q + pop` keeps the pop out of the address and data paths.
  The data select reads `size_q` alone, so the pop is one LUT ahead of the
  head flops.
- **`EN_REPL` bands.** The capture enable and the arm select steer every head
  bit, so at a wide `WIDTH` they are two nets with very large fan-out and
  almost no logic depth. `EN_REPL` splits the head register into bands, each
  with its own copy of the enable and select cone. The occupancy predicates
  (`eq0_x_q`, `eq1_x_q`, `ge2_x_q`) are flops, one per band, written from
  `size_d` so each describes this cycle's `size_q`. They are registered
  rather than derived because a synthesizer merges equivalent combinational
  copies back into one driver even under `dont_touch`, whereas distinct flops
  give every band a LUT no other band's is equivalent to. Every band is the
  same logic on the same cycle, so no legal `EN_REPL` changes behavior.
