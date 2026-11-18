# lsu_gather_file

The load gather buffer file (`rtl/core/lsu_gather_file.sv`). Spec: §5.2.1,
§5.2, §5.3, §4.3, §4.7, §8. Sim mirror: `LoadGatherBufferFile`
(`sim/include/gpu_sim/timing/load_gather_buffer.h`).

## Contract

**Claim in (`gcl_*_q`), busy out (`gb_busy_q`).** `lsu_coalescer` claims one
row = {warp, entry} per load with at least one live lane, carrying the
destination and the active mask, which is latched as the expected mask and
never re-sampled. A fully inactive load is completed by the coalescer at the
unload with no claim (§5.2's residual seed), so a claim's mask is never empty.
Completion is captured only under a fill, and a zero-mask claim receives none,
so its row would stay busy with nothing presented (the sim would instead
complete it at claim with a zero-mask writeback); the obligation is
unguarded. `gb_busy_q` is a flop, so a claim is visible the cycle after it is
taken; the sim publishes its busy level the same way. The coalescer's gate is "the warp's ENTRIES-bit slice is full", and the entry it
claims is the lowest clear bit of that slice.

**Fill in, two faces.** The L1 hands over each extraction as the §5.3 phased
walk, one beat per cycle at most across all warps (§5.2.1's single extraction
port), so one RAM write port suffices and no arbiter is needed.

- `wbb_*_q`, the data face: one record per beat. `wbb_valid_q` is the RAM write
  enable (gather-qualified at its source), `wbb_tag_q` names the row, the data
  replicates across the row and `wbb_srv_q`, placed at `wbb_ph_oh_q`'s phase,
  sets the byte enables. A beat for an empty phase has a clear serve mask and
  writes nothing (`prim_ram_sdp_be` defines `wen` with `wben == '0` as a no-op),
  so the walk stays uniform.
- `wb_*_q`, the control face: one pulse on the run's last beat, carrying the
  extraction's whole lane mask (a subset of the claimed mask) and the same
  tag. It is the only event the
  completion logic reacts to.

Neither face has a backward wire: a write is never refused, and the L1's beat
sequencer has no stall input.

**Writeback request out (`wbr_*_q`, `wbr_accept` in).** Held until
`wb_arbiter` accepts it; gather loads are the arbiter's top priority (§4.7).
`wbr_accept` while `!wbr_valid_q` is illegal, and `accept_fire` qualifies it
with the presenting state anyway, so an out-of-contract pulse releases
nothing.

**x0-drop out (`gxd_*_q`).** §4.3's per-warp LSU-outstanding counter is
decremented by whichever event ends a global entry; a live-lane load has two
such events, the writeback release (visible as `wbr_valid_q && wbr_accept`)
and the x0 drop, which releases without presenting. `gxd_valid_q` /
`gxd_warp_q` publish the drop as a one-cycle pulse naming the warp, on the
cycle `drop_q` stands, which is when the sim calls `release_outstanding` on
its drop path. Without it each x0 load would leak a count and wedge the
warp's issue gate at `gather_entries`. The pulse is freeze-exempt: this unit
has no stall input and the drop touches no shared port, so it fires on frozen
cycles too; `scoreboard` commits it un-gated.

## Schedule

T is the cycle a completion is visible in `cand_q` / `drop_q`, one cycle after
the completing fill pulse.

| Event | Cycle |
|---|---|
| completing fill pulse (and its last beat) | T-1 |
| `cand_q` set; winner picked if `GB_IDLE` (`pick_go`) | T |
| `drop_q` set; `gxd_valid_q` stands | T |
| `GB_PICK`: read issued from `wbr_row_q` (`rd_go`) | T+1 |
| `GB_READ`: read in flight (`OUTPUT_REG = 1`) | T+2 |
| `wbr_valid_q` with `wbr_data_q` stable | T+3 |

The completion-to-request distance is the sim's
`LSU_GATHER_WB_REQUEST_CYCLES`. The drop does not pay the pick: it fires off
its own registered bit at T. After an accept the sequencer returns to
`GB_IDLE` and the row's `cand_q` clears on the same edge.

Writebacks across one warp's entries may complete out of order: §5.2.1 orders
fills before the writeback within an entry and imposes nothing across entries.
A warp's second load can retire before its first if the first missed. The
scoreboard's WAW gate makes concurrent entries of one warp name distinct
destination registers, so no two writebacks race for one target.

## Invariants

1. **At most one of `cand_q[r]` / `drop_q[r]`, and either implies
   `gb_busy_q[r]`.** Both are written on one edge under complementary enables
   (`dest_q[r]` zero or not) and cleared together by the claim, the release
   and the drop; only a fill sets one, and a fill targets a busy, incomplete
   buffer by contract. No assertion checks it; the testbench's randomized
   sweep exercises it.
2. **`missing_q[r] == expected_q[r] & ~slot_valid[r]` while `gb_busy_q[r]`.**
   A release or drop zeroes `missing_q[r]`, so a free row holds zero.
   §5.2.1 states completion as `filled_count == popcount(expected_mask)`. A slot bit is set
   only inside the expected mask (a fill's mask is a subset of the claimed
   mask), so `slot_valid | wb_mask == expected` is exactly
   `missing & ~wb_mask == '0`, the per-row `row_completes` test. The
   containment is a producer obligation; the testbench's stimulus legality
   check (against its reference model) refuses stimulus that breaks it.
3. **No beat writes a row while it is read.** `prim_ram_sdp_be` leaves a
   same-address read-during-write undefined. A row is read only while its
   buffer is complete, and a complete buffer takes no further fill, so no
   later beat targets it (a further run's beats are inseparable from the
   control pulse the contract forbids). Every beat of the completing run lands
   at or before the completing edge; the pick takes T and the read is issued
   at T+1, two edges after the last write. Other rows, including the same
   warp's other entries, are mixed-address traffic, which the wrapper defines.
   Unchecked beyond the testbench's "fill into one row while another is read"
   case.
4. **`rr_ptr_q` advances only on a real accept, to `winner + 1`.** §5.2.1's
   fairness is over rows, not warps, so a warp with several completions
   queued takes turns interleaved with the others. An x0 drop never competed
   for the port, so it must not reorder the loads that do. Checked by the
   testbench's x0 ordering case.
5. **At most one drop per cycle.** `drop_q[r]` rises only under `fill_oh[r]`,
   which is one-hot because one control pulse exists per cycle machine-wide,
   and it falls on the next edge. Many rows could drop at once without
   contending for anything; it is the fill face that bounds the population.
   Checked by the testbench's drop-pulse cases.
6. **`wbr_data_q` holds for the whole presentation.** It is the wrapper's
   output register, not a copy: `rdata_q` holds while `ren` is low, and no
   second read is issued until the present request is accepted. Beats landing
   in other rows meanwhile cannot disturb it. Checked by the testbench's
   long-hold case.

## Why this shape

**Row-indexed, routed by the tag.** §5.2.1 gives each warp ENTRIES buffers,
so every structure is indexed by the flat row and the entry index rides the
tag. That is the whole routing argument; it needs no appeal to WAW
uniqueness, and the sim routes the same way. The L1 never interprets the tag,
so the entry field costs the cache and its MSHR file nothing. ENTRIES is at
least two: a one-entry file has no entry field and would be a different unit.

**Values in block RAM, control in flops.** The values are LANES x WORD_W bits
per row, written at most once per beat and read once per load, so they live
in one `prim_ram_sdp_be` with per-byte enables, which make a partial write
possible without a read-modify-write. The control state (`gb_busy_q`,
`dest_q`, `expected_q`, `missing_q`, the dispositions) is narrow and, but for
`expected_q`, read by per-row logic every cycle, so it stays in flops.
`expected_q`'s only reader is the presentation latch; why it is not in a RAM
is unchecked. The request face's data is the RAM's own output register,
which keeps a LANES x WORD_W copy out of the unit.

**Completion decided at the fill, by decoded enables.** Every row computes
`missing_q[r] & ~wb_mask_q == 0` unconditionally and the fill's decoded
one-hot is only the capture enable on that row's disposition bit: the cone is
flop, AND-NOT, zero test, flop, with no ROWS:1 select in front of it and no
added cycle. Holding the complement means the test reads two operands, not
three. The disposition (present or drop) is chosen by `dest_q`, settled since
the claim, so the pick starts at a flop rather than at
`complete & (dest != 0)`. These are timing-driven; undoing them needs a fit.

**The pick is its own cycle, and banded.** The pick is a masked-priority
select (thin to rows at or after the pointer, take the lowest set bit, else
the lowest set bit overall) with no adder and no data shift. The winner is
registered before the read address and the metadata mux use it, so the mux
runs against a settled index. Each leg is split into PGROUPS bands with a
band-wide chain and a band-occupancy chain in parallel; the lowest set bit is
in the lowest occupied band, and with power-of-two bands the index is
{band, within-band}, so no separate encode follows. Both are timing-driven.
