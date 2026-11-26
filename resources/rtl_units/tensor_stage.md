# tensor_stage

Source: `rtl/core/tensor_stage.sv`. Spec: §2.2, §2.2.1, §4.6.1, §4.7, §5.7.
Sim mirror: `TensorUnit` (`sim/src/timing/tensor_unit.cpp`).

## Contract

**Admit view (upstream `tensor_cmd_fe`).** The unit reads the arrival head
(`seq_valid_q`, `seq_cmd_q`) and drives `seq_take`. It admits ops strictly in
arrival order; admitting is what the model calls a push onto `filled_`.

- `TMMA`: admitted on the cycle its fill is decided, which needs the read-port
  grant already committed (§5.7).
- `TMEMLD`: admitted as soon as it is startable. It needs no fill and no slot,
  but it needs the read port later for its burst, so admitting it blocks every
  later admit, of any class, until the burst's last read.
- `TMEMZ`: admitted as soon as it is startable; it blocks nothing.

`inflight_full_q` gates admission because `seq_take` while full is illegal;
`tensor_core_cluster` sizes `INFLIGHT_DEPTH` so it never binds.

**Start view (downstream `tensor_seq`).** `str_*` presents the oldest admitted,
unstarted op from an in-order `rtl/common/fifo_reg` plus a head bypass: an op
admitted into an empty queue is presented on its admit cycle. The bypass data
(`seq_cmd_q`, `w_alloc_q`) are flops, but its `str_valid` is `admit_fire`, the
admission cone. The bypass is what lets a `TMEMZ` be admitted and taken on the
cycle it reaches the arrival head, the tightest schedule `tensor_cmd_fe` allows.
`str_take` is illegal while `!str_valid`, and a `TMEMLD` take is illegal without
the committed grant, because beat 0 of its burst is read on the take cycle.
`start_gap` comes from `tensor_seq`: high while a taken op has not passed its
start cycle, with a per-class shape.

**Read-out port and weight planes.** `a_rd_en/_slot/_row` are captured on arrival;
`a_rd_data_q` is the logical activation row `TENSOR_RD_LEAD` cycles later, so the sequencer
drives beat B's index `TENSOR_RD_LEAD` cycles before B. The weight tiles have no read-out:
`w_plane_q` is every slot's weight store, the flops themselves in logical row order (plane s
at `[s*DIM*128 +: DIM*128]`, row k at `[k*128 +: 128]`), read by `tensor_array` on the
tile's commit cycle alone. `str_slot` is the op's pair slot, which addresses both stores.

**Scratchpad.** `smem_rd_en` / `smem_rd_addr` are combinational out of
registered fill and burst state, and of `str_take` for a burst's beat 0;
`smem_rd_data_q` is the bank row one cycle after its address. Ownership is
timing_discipline.md row 21(a): the REGISTERED grant `smem_owned_q`, set only
while `smem_port_busy_q` is clear, and the COMBINATIONAL `smem_acquire`, which
wins the same-cycle tie against a `SHLD` pop. `smem_req` is the request level
and is not gated by the freeze.

**Freeze.** Every register is enabled by its replica of `stall`, and `seq_take`, `smem_rd_en`
and `smem_acquire` are gated by the control replica, so a frozen cycle admits nothing, reads
nothing, and neither acquires nor releases the grant. A fill read whose data cycle is frozen
keeps its capture pending (`fill_wr_valid_q` holds) and writes on the first unfrozen cycle,
so `smem_rd_data_q` must hold across the freeze. It does: the scratchpad is exempt from the
freeze, but `smem_bank_array` updates `rd_data_q` only when `rd_en` is high, and the held
grant keeps `SHLD` off the read port.

## Schedule

F is a fill's decide cycle; S is the op's start cycle, which is its take cycle
for a `TMMA` or `TMEMLD`; `LEAD_IDX = max(FILL_READS - TENSOR_RD_LEAD, 0)`.

| Cycle | Event |
|---|---|
| F | admit, slot claim, round-robin advance, descriptor captured, `fill_go_q` set; no read |
| F+1+k | fill read k, k = 0 .. `FILL_READS`-1: weight bank rows ascending, then activation |
| F+2+k | read k's row on `smem_rd_data_q`, written through the crossbar at the end of the cycle |
| F+3+k | read k's row readable from the buffer |
| F+`FILL_READS` | last read; the next fill may be decided; `slot_ready_q` set at the end |
| F+1+`LEAD_IDX` | `str_ready_next3` first asserts for the slot |
| S ≥ F+1+max(`FILL_READS`, `TENSOR_RD_LEAD`) | earliest residency-bound start (spec §4.6.1) |
| S+`DIM` | the slot's operand stream ends and it is released |

Read-out of an index presented at X: capture at X, select decode at X+1, mux at X+2, data
on the port at X+3. Activation beat i is on the port at S+1+i and muxed at S+i; the plane
is read at S+1+`TENSOR_ARRAY_IN_STAGE` (S+2 at the default).

TMEMLD burst, B = `BURST_BEATS`:

| Cycle | Event |
|---|---|
| S | beat 0 address `str_cmd.a_base`, under the committed grant |
| S+1 .. S+B-1 | beats 1 .. B-1 off `burst_run_q` / `burst_idx_q` |
| S+k+1 | beat k on `smem_rd_data_q`; beats 0 .. B-2 captured into `burst_hold_q` |
| S+B | `burst_data_valid_q`: the chain point; `tensor_drain` drives the overwrite port |
| S+B+1 | the overwrite write is presented; the move completes |

`tmemld_pending_q` clears on the last burst read, so a fill behind a burst is
first decidable at S+B and reads from S+B+1.

The grant is requested from the first cycle a fill could be decided but for
the grant (at least one cycle before its decide cycle when the grant must be
acquired, since the decide needs the committed grant) through its last read,
and for a burst from the cycle its TMEMLD is next to start through its last
beat; it is released the cycle after the last read (§5.7).

## Invariants

Named properties are in `rtl/formal/tensor_stage_sva.sv`.

1. **Pinned fill order and length.** Every fill is `FILL_READS` aligned
   bank-row reads on consecutive cycles from F+1. Checked by
   `p_fill_read_addr`, `p_fill_consecutive`, `p_no_stray_read`, `p_read_aligned`.
2. **Fill and burst never share a read cycle.** A `TMEMLD` is admitted only
   when no fill read is owed after this cycle (`fill_free`), and once
   admitted it blocks every admit until its burst's last read. The only cycle a
   fill read and a burst read could share is that admit cycle, and the burst
   rides the `TMEMLD`'s start, which strict move ordering (§4.6.1) places after
   the completion of the `TMMA` whose fill that read belongs to. The block arms
   on `admit_fire`, not on the queue push, because a `TMEMLD` taken through the
   head bypass is never pushed; the clear has priority so a one-read burst
   arms nothing. Checked by `p_fill_burst_exclusive`.
3. **No read-out bypass is needed.** Logical group g of the activation tile is first muxed
   by its lowest row, g·`CH_PER_FILL`, so group 0 is the worst case; the §2.2 group remap
   (below) can deliver it up to `GRD_SWZ` = 2^`GRP_W` - 1 reads late. The plane is read
   whole, so its worst case is the last weight read. At the default geometry (S = F+9):

   | Row | Worst read | In buffer | Read | Margin |
   |---|---|---|---|---|
   | weight tile (plane) | F+4 | F+6 | commit S+2 = F+11 | 5 |
   | activation group 0 | F+6 | F+8 | first mux S = F+9 | 1 |

   The fill length, not the read-out depth, sets these margins: with the lookahead clamp
   inactive the activation margin is `FETCH_PER_TILE` - 2 - `GRD_SWZ`. The plane must also
   be read before the release at S+`DIM`, a margin of `DIM` - 1 - `TENSOR_ARRAY_IN_STAGE`.
   Checked at elaboration by `g_rdw_guard`, which recomputes all three from the parameters;
   each weight row's landing tick by `p_plane_row_is_fill`, the plane by `p_plane_whole_at_commit`.
4. **The request has no hole.** The decide cycle is covered by clause (d), the
   first-read cycle and every run cycle by clause (c), a burst's take cycle by
   clause (a) and its later beats by clause (b), so the grant is never released
   inside a fill or a burst. Checked by `p_request_while_filling`,
   `p_hold_while_needed`, `p_release_when_idle`, `p_no_read_without_grant`.
5. **Clause (a) keys on the start cursor.** The admit head advances on
   `str_take`, and `tensor_seq` takes a `TMEMZ` at its commit, up to
   `TENSOR_RD_LEAD` cycles before its execute cycle. Unqualified, clause (a)
   would request and acquire the grant early for a `TMEMLD` queued behind that
   `TMEMZ`, and since a `TMEMLD` starts on the committed grant, it would start
   early. `start_gap` covers exactly that window. On a `TMEMLD`'s own start
   cycle the request stays asserted, because its burst drives the port then.
   The per-class shape of `start_gap` is `tensor_seq`'s. Unchecked here.
6. **The allocation pointer names a free slot.** The startability gate reads
   the busy count; the fill lands at `w_alloc_q`. Slots are claimed in
   admission order and released in start order, each stream `DIM` cycles long,
   so the busy slots are always the ones just behind the pointer. Checked for the weight
   planes by `p_no_fill_into_held_slot` and `p_plane_stable_while_held`.
7. **`ADMIT_DEPTH` ≥ `FILL_READS` + 2 never moves a start.** With the queue
   full and its head starting at T, the op admitted in its place decides at
   T+1, reads from T+2 and is resident at T+2+`FILL_READS`, while the
   `ADMIT_DEPTH`-1 ops ahead of it take distinct start cycles, so it cannot
   start before T+`ADMIT_DEPTH` anyway. Unchecked.
8. **Freeze.** Checked by `p_frozen_no_pulses`; `p_frozen_holds_state` covers the grant and the
   valid outputs, `p_plane_frozen_holds` the weight planes, and the testbench cases "a freeze
   burst is indistinguishable from no freeze" and "a frozen data return keeps its capture
   pending" the rest. Replicas: one level (`a_stall_uniform`), count by `g_ts_stall_repl_guard`.
9. **Read-out latency equals `TENSOR_RD_LEAD`.** The three read-out ranks are
   written out, not generated from the constant. Checked by `p_a_rd_latency`.
10. **`DIM` = 16.** The crossbar's key split is written for a 4-bit row index. Unchecked
    in RTL; the simulator's config rejects any other `tensor_array_dim`.

## Why this shape

**Flop storage.** A fill read is a whole 512-bit bank row landing in one cycle,
and the fill schedule has no slack to spread it. A block-RAM port that wide
gangs many RAMs purely for width on a 1 KB structure, and the 128-bit read side
would need a second gang. The buffer is therefore `SLOTS` × 2 × 256 B of
registers, clock-enabled by the freeze and read through one-hot muxes. No RAM,
ROM or wide multiply is inferred, so no `rtl/prim/` wrapper is used.

**Decide/act split.** Deciding a fill (an op at the head, previous fill
retiring, slot free, no burst owed, grant committed, which slot) is a wide cone
rooted in `tensor_cmd_fe`'s head flops. Acting on it drives the scratchpad
address port and the lookahead `str_ready_next3`. A register between them keeps
the admission cone out of both; admission timing does not move. For the same
reason the lookahead clamps at read 0: index -1 would be the decide cycle.

**Three read-out ranks.** Capture registers terminate the cross-module leg
from `tensor_seq`'s beat counter and slot register, so the select decode starts
from registers on both sides. The extra rank is paid for by one more cycle of
sequencer lead, which `str_ready_next3` provides.

**Normalization on the fill write.** The §2.2 permutation
`chunk(r) = (r & 8) | ((r & 7) ^ T)`, T = (base >> 8) & 7, acts independently
on the two halves of the row index at the `CH_PER_FILL` boundary: logical
group g sits in physical bank row g ^ K (K = T[SWZ_W-1:SUB_W]) and position k
at sub-chunk k ^ T[SUB_W-1:0]. One landing row therefore carries one whole
aligned group, so the un-permutation is a key-controlled permutation within
the landing row (the crossbar) plus a group remap (the write enables), with
no cross-row movement, no second write port and no change to the address
walk. Where a bank row spans the whole 8-row swizzle group, K is empty. The
key reaches the write path as a register (`fill_wr_key_x_q`), and the read
side carries no key at all.

**Key replication.** The key selects all `CH_PER_FILL` chunk muxes at once.
One register copy per output chunk, kept distinct by attribute, gives each
copy one mux and one set of group compares.

**Planes instead of a weight read-out.** The array commits a whole weight tile on one edge,
so the store is the port; the read-out mux serves the activation tile alone.

**Freeze replicas.** The buffer is the densest clock-enable load in the SM
(unchecked). The freeze is split along the buffer's own generate loop, one
replica per tile store plus one for everything else, so no register reads two replicas.
