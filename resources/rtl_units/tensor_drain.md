# tensor_drain

Source: `rtl/core/tensor_drain.sv`. Spec: §2.2, §4.3, §4.6.1, §4.7, §7.1.
Sim mirror: `TensorUnit` (`sim/src/timing/tensor_unit.cpp`): `compute_tmem_write()`,
`accumulate_read_parity()`, `current_tmemrd_port_conflict()`, and the completion pop in
`commit()`.

## Contract

**Descriptor stream in (from `tensor_seq`).** One REGISTERED descriptor per started op,
in start order, at most one per cycle, pulsing on its descriptor cycle P. No numeric
timing field crosses the boundary: every TMMA drain event is a fixed offset from P built
from package constants, and every move event keys on `desc_done_q`. `desc_done_q` is a
separate REGISTERED wire, high on a move's chain point C and never for a TMMA. A stream
that breaks `tensor_seq`'s contract, or that overruns `DESC_DEPTH`, is undefined
behaviour and is not guarded (the `fifo_reg` discipline).

**Accumulate drive out (to `tensor_mem`).** `acc_valid_q`, `acc_row_q`, `acc_half_q`,
`acc_last_q` qualify the beat that `tensor_array` puts on `tensor_mem`'s `acc_data_q` on
the same cycle. The unit supplies addressing and valids only; operand data never passes
through it.

**Overwrite drive out.** `ovw_valid_q` is `desc_done_q` wired through, so a move's row is
driven on C and `tensor_mem`'s depth-1 overwrite port presents it at C+1. `ovw_zero_q`
picks the payload the cluster presents: zeros for `TMEMZ`, the scratchpad burst return for
`TMEMLD`.

**Completion out.** `head_done_q` goes to `tensor_cmd_fe`, high on the cycle the retiring
op's final TMEM write is presented (§4.6.1's uniform completion rule): at most one per
cycle, in arrival order.

**Parity status out.** `drain_parity_valid_q` / `drain_parity_q` feed the §4.3 `TMEMRD`
row-parity issue gate: an accumulate read is scheduled three cycles from now, and this is
its row parity.

**Freeze.** Every register is enabled by `!stall`. The port drives are held, not gated,
while frozen; `tensor_mem` and `tensor_cmd_fe` are frozen by replicas of the same stall bit
and accept each exactly once.

## Schedule

S is the op's start cycle, L = `TENSOR_ARRAY_LAT`, R = `TMEM_RMW_PIPE`, r is a `TMEMZ`'s
residual commit lead (`tensor_seq`), B = `TENSOR_TMEMLD_BURST`.

| Op | P | Accumulate read | Write presented | `head_done_q` |
|---|---|---|---|---|
| TMMA | S-2 | row i at P+3+i+L, row = `desc_row_q`+i | read + R | last row's write |
| TMEMZ | S-r+1 | none | C+1 = S+2 | with the write |
| TMEMLD | S+1 | none | C+1 = S+B+1 | with the write |

TMMA chain from the descriptor pulse at P:

| Cycle | Event |
|---|---|
| P+L-1 | `pre_start` (lead pipe output, depth `LEAD_D` = L-1); descriptor popped |
| P+L+i | lookahead beat i in `pre_*`, published as the parity status |
| P+L+3+i | beat i on `acc_*` after the three port registers |
| P+L+3+(DIM-1)+R | last write presented; `head_done_q` (arm depth `DONE_D` = R-1 plus the register) |

Array alignment: activation row i enters the array at S+1+i and leaves L cycles later, and
`tensor_mem`'s accumulate port must be driven on that exit cycle because its c0 is the
read. With P = S - (`TENSOR_RD_LEAD` - 1), P+3+i+L is that cycle exactly when
`TENSOR_RD_LEAD` = 3. The last write then lands at S + DIM + L + R = S + `TENSOR_TMMA_LAT`,
and the drive run [P+3+L, P+3+DIM-1+L] is the sim's accumulate window
[C - (R + DIM - 1), C - R].

Back-to-back TMMAs publish descriptors DIM apart, so their runs abut with no gap and no
overlap, as the array's output rows do. A new run's arm lands on the previous run's last
lookahead beat; the load has priority over the advance.

## Invariants

Named properties are in `rtl/formal/tensor_drain_sva.sv`.

1. **No aliasing past row 4095.** `effective_row` is at most 0xFFF, but §2.2's
   wrap-once-then-clamp rule does not re-wrap `effective_row + i`, so the sweep reaches
   0xFFF + DIM - 1 and is counted in 13 bits. A 12-bit sweep would wrap onto live rows
   0..14. The port drive folds a 13th-bit row onto `ROW_OOB`, which `tensor_mem`'s §7.1
   clamp drops; rows 512..4095 pass through and `tensor_mem` clamps them. Checked by
   `p_fold_is_oob`, `p_fold_never_aliases`, `p_in_range_passes`.
2. **Runs are exact.** DIM consecutive drive cycles at consecutive rows, `last` on the
   final beat, one half per tile. Checked by `p_row_in_order`, `p_run_unbroken`,
   `p_last_marks_end`, `p_half_stable`.
3. **The status leads the drive by exactly three logical cycles** and carries the true
   (unfolded) sweep parity, clamp-blind. Checked by `p_parity_leads_drive`,
   `p_parity_of_true_row`, `p_parity_of_base_row`, `p_parity_covers_folded`.
4. **One queue, one cursor.** Descriptors leave the queue at their consumption point: a
   TMMA's at `pre_start` (P_tmma + L - 1), a move's at its C. These points are in
   descriptor order and never coincide while L > `TENSOR_RD_LEAD`. A move ahead of a TMMA
   is consumed by P_tmma + `TENSOR_RD_LEAD` - 1 (the TMMA's S) at the latest, because the
   TMMA starts no earlier than the move's C; a `TMEMZ` committed with the full lead
   reaches exactly that. A move behind it is consumed no earlier than
   P_tmma + `TENSOR_TMMA_LAT`, because it starts no earlier than the TMMA's completion.
   The latency bound is checked at elaboration by `g_lat_guard` (which also needs
   `LEAD_D` ≥ 2); the move side by `p_ovw_payload` against a shadow move queue; the TMMA
   side (each walk takes its own descriptor's row) by the reference-model scenarios of
   `rtl/tb/tensor_drain/tb_tensor_drain.cpp`.
5. **The r = 0 bypass is exactly the empty-queue case.** A `TMEMZ` that commits with
   r = 0 reaches its chain point on its own descriptor cycle (P = C), before a registered
   FIFO head could show it, so it is served straight off the descriptor and never pushed.
   A move with P ≤ C-1 was pushed in time to be the queue head at C. Everything older
   has been consumed, and nothing newer is ahead of it because P strictly increases.
   Checked through `p_ovw_payload`.
6. **One completion per cycle.** A TMMA's completion and a move's never coincide: a move
   after a TMMA starts no earlier than the TMMA's C, and a TMMA after a move completes
   `TENSOR_TMMA_LAT` after it starts. Checked by `p_done_exact`, `p_done_no_merge`.
7. **Moves never collide.** Every move's write sits one cycle after its own chain point,
   so moves stay as far apart as the sequencer placed them, and none lands on an
   accumulate write: a TMMA ahead of a move presented its last write by the move's C-1.
   A TMMA behind a move starts no earlier than the move's C and presents its first
   accumulate write at its own S + 1 + L + R, long after the move's C + 1. Unchecked here.
8. **`DESC_DEPTH` ≥ 4.** A TMMA holds an entry for L-1 cycles and TMMAs are at least DIM
   apart, so at most ceil(L/DIM) = 1 coexists at the shipped constants. A `TMEMZ` holds its entry for r cycles and a
   `TMEMLD` for B - 1. A TMMA ahead of a move is consumed before the move is published, but
   `TMEMZ`s at r = `TENSOR_RD_LEAD` can commit on consecutive cycles (`comp_cnt_q` holds
   across a `TMEMZ` commit), so up to `TENSOR_RD_LEAD` moves can be queued together. At
   the shipped constants no mix exceeds 4, and the default 8 doubles that.
   Unchecked (`a_moves_bounded` assumes only that at most min(`DESC_DEPTH`, 4) moves are
   pending).
9. **Read alignment needs `TENSOR_RD_LEAD` = 3.** The port chain is three registers, fixed
   by the §4.3 lookahead, and `LEAD_D` does not depend on `TENSOR_RD_LEAD`. Unchecked by
   any elaboration guard.
10. **Freeze.** Checked by `p_frozen_holds` for the `acc_*`, `head_done_q` and parity
    outputs; the `ovw_*` hold rests on `tensor_seq`'s frozen descriptor outputs and is
    unchecked here.

## Why this shape

**The lookahead is the walk, not a prediction.** The §4.3 status has to be published
three cycles ahead, and only the orchestrator can do it: `tensor_mem` sees rows only as
they arrive. Here the walk is a pure function of P, so the unit runs it three cycles early
and takes the port drive off it through three registers. The status is therefore exact
from a run's first beat, which an inverted index or a one-step combinational projection
would not be at a run boundary. The lead pipe is `LEAD_D` = L-1 deep, three stages
shorter than an undelayed drive would need, to absorb those registers, so the absolute
read cycle does not move.

**Three is set by the consumer.** The scheduler evaluates the gate live in its SELECT
rank, and a `TMEMRD` selected there presents its row query three registered edges later
(SELECT → ACT → operand collect → the ALU's face cycle). The timing model's
`kTmemrdExecuteLookahead` is the same 3.

**Clamp-blind status.** A clamp-dropped row still holds its read slot in the parity map,
as in `accumulate_read_parity()`. `tensor_mem`'s arbiter is more permissive (a clamped beat
fires no read), so traffic that obeys the gate never sees `rd_stall` either way, and the
gate stays the predicate the spec and the sim reason about.

**All out-of-range handling lives in `tensor_mem`.** A folded beat is still presented:
its valid, its `last` and its completion pulse all fire on schedule, and only the write
disappears. Completion here is a cycle, never a count of writes, so a fully clamped tile
completes on time.

**Moves are driven on C.** C is where the data exists: the last burst return is on
`smem_rd_data_q` at S+B, the cycle `tensor_stage`'s `burst_data_valid_q` is high, and a
`TMEMZ` has no data at all. At r = 0
the drain first hears of a `TMEMZ` at P = C, the cycle it drives. `desc_done_q` is wired
through rather than re-registered so the drive lands on C; it is a flop output of
`tensor_seq`, so the port still sees registered forward data.

**Reset-backed lead pipe.** `pipe_delay` carries no reset, because its contents are
datapath. The lead pipe is control, and an X there would arm a phantom walk (rtl/CLAUDE.md
rule 5).
