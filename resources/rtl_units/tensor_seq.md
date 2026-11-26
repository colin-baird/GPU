# tensor_seq

Source: `rtl/core/tensor_seq.sv`. Spec: §4.6.1, §4.7.
Sim mirror: `TensorUnit` (`sim/src/timing/tensor_unit.cpp`): `compute_pipeline_earliest()`
(the two order countdowns), `compute_completion()` (the countdown load values) and the
`scheduled_` push in `evaluate()` (`tmma_go` / `move_go`).

## Contract

The unit decides when the op at `tensor_stage`'s admitted head starts, and drives the
activation beat run that feeds `tensor_array` once a TMMA has started. It holds no storage:
one beat counter, two order countdowns, a descriptor register, three short shift chains
(`tmma_take_sr_q`, `done_pipe_q`, `ld_lag_q`) and the run's slot delay line.

**Admitted-op view in** (`str_valid`, `str_cmd`, `str_slot`, `str_ready_next3`): REGISTERED
forward, show-ahead, except that for an op on `tensor_stage`'s same-cycle head bypass
`str_valid` is its admission cone (the data are still flops). `str_ready_next3` is the
start gate `TENSOR_RD_LEAD` cycles early. `str_queued` is `str_valid` without the bypass.

**`str_take`** (COMBINATIONAL backward): pops the admitted head, on the op's take cycle.

**`smem_owned_q`** (REGISTERED forward): the committed scratchpad grant. A `TMEMLD`'s
first burst read is presented on its take cycle with no ownership check of its own, so the
take is gated here.

**Read-out index out** (COMBINATIONAL forward): captured by `tensor_stage`'s index-capture
registers at the end of the cycle; data returns `TENSOR_RD_LEAD` cycles later.

**Array stream out**: `tensor_stage`'s activation read-port outputs wired straight through.
This unit is the only driver of that read port and drives it on beat cycles alone, so
`a_rd_valid_q` is already the beat valid, aligned to its data and frozen by the same wire.
`a_row_slot_q` (REGISTERED forward) is the run's pair slot register delayed
`TENSOR_RD_LEAD` cycles under the freeze enable, so each beat carries the slot of the
index that fetched it; `tensor_array` selects that slot's weight plane at its commit.

**Descriptor out** (REGISTERED forward, to `tensor_drain`): one pulse per started op, in
start order, at most one per cycle, plus the separate `desc_done_q` wire.

**`start_gap`** (COMBINATIONAL backward, to `tensor_stage`'s scratchpad request
condition): high on [take, S] of a TMMA or a queued `TMEMZ`; never for a `TMEMLD`,
whose take is its S (per class under Why this shape).

**Freeze**: every register is enabled by `!stall`; `str_take` and the read enables are
gated by it. The whole schedule runs in logical time, so a frozen cycle re-evaluates
identically and a run resumes mid-beat. Once started, a run completes unconditionally.

## Schedule

The start cycle S of the op at the head is the later of two bounds.

**(a) Pipeline order**, a function of the previous started op:

| Case | Bound | Counter |
|---|---|---|
| TMMA after TMMA | S ≥ prev_S + DIM (activation runs abut) | `cad_cnt_q` |
| move after TMMA, anything after a move | S ≥ prev_C | `comp_cnt_q` |

prev_C is the previous op's chain point (§4.6.1): a TMMA's completion,
S + `TENSOR_TMMA_LAT`; S + `TENSOR_MOVE_LAT` for a `TMEMZ`; S + `TENSOR_TMEMLD_BURST` for
a `TMEMLD`, whose scratchpad window is its whole burst. A move retires one cycle after its
chain point, when the drain presents its write.

**(b) The start gate**: a TMMA starts only once both operands are resident
(`str_ready_next3`). Moves read no staging slot and are not bound by it.

**Commit lead follows physical binding.** A start is committed at or before S:

| Op | Binds on its take | Commit | Take |
|---|---|---|---|
| TMMA | staging read port; activation beat 0 on the array at S + 1 | S - `TENSOR_RD_LEAD` | S (`tmma_take_sr_q`) |
| TMEMZ | nothing | max(head-visible, S - `TENSOR_RD_LEAD`) | commit |
| TMEMLD | scratchpad port; first burst read on the take cycle | S | S |

A `TMEMZ`'s residual lead r is `comp_cnt_q` on its commit cycle, at most `TENSOR_RD_LEAD`.
r is the whole lead when the op has waited at the head, smaller when it became the head
later than S - `TENSOR_RD_LEAD`, and 0 when it became the head at or after its order bound:
a `TMEMZ` accepted at A by an idle unit reaches the head at A+1, commits there with r = 0,
drives its row write at A+2 and has it presented at A+3. The clamp delays the commit, never S.

**Index and data.** An index driven at X is on the read port at X + `TENSOR_RD_LEAD`:

| Beat | Index cycle | Data = array beat |
|---|---|---|
| i = 0..DIM-1 | S + i + 1 - `TENSOR_RD_LEAD` | S + i + 1 |

The index run is DIM cycles from commit + 1. The next back-to-back commit falls on this
run's last index cycle, so runs abut.

**Descriptor cycle P = commit + 1:**

| Op | P | Chain point C |
|---|---|---|
| TMMA | S - (`TENSOR_RD_LEAD` - 1) | P + (`TENSOR_RD_LEAD` - 1) + `TENSOR_TMMA_LAT` |
| TMEMLD | S + 1 | P + `TENSOR_TMEMLD_BURST` - 1 |
| TMEMZ | S - r + 1 | P + r |

`desc_done_q` is high on a move's C. Arm cycle C - 1: r = 0 arms straight off the commit;
r ≥ 1 enters `done_pipe_q` at bit r-1 and reaches bit 0 r cycles later; a `TMEMLD` rides
`ld_lag_q`, `TENSOR_TMEMLD_BURST` - `TENSOR_MOVE_LAT` stages.

**A move between two TMMAs costs a bubble.** The first TMMA completes at C. A `TMEMLD`
behind it chains on `comp_cnt_q` and starts at C. The TMMA behind the `TMEMLD` chains on
the start gate, because its fill may not overlap the burst. With B = `TENSOR_TMEMLD_BURST`
and LEAD_IDX = max(`FILL_READS` - `TENSOR_RD_LEAD`, 0), the fill is decided at C + B, its
first read lands at C + B + 1, and the second TMMA starts at
C + B + 1 + LEAD_IDX + `TENSOR_RD_LEAD`. It completes
B + 1 + LEAD_IDX + `TENSOR_RD_LEAD` + `TENSOR_TMMA_LAT` - DIM cycles later than it would
back to back. The interleave test in `sim/tests/test_tensor_orchestrator.cpp` pins the
same gap in the timing model.

## Invariants

Named properties are in `rtl/formal/tensor_seq_sva.sv`.

1. **One commit per op.** The head advances only on the take, so `tmma_pend` blocks a
   second commit during a TMMA's lead. At the shipped geometry the countdowns already
   exclude it (`CAD_LOAD` is far above the lead); `tmma_pend` makes it hold for any DIM.
   `p_no_double_take` checks that no command word is taken twice in a row; a second TMMA
   commit inside the lead takes the op behind, which that property misses, but it breaks
   `p_a_row_in_order` and `p_desc_tracks_commit`. The TB and SVA run at DIM = 16 only, so
   the `tmma_pend` arm itself is unchecked.
2. **A TMMA takes exactly `TENSOR_RD_LEAD` after its commit.** Checked by
   `p_tmma_take_at_lead`, `p_tmma_take_is_due`.
3. **A `TMEMLD` takes only under the grant.** Checked by `p_tmemld_take_owns_port`.
4. **Run.** DIM beats in order from commit + 1, the slot stable, and a run only behind a
   satisfied gate. Checked by `p_a_row_in_order`, `p_a_run_unbroken`, `p_a_slot_stable`,
   `p_run_needs_gate`; the array-side slot by `p_row_slot_is_commit_slot` and
   `p_row_slot_constant_in_run`; the run's offset from the commit by `p_tmma_take_at_lead`
   and `p_tmma_take_is_due`, whose shadow counts from the run's first index.
5. **One descriptor per cycle, one completion per cycle.** At most one op commits per
   cycle. `desc_done_q` is a wire of its own because a `TMEMZ`'s descriptor rides its
   commit and its chain point comes r + 1 cycles later. Holding the descriptor back to C
   would collide with the descriptor of a TMMA behind it when r = 1. A TMMA's completion
   and a move's never coincide, because a move after a TMMA starts no earlier than the
   TMMA's C, and a TMMA after a move completes `TENSOR_TMMA_LAT` after its own start. The
   descriptor stream and the done stream are checked by `p_desc_tracks_commit`,
   `p_desc_payload`, `p_done_needs_move`; `p_done_deadline` cannot fail, because its age
   counter saturates at the bound it asserts. The TMMA/move non-coincidence
   is unchecked here (`tensor_drain`'s `p_done_no_merge` asserts it on the drain's input).
6. **Overlapping move arms are safe.** Two arms in one cycle would mean two equal chain
   points, and the schedule is strictly ordered. Only a `TMEMZ` injects into
   `done_pipe_q`: injection needs a nonzero `comp_cnt_q`, and a `TMEMLD` commits only at
   zero. Unchecked.
7. **The commit-to-take slack.** The head advances the cycle after a take, so an op's
   commit can never come less than one cycle after its predecessor's take. That is slack
   for every schedule except one residue: a `TMEMZ` that commits with r < `TENSOR_RD_LEAD`
   passes `TENSOR_RD_LEAD` - r cycles of it to a TMMA behind it whose operands are already
   resident. Unchecked.
8. **`start_gap` window.** High on [take, S], low from S+1, per class below. Unchecked here.
9. **Freeze.** Checked by `p_no_take_when_frozen`, `p_no_index_when_frozen`,
   `p_frozen_holds_desc`, `p_row_slot_frozen_holds`.

## Why this shape

**Commit lead by binding, not class.** A TMMA must have activation beat 0 on the array at
S + 1 through a `TENSOR_RD_LEAD`-deep read-out, so its first index is at
S + 1 - `TENSOR_RD_LEAD` and its commit one cycle earlier. A `TMEMZ` moves no data and claims no slot or
port; `tensor_stage`'s take for it is a queue pop, so it takes the same lead. A `TMEMLD`'s
first burst read is presented on the take cycle under the grant, so it cannot lead.

**`start_gap`.** `tensor_stage`'s admit head advances on `str_take`, so for a `TMEMZ` it
advances at the commit, up to `TENSOR_RD_LEAD` cycles before S, and its next-op view
already shows the op behind. The timing model keys the scratchpad request's `TMEMLD`
clause (`compute_needs_smem_request()`) on its start cursor instead, the index of the next
op by start order. Without the gap, a `TMEMLD` queued behind a blocked `TMEMZ` would
request and acquire the grant early, and since its start gate is the grant, start early.

- The window includes S. The model's start cursor is a committed count: an op pushed onto
  `scheduled_` during S is reported only from S+1, so on S the model still names the
  starting op.
- TMMA: the window is {S}, which is `tmma_take`. On that cycle `tensor_stage`'s `TMEMLD`
  clause reads its admit-queue head flop, which still holds the TMMA, so the term does not
  change the request.
- TMEMZ: the window is [X, S] for commit X = S - r. The commit term covers X, and
  `|done_pipe_q` covers [X+1, S]. The commit term reads `str_queued`, not `str_valid`. A
  `TMEMZ` taken through the head bypass needs no report, because on that cycle the op at
  the arrival head is the `TMEMZ` itself and the `TMEMLD` clause is already false. Keying
  on the queued flop keeps the request condition off `tensor_stage`'s live admit cone.
- TMEMLD: excluded. It takes at its own S, and on that cycle the model still names the
  `TMEMLD`, so the request must stay asserted: its burst drives the port then.
  Suppressing it would release ownership on the burst cycle. The `TMEMLD` arm delay rides
  its own `ld_lag_q`, so `done_pipe_q`, and with it `start_gap`, carries `TMEMZ` arms only.
- No `tick_en` term. `start_gap` is a level, as `tensor_stage`'s `smem_req` is. Its
  inputs all hold through a freeze, so it holds too. Gating it would drop it on frozen
  cycles and let the suppressed request reappear mid-freeze. That is harmless to state,
  since the grant register and `smem_acquire` are freeze-gated, but it is a real-time
  disagreement with the model, which recomputes the condition every evaluate.

**Counter-direct index legs.** `a_rd_row` is the beat counter, which idles at 0, beat 0's
value, so the first index needs no mux, and `a_rd_slot` is a register loaded at the commit.
The leg crosses a module boundary into `tensor_stage`'s capture registers, so it is kept to
a counter and a register.

**No descriptor buffering.** At most one op commits per cycle and the descriptor is
consumed as a stream, so one payload register carries it. No numeric timing field is
published: `tensor_drain` derives every TMMA offset from P and package constants, so that
arithmetic lives in one place. A `TMEMZ`'s C depends on its residual lead r, which is not
published, and a move's C falls at most a few cycles after P, so the drain cannot arm it
in time; `tensor_seq` arms it and sends it as `desc_done_q`.
