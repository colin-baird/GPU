# tensor_core_cluster

Source: `rtl/core/tensor_core_cluster.sv`. Spec: §2.2.1, §4.3, §4.6.1, §4.7, §5.7,
§6.6, §7.1. Sim mirror: the whole of `TensorUnit` (`sim/src/timing/tensor_unit.cpp`)
plus `FunctionalTensorMemory`'s architectural state.

## Contract

**Outer edges.** The cluster's ports are exactly `TensorUnit`'s boundary set:

| Edge | Reference |
|---|---|
| dispatch in (`disp_*`) | timing_discipline.md row 7 (opcoll -> unit pull) |
| FIFO occupancy out (`full_q`, `size_q`, `pushes_q`) | row 21(b), the §4.3 issue gate |
| scratchpad read port and ownership (`smem_*`) | row 21(a), spec §5.7 |
| completion out (`comp_*`) | row 22, the scoreboard decrement |
| drain-parity status out (`drain_parity_*`) | spec §4.3, the TMEMRD row-parity issue gate |
| TMEMRD port (`rd_*`) | spec §7.1 |
| TMEM zero sweep (`zero_start`, `zero_busy_q`) | spec §6.6 |
| `stall` in | row 16, the REGISTERED backward freeze, as a replica bank |

**Internal edges.** Every internal edge is a contract the two sub-units state at
their own ports; the node adds no logic to any of them. R = REGISTERED forward,
C = COMBINATIONAL backward, C-fwd = the one combinational forward edge (the
synchronous RAM address-port shape).

| From -> to | Signals | Dir |
|---|---|---|
| cmd_fe -> stage | `seq_valid_q`, `seq_cmd_q`, `inflight_full_q` | R |
| stage -> cmd_fe | `seq_take` | C |
| stage -> seq | `str_valid`, `str_queued`, `str_cmd`, `str_slot`, `str_ready_next3` | R |
| seq -> stage | `str_take`, `start_gap` | C |
| seq -> stage | `a_rd_en/slot/row` | C-fwd |
| stage -> seq | `a_rd_valid_q/data_q`, `smem_owned_q` | R |
| seq -> array | `a_row_valid_q/data_q`, `a_row_slot_q` | R |
| stage -> array | `w_plane_q`, the weight stores' flops | R |
| seq -> drain | `desc_valid_q`, `desc_op_q`, `desc_row_q`, `desc_hi_q`, `desc_done_q` | R |
| drain -> tensor_mem | `acc_valid_q`, `acc_row_q`, `acc_half_q`, `acc_last_q`, `ovw_valid_q`, `ovw_row_q` | R |
| array -> tensor_mem | `out_row_data_q`, sign-extended per lane to `acc_data_q` | R |
| node -> tensor_mem | `ovw_data`, the overwrite payload mux | R sources |
| drain -> cmd_fe | `head_done_q` | R |

The node's only logic is the overwrite payload mux. The array-exit
sign-extension from `TENSOR_ARRAY_PSUM_W` to INT32 lanes is wiring off the
array's output flops and is lossless (`tensor_pkg::TENSOR_ARRAY_PSUM_W`).

## Schedule

S is an op's start cycle, L = `tensor_pkg::TENSOR_ARRAY_LAT`,
B = `tensor_pkg::TENSOR_TMEMLD_BURST`.

**Array -> TMEM accumulate.** `tensor_mem`'s accumulate port takes its
row/half/last from `tensor_drain` and its payload from `tensor_array`; the two
producers exchange no signal, so the alignment rests on their schedules.

| Producer | Row i of a TMMA |
|---|---|
| `tensor_seq` activation run | `a_row_valid_q` during S + 1 + i |
| `tensor_array` (`out_row_valid_q` is `a_row_valid_q` delayed L) | `out_row_data_q` during S + 1 + i + L |
| `tensor_seq` descriptor | P = commit + 1 = S - (`TENSOR_RD_LEAD` - 1) |
| `tensor_drain` accumulate drive | P + 3 + i + L (three port registers) = S + 4 - `TENSOR_RD_LEAD` + i + L |

The two meet at S + 1 + i + L, at `TENSOR_RD_LEAD` = 3 only. The sequencer's side follows
the constant, but `tensor_drain`'s port chain is three registers and its lead
delay does not track it (`tensor_drain.sv` invariant 7; `tensor_drain.md`
invariant 9). The drain also needs L > `TENSOR_RD_LEAD` (`tensor_drain.md`
invariant 4, guarded at elaboration).

**Stage -> array weight commit.** `tensor_array` reads slot `a_row_slot_q`'s plane on
S + 1 + `TENSOR_ARRAY_IN_STAGE`, the cycle after row 0's beat; `tensor_stage` holds the
slot from its fill's decide cycle through S + DIM and the tile's last weight row is in the
store by then (`tensor_stage.md` invariant 3), so the plane is the tile on that cycle. Three
checks state that argument. The plane's content, row by row from the scratchpad return, is
`tensor_stage`'s (`p_plane_row_is_fill`, `p_plane_whole_at_commit` in
`rtl/formal/tensor_stage_sva.sv`). The cluster checker (`rtl/formal/tensor_core_cluster_sva.sv`)
adds that the slot's weight store has taken its fill's writes and none since, and that the slot
is held and unwritten from the take through the run's last beat (`p_plane_is_the_fill`,
`p_slot_held_through_run`), and that the slot on every beat is the one the staging buffer
presented for the op (`p_take_slot_is_fill_slot`, `p_slot_constant_in_run`).

**TMEMLD overwrite.**

| Cycle | Event |
|---|---|
| S .. S+B-1 | `tensor_seq` commits the TMEMLD at S (it cannot lead), `str_take` fires, and `tensor_stage`'s burst FSM reads B consecutive bank rows under the committed grant |
| S+1 .. S+B-1 | each earlier beat lands on `smem_rd_data_q` one cycle after its read and is captured into `burst_hold_q` |
| S+B | the last beat is on `smem_rd_data_q` and `burst_data_valid_q` is high; this is the TMEMLD's chain point C, so `desc_done_q` pulses and `tensor_drain` drives `ovw_valid_q` |
| S+B+1 | `tensor_mem` presents the write (spec §4.6.1 move completion) |

Beat k carries TMEM columns k*BANKS .. k*BANKS+BANKS-1, so the payload is the
held beats in ascending order with the live beat on top.

**Freeze replica map** (`stall` index, absolute in the cluster):

| Index | Consumer |
|---|---|
| `[DIM-1:0]` | `tensor_array`, one per dot-product unit; bit 0 also the array's input stage and valid pipe |
| `DIM` | `tensor_cmd_fe` |
| `DIM+1` .. `DIM+TS_STALL_REPL` | `tensor_stage`: one per tile store (weight and activation per pair slot) and one for control |
| next | `tensor_seq` |
| next | `tensor_drain` |
| last two | `tensor_mem`: accumulate half and move/read half |

## Invariants

1. For every row i of a TMMA, `acc_data_q` and the drain's row/half/last drive
   are presented on the same cycle, with no adapter register. Checked by
   `p_acc_pairs_array` / `p_acc_last_pairs_array` in the cluster checker, the
   cycle comparison and TMEM readback in `rtl/tb/lockstep/lockstep_tensor_cluster.cpp`
   and the TMEM image in `rtl/tb/replay/replay_tensor_cluster.cpp`.
2. For a TMEMLD, `ovw_valid_q` and `burst_data_valid_q` are high on the same
   cycle, so the composed row is that TMEMLD's burst. Checked by
   `p_tmemld_drive_meets_burst` / `p_burst_has_drive` and the TMEMLD
   readback in `lockstep_tensor_cluster.cpp`.
3. `burst_data_valid_q` is never high on a TMEMZ's drive cycle: moves start in
   order, so a TMEMZ behind a TMEMLD started at S1 starts no earlier than
   S1 + B and drives at S1 + B + 1 or later, after the burst's last return.
   Checked by `p_tmemz_drive_no_burst`.
4. Both alignments survive a freeze: the array holds `out_row_valid_q`, the
   drain holds `acc_valid_q` and `ovw_valid_q`, the burst FSM and
   `desc_done_q` are stall-enabled, and `tensor_mem` accepts only on
   `!stall`, so each pair is accepted exactly once. `smem_rd_data_q` holds
   because the scratchpad is exempt from the freeze but `smem_bank_array`
   updates it only on a read enable: `tensor_stage` gates `smem_rd_en` with
   its control replica, and the held grant keeps `SHLD` off the read port.
   Checked by the freeze matrix of `rtl/tb/tensor_core_cluster/` (a freeze on
   row 0's beat, on the commit cycle, across both, on a tile boundary and
   during the other slot's fill), the stall-storm scenarios of
   `lockstep_tensor_cluster.cpp` and the capture's stall stream re-injected in
   `replay_tensor_cluster.cpp`.
5. `TC_STALL_REPL` = DIM + 5 + `TS_STALL_REPL`, every replica carries the same
   bit, and no contract depends on the count. The count is checked by the
   elaboration guard `g_tc_stall_repl_guard`; that the replicas are equal is
   the driver's obligation, asserted in testbench builds by the cluster
   checker's `a_stall_uniform`.
6. `INFLIGHT_DEPTH` never limits admission. Unchecked; the sizing argument is
   below.
7. `tensor_array` finds row 0 with its own modulo-`DIM` beat counter (`cnt_q`)
   and commits the weight plane there. The counter is in phase with the
   sequencer's runs because `tensor_seq`, `tensor_stage` and `tensor_array`
   share one reset, none has a flush or abort input, and a committed run is
   always exactly `DIM` beats. The weight registers have no reset and are
   defined because the first beat after reset is a row 0. Broken, every later
   tile commits its weights on the wrong row. Checked from the sequencer's
   side by the cluster checker (`p_beat0_follows_take`, `p_phase_at_run_start`,
   `p_phase_in_run`, `p_no_stray_beat`, `p_commit_after_beat0`,
   `p_commit_only_then`) and at the array's own port by
   `rtl/formal/tensor_array_sva.sv` (`p_cnt_in_phase`, `p_reset_row0`), over
   the gap sweep (every idle gap 0 to DIM + 1) and reset scenarios of
   `rtl/tb/tensor_core_cluster/`.

## Why this shape

**The drain, not the array, addresses TMEM.** `tensor_array`'s
`out_row_valid_q`, `out_row_idx_q` and `out_row_last_q` restate what the drain
walk carries, and are left open. The spec assigns the row walk to the
orchestrator, the walk is what publishes the §4.3 drain-parity lookahead, and
it stays correct for a clamped row, where the beat is presented but the write
is dropped.

**`start_gap` is a cluster-level edge.** Each of `tensor_stage` and
`tensor_seq` is self-consistent alone, but composed they disagree:
`tensor_stage`'s admitted head advances at a TMEMZ's commit, up to
`TENSOR_RD_LEAD` cycles before that op starts, so without a correction a
TMEMLD behind a blocked move would request and acquire the read port early
and, since the committed grant is a TMEMLD's start gate, start early.
`start_gap` reports the window in which a taken op has not yet reached the
model's (one-cycle-trailing) start cursor; `tensor_stage` qualifies its TMEMLD
request term with its complement, restoring the model's start-cursor keying.

**`INFLIGHT_DEPTH` sizing.** `tensor_cmd_fe` holds every taken,
not-yet-completed op. That population is the ops in `tensor_stage`'s admit
queue (at most `ADMIT_DEPTH`), the `TMEMZ`s `tensor_seq` has taken during
their commit lead but not yet started, and the ops started and not
completed. A TMMA is in flight for [S, S + `TENSOR_TMMA_LAT`) and starts land
every DIM cycles, so that window holds `TENSOR_TMMA_LAT / DIM + 1` starts;
moves complete within B + 1 cycles of their start and do not add to the peak.
`inflight_full_q` gates admission in `tensor_stage`, so a depth that bound
would delay a fill the timing model runs early and shift cycle counts with no
interface violation to flag it; the depth is therefore `ADMIT_DEPTH` +
`TENSOR_TMMA_LAT / DIM + 1` + 4, a margin that also has to cover the
`TMEMZ`s in their lead (at most one take per cycle across a lead of at most
`TENSOR_RD_LEAD` cycles; unchecked).

**The freeze arrives as replicas.** The cluster holds the largest
concentration of frozen registers in the SM; one driver per consumer keeps
each replica's clock-enable fan-out within what a single flop drives, and the
array and the staging buffer split along their own datapath partitions.
