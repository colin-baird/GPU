# sm_top

The whole single-SM GPU as one node (`rtl/core/sm_top.sv`). It instantiates
`sm_outer_cluster`, the three dispatch shims (`lsu_dispatch`,
`tensor_dispatch`, `copy_dispatch`), `smem_front`, `copy_mem_smem_cluster`
and `tensor_core_cluster`. Its own logic is four folds, the freeze-gated
TMEMRD return rank, the §4.9.1 ready/drained registers and the stall-bank
index selection; everything else is a named connection.

## Contract

Internal edges, by direction (R = REGISTERED forward, C = COMBINATIONAL
backward, per `timing_discipline.md`; C-fwd = COMBINATIONAL forward; F = a
fold this node forms):

| Edge | Dir | Governs |
|------|-----|---------|
| `u_outer` `dp_*` to the three shims | R | §4.4/§4.5 broadcast; each shim self-selects |
| `tmrow_q`, `cps_valid_q` to the tensor / copy shim | R | §2.2 row, §2.7.1 marker; the shim's `pipe_delay` adds the operand-collect rank |
| `lch_valid` to `copy_dispatch` | R | §2.7.1 shape-file clear |
| shim outputs to the memory / tensor cluster | R | §5.1 operation, §4.6.1 command, §2.7.2 descriptor |
| `s_beat_*`, `s_meta_*` to `smem_front`; `s_entry_free_q` back | R | §5.1 AGU push and pre-walk gate |
| `smem_front` `fifo_push` / `fifo_entry` to the scratchpad; `sm_fifo_size_q` back | R | §5.7 SIMT queue |
| `wbr_*_q`, `sm_wb_*_q` to the §4.7 arbiter; `wbr_accept`, `swb_take` back | R / C | gather and scratchpad writeback clients |
| `tcomp_*` to the scoreboard | C | row 22 |
| `ccomp_*_q`, `eret_*_q`, `gxd_*_q` to the scoreboard | R | rows 26, 29, §5.2.1 x0 drop |
| `gdec_valid` | F | row 28 |
| occupancy pins (`ten_*`, `cp_*`, `st_fifo_*`, `sm_fifo_size_q`, `sm_completions_q`, `sm_store_path_quiescent_q`) | R | §4.3 gates, §5.7 SHLD gate, §4.9 |
| `par_conflict` | F | §4.3/§7.1 TMEMRD gate |
| `tm_req` / `tm_req_row` to `tensor_mem` | C-fwd | the ALU's EX0 query |
| `rd_data_q` through the return rank to `tm_row` | R | the ALU's EX3 writeback mux |
| streamer `smem_rd_en` / `smem_rd_addr` | C-fwd | §5.7, row 21(a) |
| streamer `sm_strm_rd_data_q`, `smem_owned_q`, `sm_strm_port_busy_q` | R | §5.7, row 21(a) |
| streamer `smem_acquire` | C | the tie the streamer wins |

## Schedule

- TMEMRD: `tensor_mem` presents a row two freeze-gated cycles after its
  grant at the ALU's EX0; the return rank adds one, so the row stands at EX3.
- Grid barrier: `gbar_ready_q` and `gbar_drained_q` are registered once on
  the way out. Standalone, `SmTopHarness` plays `gbar_sync_node` at
  `num_sms == 1`, rank for rank, so `gbar_release` follows `gbar_ready_q`
  by the node's two ranks.
- `gbar_release` drives the scheduler's plane clear and the L1 `flash_inv`
  with no rank between them here (§4.9.1: the clear and the invalidate are
  one event). The L1 invalidates on the grant edge; the scheduler clears on
  that edge only if it is a `run` cycle, and otherwise holds the grant in
  `gbar_rel_pend_q` and clears on its first `run` cycle, so no released warp
  issues before the invalidate.

## Invariants

1. **Cross-package geometry agrees.** Warp width and count, destination
   width, lane geometry, the scratchpad queue depth, the TMEM row (one GPRF
   row at a 12-bit index) and the streamer port geometry are pinned across
   member packages. Checked: the elaboration guards in `sm_top.sv`.
2. **The stall bank covers the whole map or is one flop.** The map is the
   packed struct `dispatch_pkg::wb_stall_bank_t`, one named field per
   consumer: `issue_cluster`'s five scalars at bits 0..4 and its ALU skid
   slice, `sm_outer_cluster`'s three at 5..7 and the multiply and SFU skid
   slices, `sm_top`'s five at 8..12; the tensor slice follows the struct,
   from `dispatch_pkg::WB_STALL_W`. Each level reads the bank through a
   `stall_bank` view of that type. Checked: the `STALL_REPL` guards in all
   three and `tensor_core_cluster`'s `TC_STALL_REPL` guard.
3. **Each consumer reads its replica(s) directly.** A re-registered copy
   would lag two cycles and break the depth each unit's skid rank is sized
   for. Unchecked.
4. **The freeze reaches exactly** `u_tensor`, the copy engine's
   `cp_stall` and the TMEMRD return rank here. The three shims take the
   stall as a dedup gate: `!wb_stall_q` marks the one cycle of a held
   presentation on which the push fires (each shim's header); the tensor and
   copy shims also enable their sideband `pipe_delay` on it. `lsu_cluster`,
   `smem_unit` and `smem_front` take none. Unchecked by a dedicated
   property; the end-to-end gates exercise it.
5. **The TMEMRD return rank is freeze-gated.** Both endpoints live in
   freeze-gated time (`tensor_mem` advances under `!stall`; the ALU's EX pipe
   freezes on the same bank), so a free-running rank would pass a frozen
   EX3 capture its successor's row. Unchecked.
6. **Every gather entry releases exactly once on a scoreboard arm.** Either
   its granted presentation (`gdec_valid = gwb_valid_q && gwb_accept`, the
   gather file's `wbr_valid_q` and the arbiter's `wbr_accept`) or
   its §5.2.1 x0 drop (`gxd_*_q`). Unchecked by a dedicated property; a
   missing arm leaves a warp at its §4.3 cap.
7. **One statement of the drain predicate.** `gbar_drained` is §6.5's
   predicate minus warp inactivity, built from the same internal wires the
   status ports export. Both `gbar_ready_q` and `gbar_drained_q` register
   it. Unchecked.

## Why this shape

- **The stall is a registered replica bank.** A registered stall can be
  register-duplicated and a combinational cone cannot; one replica per
  consumer keeps each clock-enable fan-out small. The lag is covered inside
  each fixed unit by a skid rank behind its result rank, selected under the
  unit's own `WB_SKID_REPL`-wide skid slice of the bank. `STALL_REPL == 1` is the other legal shape: one flop
  on a dedicated high-fan-out network; each level's `stall_bank` view
  replicates replica 0 into every field and the tensor slice becomes a
  fan-out of replica 0, so the map is written once. `wb_arbiter` keeps the stall equation as a named
  node in both shapes so a physical assignment can target it.
- **The freeze is deliberately uneven.** `lsu_cluster` has no freeze port:
  its producer spaces presentations (§4.3's LDST countdown), and a freeze
  would drop queue entries mid-walk. `smem_unit` is §4.7-exempt: its
  writeback is a loser-holds client of the same arbiter, so freezing it
  would deadlock the stall it takes part in. `smem_front` needs no gate:
  its input is the AGU's push face, which `lsu_dispatch` has already
  deduplicated. Making the fan-out uniform in either direction is a bug.
- **The return rank sits on the data side.** The request side is
  arbitrated by §7.1's drain-parity gate; delaying the grant would shift
  the read against the published parity and void the no-collision
  guarantee, while delaying the data leaves the arbitration as the gate
  assumes. An isolated read would survive the gap on `rd_data_q`'s hold,
  but two grants one cycle apart would overwrite the older row before its
  EX3 capture.
- **The parity fold.** `tensor_drain` publishes its three-ahead drain read
  as a valid and a parity bit (three because the scheduler evaluates the
  gate in its SELECT rank and the admitted TMEMRD presents its row query
  three edges later). `warp_scheduler` indexes a two-bit vector by the
  candidate's row parity, so the fold decodes one bit into a one-hot pair;
  both bits are zero while nothing is published, which opens the gate.
- **The gather release needs a second face.** `lsu_gather_file` has no
  release pin: the arbiter's grant is the event, so `gdec_valid` is the
  presentation ANDed with its grant. A global load to `x0` with a live lane
  claims a buffer, runs in full and is released without presenting, so the
  conjunction never sees it; `gxd_*_q` carries that release, wires the whole
  way. It is outside the freeze (neither `lsu_cluster` nor `scoreboard`
  takes the stall) and fires on frozen cycles. So can the grant:
  `wb_arbiter` never freezes and grants a presenting gather file on every
  cycle (`wbr_accept = wbr_valid_q`).
- **`gbar_drained_q` is exported beside `gbar_ready_q`.** §4.9.1 releases
  when every SM is ready or retired, and retired means §6.5 DONE, which
  includes the drain. `all_inactive` rises at the ECALL's dispatch, before
  the last store reaches memory, so the sync node ANDs `gbar_drained_q` into
  its retired arm. `all_inactive` is not a term of the ready condition: a
  parked warp is resident.
- **`gbar_ready_q` falls only on release.** With every warp parked the SM
  issues nothing, so no drain term returns to busy; the one fall is
  `warp_scheduler`'s `gbar_all_arrived_q` low the cycle after it takes a
  grant (`gbar_rel_take`), which re-arms the node. The ready register is not
  freeze-gated so that low keeps its one-cycle width. Gating would not hold
  the drain terms either: the LSU, the scratchpad and the scoreboard's
  counters are outside the freeze and move on frozen cycles.
