# smem_unit

`rtl/core/smem_unit.sv`, the SM-facing shared-memory scratchpad (spec §5.7). Sim
mirror: `SharedMemoryUnit` (`sim/include/gpu_sim/timing/shared_memory_unit.h`,
`sim/src/timing/shared_memory_unit.cpp`) with the `shared_mem_fifo_` it pops from;
`timing_discipline.md` rows 20, 21(a) and 25. The spec fixes the occupancy; the sim
fixes where each observable edge lands inside it, and this unit follows the sim.

## Contract

Port groups and their REGISTERED / COMBINATIONAL classes are in the source header.
- **Writeback** is loser-holds: a SHLD with `dest != 0` holds `wb_valid_q`, and the
  occupancy, until `wb_take`, which is legal on any cycle including a stalled one.
- **Ownership** (spec §5.7: absolute priority to the streamer and the engine). Both
  handshakes live on the requester's side; this unit holds no grant register. It
  exposes a committed port-busy predicate and consumes the requester's committed
  grant ORed with its COMBINATIONAL acquire wire:
  - a head SHLD does not pop while `strm_owned_q || strm_acquire`;
  - a head SHST does not pop while `eng_owned_q || eng_acquire`;
  - `strm_port_busy_q` = an in-flight load, including a drained result still held for the arbiter;
  - `eng_wr_port_busy_q` = an in-flight store.

  The acquire wire closes a one-cycle race: on the cycle a requester sees the port
  free and stages its grant, the committed grant still reads false, and without
  the wire the unit could pop into the same port. The FIFO is in order with no
  bypass, so a blocked head holds back everything behind it.
- **Copy-engine write edge.** With `ENG_WRITE_CLIENT = 1` the engine's records enter
  the write network through a 2:1 mux ahead of its input register and land two
  cycles after presentation, like a SIMT record. Its rows are conflict-free by
  §2.7.2 descriptor legality, which is not the XOR/force family, so it places each
  word at the slot of its destination bank and drives identity controls.
- **Completions.** `completions_q` counts completed SIMT shared-memory operations at
  the three sites `SharedMemoryUnit::completions_total_` counts: a taken SHLD
  writeback, an x0-destined SHLD's drop, a finished SHST. It wraps; §4.3's SHLD
  reserved-writeback gate compares its own issued total against it modularly. The
  width is one bit above the FIFO occupancy width, and the in-flight population
  (the queue plus one access) stays inside it.
- **Store-path quiescence** (spec §5.7 Synchronization). Any queued entry counts,
  because the in-order queue can hide a store behind a blocked load head.
- **Input contracts, unchecked** (listed in the source header). A zero
  `active_mask` agrees on every detector fold, so it runs as an ordinary fast access
  that captures and writes no lane; the sim asserts against a zero mask.

## Schedule

**Admission.** An entry pushed at cycle p is head-visible at p+1 (fifo_mlab's
registered head). p+1 is also the ARM cycle: the verdict is combined from the
registered detector folds and written into the entry's sidecar slot, setting its
ready bit. The pop gates on that bit, so the entry pops at p+2 at the earliest.
`SharedMemoryUnit` admits at the same p+2. Everything below is relative to the pop.

**Service counts** (W = the access's distinct-word count, `PHASES = LANES / BANKS`):

| access     | n          | what sets it                                  |
|------------|------------|-----------------------------------------------|
| fast store | PHASES     | one bank presentation per phase               |
| fast load  | PHASES + 1 | the phases, then the read network's cut       |
| slow store | 2W + 2     | W two-cycle elections, then two delivery ranks |
| slow load  | 2W + 3     | the same, plus the read network's cut         |

The spec charges `shared_mem_bram_latency_cycles + n`. A latency of 1 is
structural: the capture stage is that cycle.

**Timeline**, pop at t (a store's "bank access" is its record presentation):

- **t** — pop fires: head valid, its sidecar slot ready, `!busy_q`, grant gate
  passes. `residual_q <= active_mask`. `busy_q` is still low during t.
- **Fast access** — phase p's bank access in t+1+p (`pop_phase_q[p]`); the last is t+PHASES.
- **Slow access** — election k's E1 (gather; registers `lw_word_q`) in t+2k-1, E2
  (serve; residual update) in t+2k; delivery rank 1 in t+2k+1, rank 2 (the bank
  access) in t+2k+2. The last E2 is t+2W, the last rank 2 t+2W+2.
- **Capture** — one cycle behind each bank access (t+2+p fast, t+2k+3 slow). A store
  is done there: its last cycle is t+n+1. A load's routed word leaves the read
  network one cycle later (`cap2_*_q`), where the result slots are written; its
  last cycle is also t+n+1, with its larger n.
- **t+n+1** — `busy_q` clears for a SHST or x0 SHLD; for a writing SHLD
  `wb_valid_q` sets and `busy_q` holds until `wb_take`, and the successor pops the
  cycle after the take.
- **t+n+2** — `wb_valid_q` first reads high, as `current_has_result()` does in the
  sim (pop staged at t, countdown armed at 1 + n from t+1, zero and result-buffer
  fill in the evaluate at t+1+n); also the earliest pop of a SHST's or x0 SHLD's
  successor.

**Write landing.** A presented record reaches the bank ports `WNET_LAT` = 2 cycles
later, after a fast store's occupancy ends. `wr_pipe_q` shadows that flight for
quiescence, pulsing on every presenting cycle.

## Invariants

1. **No stall port; every register ticks every cycle** (spec §4.7 exemption).
   Structural: no stall input, and `fifo_mlab` is tied `stall = 1'b0`.
2. **One access in flight:** `fifo_pop` requires `!busy_q`. Checked: `tb_smem_unit`.
3. **Low phase first.** A cross-phase duplicate store's surviving datum is the
   higher phase's, which lands last; within a phase the write network's merge picks
   the highest lane (`butterfly_net` merges prefer HI, stages low bit first).
   Reordering or overlapping phase landings would change the architectural result.
   Unchecked: `tb_smem_unit`'s cross-phase duplicate case is a slow store, which the
   winner tree decides, not the phase order.
4. **Mirror pointers track the queue.** The queue is strictly in order and a pop
   never moves its write side, so the k-th push and the k-th pop name the same
   sidecar slot; a push targets an occupied slot only at size == FIFO_D, where it is
   illegal. FIFO_D must be a power of two: `g_depth_guard`. The tracking is checked
   for two slots by `tb_smem_unit` "back-to-back pushes each pop with their own verdict".
5. **The detector rank cannot be overwritten before its combine.** `sc_arm_q` is
   `fifo_push` delayed one cycle; push A writes `det_part_q` at t, A is combined on
   t+1, and a push B on t+1 writes at the t+1 edge, after A's slot write is
   sampled. Unchecked.
6. **A ready bit's set and clear never name one slot:** a pop needs a ready slot,
   and the slot being armed is not ready. Unchecked.
7. **The sequencer cannot alias two accesses:** one pop per occupancy, which exceeds
   PHASES; a slow access's pulses are masked by the pop-registered fast bits. Unchecked.
8. **Bank port muxes need no arbiter.** The streamer acquires only when
   `!strm_port_busy_q` and a load pops only outside the streamer's grant, so a
   streamer read and a SHLD service cycle never coexist; the write side is
   symmetric. A SHST during a stream touches only the write ports, so the
   streamer's frozen fill can rely on `rd_data_q` holding. Unchecked (input
   contracts).
9. **Successors never overtake a landing.** A store's last record is on the bank
   write ports in t+n+2; the earliest successor pop is t+n+2 and its first bank
   access is t+n+3. `g_wnet_guard` pins `WNET_LAT == 2`; the ordering is unchecked.
10. **`completions_q` and `busy_q` agree.** `completions_q` increments, and `busy_q`
    clears, on exactly `(drain_done && !wb_expected) || (wb_valid_q && wb_take)`; the
    arms are exclusive: a take is strictly later than its own access's drain. Unchecked.
11. **Result clear is safe one cycle late.** The clear fires on `just_popped_q`
    (t+1); the earliest capture write is t+3 (a fast load's cap2 rank), and the
    previous result left through `wb_data_q` at its take, before this pop. Unchecked.
12. **Quiescence needs no sidecar term:** an unarmed entry is already head-valid.
    Unchecked.

## Why this shape

- **No stall port.** The scratchpad's read pipeline is independent of the GPRF write
  port, so a stall caused by the gather buffer preempting another unit must not
  freeze the drain, the FIFO pops, or the x0-drop accounting. A stall gate here
  would lose entries silently: the sim's FIFO commit is ungated, so a stall-gated
  consumer would withdraw its own update while the staged pop still applied.
  Freeze safety is the producers' obligation on all three input edges.
- **Fast and slow on one datapath.** An access is fast when its lane-to-bank mapping
  is in the per-bit XOR/force family the butterflies realize and each phase's lanes
  share one bank row (the read side drives one row per cycle); a store is also fast
  when its mapping is all-XOR, since each record carries its own row. A slow access
  runs the same datapath serially: one distinct word per election, the read
  network in duplicate (force) mode so every same-word lane captures it, the write
  network all-XOR with value `winner ^ bank` so the winner's record reaches the
  elected bank. That is exact at position width because
  `((w & (BANKS-1)) ^ bank) == ((w ^ bank) & (BANKS-1))`.
- **The detector folds end at a rank.** Its 32-lane reductions run in the push cycle
  and land in `det_part_q` beside the detector, not in the wide queue ring; the
  few gates that combine them into a verdict run on the arm cycle. The verdict then
  waits in the sidecar, so the detector never sits in the bank-access path. The row
  folds travel raw (one bit per high-word bit per phase) because the 32-lane
  reduction is the expense and the collapsing OR is a couple of gate levels.
- **Sidecar as a packed vector.** A variable-index write to an unpacked array is the
  RAM-inference pattern; the sidecar must be flops with a FIFO_D:1 read mux.
- **Every term on a bank enable or network input is a flop**, or the per-lane range
  OR (`lane_oob`) over `pend_word_q`. Fast issue reads `pend_fast_*_q`, the phase
  one-hot, `pend_ctrl_q` and `residual_q`; slow issue reads delivery rank 2. Neither
  election half, nor anything folded on one, reaches a bank in its own cycle: rank 1
  registers the election, rank 2 the winner tree and the last-step verdict that read it.
- **Elections take two cycles.** The drain cell's gather (priority select plus a
  30-bit AND-OR) and serve (32 equality compares feeding the residual update)
  cannot share a period, so the leader word is registered between them; the next
  E1 reads the updated residual, so elections do not overlap.
- **The store winner is a lane index.** A slow election is phase-agnostic: lanes
  sharing a word may straddle the phase boundary and all retire in one election,
  as in the sim's word-serial model. The winner tree spans all LANES lanes and its
  index is LANE_W wide; narrowing it to SEL_W would fold lanes 16..31 onto 0..15.
  The tree is a log-depth fold preferring its high child, run off rank 1's
  registered serve mask. Only the winner's record is valid on the slow path:
  all-XOR is a permutation, so otherwise every served lane would write some bank,
  and a per-bank narrowing term on the write enable would have to be delayed to
  match the network pipeline.
- **Two networks, one direction each.** Payloads differ in width (32-bit words out,
  42-bit records in) and merge semantics (the write side collapses duplicates and
  picks a winner, the read side duplicates one word onto many lanes). Each is
  BANKS positions wide, one phase of lanes; the write network has an AND-OR
  phase select ahead of its input register. Controls travel with the payload, so
  back-to-back records land each routed by its own controls: the presentation cycle
  stays the service cycle, consecutive phases may use different rows, and the read
  side steers each captured step by its own bank.
- **Network cuts.** The write network has an input register and a cut after stage 2:
  the input segment carries only the phase mux and the engine select (it reads the
  wide `pend_word_q` / `pend_st_q`), the middle stages 0-2, the last stage 3 and the
  fan-out to the bank columns. The read network's front segment starts at the bank
  output registers with no input logic, so it has no input register and one cut
  after stage 1, on the side ending at the result-slot enables. The cut adds an
  alignment rank (`cap2_*_q`) behind the capture stage and the +1 on every load.
  The positions are timing-driven; the schedule constants derive from
  `WNET_*` / `RNET_*`, and moving a cut needs a fit.
- **Range.** An out-of-range SIMT lane still counts toward routability and the
  distinct-word count, but its bank access is suppressed: a load lane reads 0, a
  store record's valid bit is cleared. The streamer and engine addresses are
  `ADDR_W` wide, exactly the scratchpad, so they need no check.
- **Empty phases still cost a cycle.** A fast access spends every phase's service
  cycle even if no active lane occupies it (a row-0 read with no capture strobe, or
  a store cycle with no valid record), so the occupancy stays PHASES.
- **Result slots clear per access** so an inactive lane reads zero, as the
  functional model writes; inactive lanes never enter the residual and are never
  captured. The clear is timed off `just_popped_q`, keeping the pop cone's fan-in
  off the result bank's enable.
