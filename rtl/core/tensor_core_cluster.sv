// tensor_core_cluster — the tensor cluster hierarchy node (spec §4.6.1, §7.1,
// §4.3, §5.7): the four orchestrator sub-units wired to the systolic array and
// the Tensor Memory as one synthesizable block, with the SM-facing edges as
// its ports.
//
// This is a REAL design module, not a testbench top. It replaces the
// hand-driven array+TMEM harness that stood in for the orchestrator: the glue
// that harness's C++ side supplied — the absolute accumulate row, the column
// half, the §4.3 drain-parity lookahead — is now generated inside, by
// tensor_drain from tensor_seq's descriptor stream.
//
// Sim mirror: the whole of TensorUnit (sim/src/timing/tensor_unit.cpp) plus
// FunctionalTensorMemory's architectural state. The cluster's outer edges are
// exactly TensorUnit's boundary set:
//
//   dispatch in            timing_discipline.md row 7  (opcoll -> unit pull)
//   FIFO occupancy out     timing_discipline.md row 21(b) (§4.3 issue gate)
//   SMEM port + ownership  timing_discipline.md row 21(a) (spec §5.7)
//   completion out         timing_discipline.md row 22  (scoreboard decrement)
//   drain-parity status    spec §4.3 (TMEMRD row-parity issue gate)
//   TMEMRD port            spec §7.1
//   TMEM zero sweep        spec §6.6 (CTRL.RESET / kernel-launch hook)
//   stall in               timing_discipline.md row 16 (global freeze,
//                          REGISTERED backward; a replica bank, see FREEZE)
//
// ---------------------------------------------------------------------
// THE WIRING TABLE
//
// Every edge below is a contract stated in one of the two units' headers; the
// node adds no logic to any of them except the one overwrite-data mux called
// out at the end (the array-exit sign-extension beside it is wiring, not
// logic). Direction R = REGISTERED forward, C = COMBINATIONAL backward
// (plus the one deliberate combinational-forward exception, marked C-fwd).
//
//   from -> to                signals                          dir  contract
//   ------------------------  -------------------------------  ---  ---------
//   cmd_fe -> stage           seq_valid_q, seq_cmd_q,          R    cmd_fe
//                             inflight_full_q                       "Two cursors,
//                                                                    two heads";
//                                                                   stage
//                                                                   "THE ADMIT
//                                                                    VIEW"
//   stage  -> cmd_fe          seq_take                         C    cmd_fe
//                                                                   "seq_take
//                                                                    while
//                                                                    !seq_valid_q
//                                                                    ... ILLEGAL"
//   stage  -> seq             str_valid, str_cmd, str_w_slot,  R    seq "Admitted-
//                             str_a_slot, str_ready_next3           op view in";
//                                                                   stage "THE
//                                                                   ADMIT VIEW"
//   seq    -> stage           str_take                         C    stage "Backward
//                                                                   control in ...
//                                                                   Illegal while
//                                                                   !str_valid"
//   seq    -> stage           start_gap                        C    seq "THE START-
//                                                                   CURSOR GAP";
//                                                                   stage "THE START
//                                                                   CURSOR, AND WHY
//                                                                   THE TMEMLD TERM
//                                                                   IS QUALIFIED"
//                                                                   (see the note
//                                                                    below)
//   seq    -> stage           w_rd_en/slot/row,                C-fwd stage "THE READ-
//                             a_rd_en/slot/row                       OUT IS THREE
//                                                                    STAGES, AND THE
//                                                                    INDEX PORT
//                                                                    REGISTERS ON
//                                                                    ARRIVAL" (the
//                                                                    synchronous RAM
//                                                                    address-port
//                                                                    shape; seq "THE
//                                                                    BEAT RUNS")
//   stage  -> seq             w_rd_valid_q/data_q,             R    stage, same
//                             a_rd_valid_q/data_q                   section
//   stage  -> seq             smem_owned_q                     R    seq "Scratchpad
//                                                                   ownership status
//                                                                   in" (gates the
//                                                                   TMEMLD take)
//   seq    -> array           w_row_valid_q/data_q,            R    array "Boundary
//                             a_row_valid_q/data_q                  contract"; seq
//                                                                   "THE BEAT RUNS"
//   seq    -> drain           desc_valid_q, desc_op_q,         R    seq "THE
//                             desc_row_q, desc_hi_q,                DESCRIPTOR
//                             desc_done_q                           HANDOFF"; drain
//                                                                   "THE DRAIN
//                                                                    SCHEDULE"
//   drain  -> tensor_mem      acc_valid_q, acc_row_q,          R    drain "Accumulate
//                             acc_half_q, acc_last_q                drive out";
//                                                                   tensor_mem "Port
//                                                                    contract"
//   array  -> tensor_mem      out_row_data_q -> acc_data_q     R    tensor_mem
//                             (sign-extended per lane, below)
//                                                                   "Accumulate
//                                                                    stream in ...
//                                                                    with the
//                                                                    absolute
//                                                                    effective row
//                                                                    ... supplied by
//                                                                    the orchestrator"
//                                                                   (alignment proved
//                                                                    below)
//   drain  -> tensor_mem      ovw_valid_q, ovw_row_q           R    drain "Overwrite
//                                                                   drive out"
//   node   -> tensor_mem      ovw_data (the mux below)         R    drain "ovw_zero_q
//                                                                   selects the
//                                                                   payload the
//                                                                   CLUSTER presents"
//   drain  -> cmd_fe          head_done_q                      R    cmd_fe "Completion
//                                                                   event in ...
//                                                                   Illegal while
//                                                                   !head_valid_q"
//
// ---------------------------------------------------------------------
// ARRAY -> TMEM: WHY THE DATA AND ITS ADDRESSING LAND ON THE SAME CYCLE
//
// tensor_mem's accumulate port takes its row/half/last from tensor_drain and
// its 512-bit payload from tensor_array. The two producers never exchange a
// signal, so the alignment has to be argued from their schedules — and it is
// exact, not approximate.
//
// Write S for a TMMA's weight-stream start and L = TENSOR_ARRAY_LAT.
//
//   - tensor_seq drives the activation run over [S+1, S+DIM] ("THE BEAT RUNS"
//     table), so activation row i is on a_row_valid_q during S + 1 + i.
//   - tensor_array's out_row_valid_q is a_row_valid_q delayed exactly LAT
//     cycles (its vld_pipe_q), so output row i — and out_row_data_q with it —
//     is presented during S + 1 + i + L.
//   - tensor_seq publishes the TMMA's descriptor at P = commit + 1 =
//     S - (TENSOR_RD_LEAD - 1) = S - 2, and tensor_drain's schedule puts row
//     i's accumulate drive at P + TENSOR_RD_LEAD + i + L = S + 1 + i + L
//     ("THE DRAIN SCHEDULE" table).
//
// The identity is INVARIANT IN THE READ-OUT DEPTH, which is why deepening
// tensor_stage's read-out changed neither the wiring here nor tensor_array:
// TENSOR_RD_LEAD enters once with a minus (the descriptor moves earlier
// relative to S) and once with a plus (the drain's lead pipe grows to match),
// and the array's own schedule is stated against S, not against the index.
//
// Same cycle, for every i, with no adapter register. This is the same identity
// the retired harness satisfied by having its C++ side compute the row from
// the array's own out_row_idx_q; the node instead takes it from the drain
// walk, which is what publishes the §4.3 lookahead. The array's out_row_idx_q
// and out_row_last_q are therefore redundant here and are left unconnected —
// two independent derivations of one quantity, of which the drain's is the one
// the spec assigns the orchestrator.
//
// Under a freeze both sides HOLD: tensor_array holds out_row_valid_q and
// tensor_drain holds acc_valid_q, and tensor_mem's acceptance predicate is
// acc_valid_q && !stall, so the pair is accepted exactly once (tensor_mem's
// "Port contract" states this expectation of both producers).
//
// ---------------------------------------------------------------------
// THE START-CURSOR GAP, AND WHY IT IS A CLUSTER-LEVEL EDGE
//
// `start_gap` is the one cross-unit wire that exists only because these two
// units are composed. Each is self-consistent alone: tensor_stage's SMEM
// request condition keys on "the next op to start", and its admitted head is
// the best view of that it has; tensor_seq's commit lead is a property of the
// read-out depth. Composed, they disagree — the head advances at a TMEMZ's
// COMMIT, up to TENSOR_RD_LEAD cycles before the schedule starts anything, so
// a TMEMLD behind a blocked move had its grant requested and acquired early
// and, since the committed grant is a TMEMLD's own start gate, started early.
//
// The wire carries the sequencer's report of that window — an op taken whose
// start the model's (committed, hence one-cycle-trailing) start cursor has not
// yet reported — and tensor_stage qualifies its TMEMLD request term with its
// complement, which restores the model's start-cursor keying exactly. Both
// headers carry the per-class derivation; this node is where the two meet.
//
// ---------------------------------------------------------------------
// THE OVERWRITE-DATA MUX (the node's only logic)
//
// tensor_mem's overwrite port needs a full TMEM row; tensor_drain supplies only
// the addressing and a payload SELECTOR, because the two payload sources sit on
// opposite sides of it. The node closes that:
//
//   TMEMZ   -> the all-zero row (ovw_zero_q).
//   TMEMLD  -> the assembled burst: tensor_stage's held earlier beats
//              (burst_hold_q) below the beat the streamer has live on its
//              return bus this cycle (smem_rd_data_q, qualified by
//              burst_data_valid_q).
//
// ALIGNMENT. Write S for the TMEMLD's start cycle and B for its burst length
// (spec §2.2.1: one TMEM row is B = TMEM_FULL_ROW_BITS / (BANKS*32) bank rows,
// 2 at the default geometry):
//
//   S..S+B-1  tensor_seq commits the TMEMLD at S (it "commits AT its S and
//             cannot lead at all" — COMMIT LEAD FOLLOWS PHYSICAL BINDING), so
//             str_take fires there and tensor_stage's burst FSM drives
//             smem_rd_en / smem_rd_addr with the burst's B consecutive bank
//             rows under the committed grant.
//   S+1..S+B-1 each EARLIER beat's row reaches smem_rd_data_q one cycle after
//             its own read (the registered RAM read that tensor_stage's "THE
//             SMEM READ PIPELINE" section pins) and is captured into
//             tensor_stage's assembly register, burst_hold_q.
//   S+B       the LAST beat's row is on smem_rd_data_q and
//             burst_data_valid_q — a register loaded from that beat's read —
//             is high, so the whole TMEM row exists this cycle: the held beats
//             plus the live one. It is also C, the sequencer's chain point for
//             a TMEMLD, so tensor_seq's desc_done_q pulses and tensor_drain
//             wires ovw_valid_q straight off it.
//   S+B+1     tensor_mem presents the write, one cycle after the drive (its
//             depth-1 overwrite port) — spec §4.6.1's move completion.
//
// So ovw_valid_q and burst_data_valid_q are high on the SAME cycle, and the
// row the mux composes then IS this TMEMLD's burst. The coincidence survives
// the freeze because both are gated by the same tick_en: the burst FSM is
// !stall-gated in tensor_stage, desc_done_q is a !stall-enabled register in
// tensor_seq, and smem_rd_data_q holds across a freeze because the banks take
// the same global wire.
//
// burst_data_valid_q cannot be high on a TMEMZ's drive cycle either, so the
// two selector terms never contend: moves are strictly ordered (§4.6.1), so a
// TMEMZ behind a TMEMLD started at S1 starts no earlier than C1 = S1+B and
// drives at S2+1 >= S1+B+1, a cycle after the burst's last return.
//
// ---------------------------------------------------------------------
// FREEZE. `stall` is the REGISTERED backward global writeback-stall — the
// arbiter's registered stall, high on the frozen cycle itself (spec §4.7,
// timing_discipline.md row 16). It arrives as TC_STALL_REPL identical
// replicas, every one carrying the same bit on every cycle: the cluster holds
// the largest concentration of frozen registers in the SM, and one driver per
// consumer keeps every replica's clock-enable fan-out inside the size class
// the fabric routes from a single flop. The map:
//
//   [DIM-1:0]   tensor_array, one replica per PE ROW — the grid alone is
//               larger than the rest of the cluster, so it is split at the
//               granularity the array's own generate loop already has
//   DIM+0       tensor_cmd_fe
//   DIM+1 ..    tensor_stage, a CONTIGUOUS SLICE TS_STALL_REPL wide: the
//               staging buffer is the densest clock-enable load in the SM, so
//               it splits along its own datapath partition — one replica per
//               tile store (weight and activation, per pair slot) and one for
//               its control state. Its own FREEZE section holds that inner map
//   +1          tensor_seq
//   +2          tensor_drain
//   +3 .. +4    tensor_mem, which splits its own registers into an accumulate
//               half and a move/read half (its header states which)
//
// Every unit CE-gates all of its state on its replica and every cross-unit
// pulse in the table above is either gated by it or held through it by a
// producer/consumer pair that share the value, so a frozen cycle is a
// whole-cluster no-op that re-evaluates identically on release. Because the
// replicas are equal by construction, the split is physical only — no
// contract in this header depends on the count.
//
// Package references are fully qualified in the port list and aliased via
// localparam in the body — no import statement survives the yosys default
// frontend (rtl_coding_standard.md § Imports).
module tensor_core_cluster #(
    // Command-queue capacity: spec §4.6.1's tensor_fifo_depth.
    parameter int unsigned CMD_DEPTH   = tensor_pkg::TENSOR_FIFO_DEPTH,
    // Tile-pair slots: spec §4.6.1's tensor_stage_pair_slots. Must be >= 2.
    parameter int unsigned SLOTS       = tensor_pkg::TENSOR_STAGE_PAIR_SLOTS,
    // Admitted-but-not-started capacity (tensor_stage's sizing note).
    parameter int unsigned ADMIT_DEPTH = 12,
    // Freeze replicas on the `stall` port (§4.7). Fixed by the cluster's
    // consumer set, not a knob: the index map in FREEZE is absolute and the
    // guard below pins the value. It is a parameter rather than a localparam
    // only so the composition can name the same width on its own side.
    parameter int unsigned TC_STALL_REPL =
        tensor_pkg::TENSOR_ARRAY_DIM + 5 + (2 * SLOTS + 1)
) (
    input  logic                                    clk,
    input  logic                                    rst_n,

    // Dispatch in (REGISTERED forward: the operand collector's flop outputs,
    // timing_discipline.md row 7's opcoll->unit pull). Illegal while full_q —
    // the §4.3 occupancy gate below is what makes that structurally
    // impossible.
    input  logic                                    disp_valid_q,
    input  tensor_pkg::tensor_cmd_t                 disp_cmd_q,

    // TMEMRD request in (REGISTERED forward; denied by rd_stall). The §4.3
    // parity gate that keeps gate-obeying traffic off rd_stall lives at issue
    // and reads drain_parity_* below; this port carries the request itself.
    input  logic                                    rd_valid_q,
    input  logic [tensor_pkg::TMEM_ROW_W-1:0]       rd_row_q,

    // TMEM zero sweep start (REGISTERED forward pulse: spec §6.6 CTRL.RESET /
    // the kernel-launch hook). Not an orchestrator edge — it reaches
    // tensor_mem from the host interface — but it is a cluster-outer one, so
    // it is carried rather than tied off.
    input  logic                                    zero_start,

    // Scratchpad read data in (REGISTERED forward: the addressed bank row, one
    // cycle after its address) and the committed read-port-busy status read
    // back before acquiring (spec §5.7, timing_discipline.md row 21(a)).
    input  logic [tensor_pkg::SMEM_BANKS*32-1:0]    smem_rd_data_q,
    input  logic                                    smem_port_busy_q,

    // Command-queue occupancy out (REGISTERED forward: the scheduler's §4.3
    // tensor-FIFO occupancy gate, timing_discipline.md row 21(b)). size_q
    // counts accepted-but-not-completed ops; pushes_q is a free-running
    // WRAPPING count of accepted dispatches.
    output logic                                    full_q,
    output logic [$clog2(CMD_DEPTH+1)-1:0]          size_q,
    output logic [$clog2(CMD_DEPTH+1):0]            pushes_q,

    // Drain-read parity status out (REGISTERED forward: the scheduler's §4.3
    // TMEMRD row-parity issue gate). Valid says an accumulate read is on the
    // schedule two cycles from now; the parity is that read's row parity.
    output logic                                    drain_parity_valid_q,
    output logic                                    drain_parity_q,

    // TMEMRD data out (REGISTERED forward, 2 accepted cycles after the grant).
    output logic                                    rd_data_valid_q,
    output logic [tensor_pkg::TMEM_FULL_ROW_BITS-1:0] rd_data_q,

    // Zero sweep status out (REGISTERED forward).
    output logic                                    zero_busy_q,

    // Scratchpad read port out (address/enable combinational out of registered
    // fill state — the RAM address-port shape; the banks register them) and
    // the REGISTERED ownership grant (spec §5.7, row 21(a)).
    output logic                                    smem_rd_en,
    output logic [tensor_pkg::SMEM_ADDR_W-1:0]      smem_rd_addr,
    output logic                                    smem_req,
    output logic                                    smem_owned_q,

    // Completion out (COMBINATIONAL backward: producer = the command
    // front-end's completion serializer, consumer = the scoreboard's per-warp
    // outstanding-tensor counter, which stages the decrement the same cycle —
    // timing_discipline.md row 22). At most one per cycle by construction.
    output logic                                    comp_valid,
    output logic [tensor_pkg::TENSOR_WARP_W-1:0]    comp_warp,
    output tensor_pkg::tensor_op_e                  comp_op,

    // Backward control out (COMBINATIONAL: producer = the streamer, consumer =
    // the SharedMemoryUnit's load-pop gate — row 21(a)'s acquire wire, which
    // resolves a same-cycle acquisition tie in the streamer's favor).
    output logic                                    smem_acquire,

    // Backward control out (COMBINATIONAL: producer = tensor_mem's port
    // arbiter, consumer = the TMEMRD requester, which holds and retries).
    output logic                                    rd_stall,

    // Backward control in (REGISTERED backward: producer = the writeback
    // arbiter's registered stall, asserted = "this cycle is frozen";
    // consumer = every register in every sub-unit). One replica per consumer,
    // all carrying the same bit; FREEZE holds the map.
    input  logic [TC_STALL_REPL-1:0]                stall
);

    // DIM and BANKS are package-fixed rather than cluster parameters:
    // tensor_array and tensor_mem read them straight from tensor_pkg and
    // expose no parameter of their own, so a cluster-level knob could only
    // desynchronize the beat geometry from the array that consumes it.
    localparam int DIM     = tensor_pkg::TENSOR_ARRAY_DIM;
    localparam int BANKS   = tensor_pkg::SMEM_BANKS;
    localparam int ACC_W   = tensor_pkg::TENSOR_ACC_W;
    localparam int PSUM_W  = tensor_pkg::TENSOR_ARRAY_PSUM_W;
    localparam int SLOT_W  = $clog2(SLOTS);
    localparam int ROW_W   = $clog2(DIM);
    localparam int CHUNK_W = DIM * tensor_pkg::TENSOR_ACT_W;

    // ---- the §4.7 freeze replica map (header: FREEZE) ----------------------
    // Absolute within this cluster's `stall` port. The array takes the low DIM
    // bits, one per PE row; tensor_stage takes a slice of its own above them,
    // and the other four units take the five bits after that, tensor_mem
    // taking two of those.
    localparam int unsigned TS_STALL_REPL   = 2 * SLOTS + 1;
    localparam int unsigned TC_STALL_CMD_FE = DIM + 0;
    localparam int unsigned TC_STALL_STAGE  = DIM + 1;  // .. + TS_STALL_REPL-1
    localparam int unsigned TC_STALL_SEQ    = DIM + 1 + TS_STALL_REPL;
    localparam int unsigned TC_STALL_DRAIN  = DIM + 2 + TS_STALL_REPL;
    localparam int unsigned TC_STALL_TMEM   = DIM + 3 + TS_STALL_REPL;  // and +1

    // Elaboration guard, in the house static-assert idiom: the map above is
    // absolute, so the width is fixed rather than chosen.
    localparam int BAD_TC_STALL_REPL =
        (TC_STALL_REPL != DIM + 5 + TS_STALL_REPL) ? 1 : 0;
    generate
    if (BAD_TC_STALL_REPL != 0) begin : g_tc_stall_repl_guard
        tensor_core_cluster_stall_replica_count_is_fixed_by_the_map u_static_assert ();
    end
    endgenerate

    // TMEMLD burst geometry (spec §2.2.1), shared by the streamer's assembly
    // register and the overwrite mux that fronts it: one TMEM row is
    // BURST_BEATS bank rows, of which every beat but the last is held.
    // HOLD_W mirrors tensor_stage's port width, one bank row at BURST_BEATS
    // == 1 where nothing is held and a zero-width signal is not expressible.
    localparam int FILL_W      = BANKS * 32;
    localparam int FULL_W      = tensor_pkg::TMEM_FULL_ROW_BITS;
    localparam int BURST_BEATS = FULL_W / FILL_W;
    localparam int HOLD_W      = (BURST_BEATS > 1) ? (FULL_W - FILL_W)
                                                   : FILL_W;

    // ---- taken-but-not-completed sizing ------------------------------------
    // tensor_cmd_fe's INFLIGHT_DEPTH bounds the ops that have been taken off
    // the arrival queue and have not yet completed. That population is the sum
    // of two independent occupancies, and this node is where both are known:
    //
    //   ADMIT_DEPTH        ops tensor_stage has admitted and not yet started
    //                      (its admit queue, 12 by default).
    //   INFLIGHT_STARTED   ops started and not yet completed. A TMMA is in
    //                      flight for the half-open window [S, S +
    //                      TENSOR_TMMA_LAT) and starts land every DIM cycles,
    //                      so the number of starts that window can hold is
    //                      floor(TENSOR_TMMA_LAT / DIM) + 1 = 4 at the default
    //                      geometry (starts at t, t-16, t-32, t-48; the one at
    //                      t-64 completed at t-9). Moves complete within a
    //                      few cycles of their start (TMEMZ at S+2, TMEMLD at
    //                      S+BURST+1) and never add to the peak.
    //
    // The bound is therefore 12 + 4 = 16, which is ABOVE tensor_cmd_fe's own
    // default of 8 — the unit's header says the exact bound "is a property of
    // the sequencer and the staging buffer; this parameter is the place it
    // gets pinned once those units set it", and this is that place.
    //
    // Pinned at bound + 4 = 20. The margin is not decoration: inflight_full_q
    // is honored by tensor_stage as an admit gate, so a depth that BOUND would
    // delay a fill the timing model runs early and the cluster's cycle counts
    // would drift from the sim's silently, with no interface violation to
    // catch it. The parameter must never be the thing that limits admission.
    localparam int unsigned INFLIGHT_STARTED =
        tensor_pkg::TENSOR_TMMA_LAT / DIM + 1;
    localparam int unsigned INFLIGHT_DEPTH = ADMIT_DEPTH + INFLIGHT_STARTED + 4;

    // ---- command front-end -------------------------------------------------
    logic                    seq_valid_q;
    tensor_pkg::tensor_cmd_t seq_cmd_q;
    logic                    inflight_full_q;
    logic                    seq_take;
    logic                    head_done_q;

    tensor_cmd_fe #(
        .DEPTH         (CMD_DEPTH),
        .INFLIGHT_DEPTH(INFLIGHT_DEPTH)
    ) u_cmd_fe (
        .clk            (clk),
        .rst_n          (rst_n),
        .disp_valid_q   (disp_valid_q),
        .disp_cmd_q     (disp_cmd_q),
        .head_done_q    (head_done_q),
        .seq_valid_q    (seq_valid_q),
        .seq_cmd_q      (seq_cmd_q),
        .inflight_full_q(inflight_full_q),
        // PINCONNECTEMPTY waiver: the retire view is read INSIDE
        // tensor_cmd_fe to form comp_warp / comp_op; no consumer in this node
        // needs it, because the drain side takes its descriptor from
        // tensor_seq instead. Left open rather than reduced into a dangling
        // signal — an open output costs nothing and states the intent exactly.
        /* verilator lint_off PINCONNECTEMPTY */
        .head_valid_q   (),
        .head_cmd_q     (),
        /* verilator lint_on PINCONNECTEMPTY */
        .full_q         (full_q),
        .size_q         (size_q),
        .pushes_q       (pushes_q),
        .comp_valid     (comp_valid),
        .comp_warp      (comp_warp),
        .comp_op        (comp_op),
        .seq_take       (seq_take),
        .stall          (stall[TC_STALL_CMD_FE])
    );

    // ---- operand staging buffer + SMEM streamer ----------------------------
    logic                    str_valid;
    logic                    str_queued;
    tensor_pkg::tensor_cmd_t str_cmd;
    logic [SLOT_W-1:0]       str_w_slot;
    logic [SLOT_W-1:0]       str_a_slot;
    logic                    str_ready_next3;
    logic                    str_take;
    logic                    start_gap;
    logic                    w_rd_en;
    logic [SLOT_W-1:0]       w_rd_slot;
    logic [ROW_W-1:0]        w_rd_row;
    logic                    a_rd_en;
    logic [SLOT_W-1:0]       a_rd_slot;
    logic [ROW_W-1:0]        a_rd_row;
    logic                    w_rd_valid_q;
    logic [CHUNK_W-1:0]      w_rd_data_q;
    logic                    a_rd_valid_q;
    logic [CHUNK_W-1:0]      a_rd_data_q;
    logic                    burst_data_valid_q;
    logic [HOLD_W-1:0]       burst_hold_q;

    tensor_stage #(
        .SLOTS        (SLOTS),
        .DIM          (DIM),
        .BANKS        (BANKS),
        .ADMIT_DEPTH  (ADMIT_DEPTH),
        .TS_STALL_REPL(TS_STALL_REPL)
    ) u_stage (
        .clk               (clk),
        .rst_n             (rst_n),
        .seq_valid_q       (seq_valid_q),
        .seq_cmd_q         (seq_cmd_q),
        .inflight_full_q   (inflight_full_q),
        .str_valid         (str_valid),
        .str_queued        (str_queued),
        .str_cmd           (str_cmd),
        .str_w_slot        (str_w_slot),
        .str_a_slot        (str_a_slot),
        // PINCONNECTEMPTY waiver: str_uses_slot and str_ready are the admitted
        // head's slot flag and its residency NOW; the sequencer schedules on
        // str_ready_next3 (the same residency TENSOR_RD_LEAD cycles early) and
        // reads the op class off str_cmd, so neither has a consumer here.
        /* verilator lint_off PINCONNECTEMPTY */
        .str_uses_slot     (),
        .str_ready         (),
        /* verilator lint_on PINCONNECTEMPTY */
        .str_ready_next3   (str_ready_next3),
        .w_rd_en           (w_rd_en),
        .w_rd_slot         (w_rd_slot),
        .w_rd_row          (w_rd_row),
        .a_rd_en           (a_rd_en),
        .a_rd_slot         (a_rd_slot),
        .a_rd_row          (a_rd_row),
        .w_rd_valid_q      (w_rd_valid_q),
        .w_rd_data_q       (w_rd_data_q),
        .a_rd_valid_q      (a_rd_valid_q),
        .a_rd_data_q       (a_rd_data_q),
        .smem_rd_en        (smem_rd_en),
        .smem_rd_addr      (smem_rd_addr),
        .smem_rd_data_q    (smem_rd_data_q),
        .burst_data_valid_q(burst_data_valid_q),
        .burst_hold_q      (burst_hold_q),
        .smem_req          (smem_req),
        .smem_owned_q      (smem_owned_q),
        .smem_port_busy_q  (smem_port_busy_q),
        .seq_take          (seq_take),
        .smem_acquire      (smem_acquire),
        .str_take          (str_take),
        .start_gap         (start_gap),
        .stall             (stall[TC_STALL_STAGE +: TS_STALL_REPL])
    );

    // ---- stream sequencer --------------------------------------------------
    logic                   w_row_valid_q;
    logic [CHUNK_W-1:0]     w_row_data_q;
    logic                   a_row_valid_q;
    logic [CHUNK_W-1:0]     a_row_data_q;
    logic                   desc_valid_q;
    tensor_pkg::tensor_op_e desc_op_q;
    logic [tensor_pkg::TMEM_ROW_W-1:0] desc_row_q;
    logic                   desc_hi_q;
    logic                   desc_done_q;

    tensor_seq #(
        .SLOTS(SLOTS),
        .DIM  (DIM)
    ) u_seq (
        .clk            (clk),
        .rst_n          (rst_n),
        .str_valid      (str_valid),
        .str_queued     (str_queued),
        .str_cmd        (str_cmd),
        .str_w_slot     (str_w_slot),
        .str_a_slot     (str_a_slot),
        .str_ready_next3(str_ready_next3),
        .smem_owned_q   (smem_owned_q),
        .w_rd_valid_q   (w_rd_valid_q),
        .w_rd_data_q    (w_rd_data_q),
        .a_rd_valid_q   (a_rd_valid_q),
        .a_rd_data_q    (a_rd_data_q),
        .w_rd_en        (w_rd_en),
        .w_rd_slot      (w_rd_slot),
        .w_rd_row       (w_rd_row),
        .a_rd_en        (a_rd_en),
        .a_rd_slot      (a_rd_slot),
        .a_rd_row       (a_rd_row),
        .w_row_valid_q  (w_row_valid_q),
        .w_row_data_q   (w_row_data_q),
        .a_row_valid_q  (a_row_valid_q),
        .a_row_data_q   (a_row_data_q),
        .desc_valid_q   (desc_valid_q),
        .desc_op_q      (desc_op_q),
        // PINCONNECTEMPTY waiver: the descriptor's warp id has no consumer on
        // the drain side — the retiring op's identity is read off
        // tensor_cmd_fe's in-flight head, which holds it for the whole
        // completion cycle, so the completion port never needs a second copy
        // travelling the drain path.
        /* verilator lint_off PINCONNECTEMPTY */
        .desc_warp_q    (),
        /* verilator lint_on PINCONNECTEMPTY */
        .desc_row_q     (desc_row_q),
        .desc_hi_q      (desc_hi_q),
        .desc_done_q    (desc_done_q),
        .str_take       (str_take),
        .start_gap      (start_gap),
        .stall          (stall[TC_STALL_SEQ])
    );

    // ---- drain tracker -----------------------------------------------------
    logic                              acc_valid_q;
    logic [tensor_pkg::TMEM_ROW_W-1:0] acc_row_q;
    logic                              acc_half_q;
    logic                              acc_last_q;
    logic                              ovw_valid_q;
    logic [tensor_pkg::TMEM_ROW_W-1:0] ovw_row_q;
    logic                              ovw_zero_q;

    tensor_drain #(
        .DIM(DIM)
    ) u_drain (
        .clk                 (clk),
        .rst_n               (rst_n),
        .desc_valid_q        (desc_valid_q),
        .desc_op_q           (desc_op_q),
        .desc_row_q          (desc_row_q),
        .desc_hi_q           (desc_hi_q),
        .desc_done_q         (desc_done_q),
        .acc_valid_q         (acc_valid_q),
        .acc_row_q           (acc_row_q),
        .acc_half_q          (acc_half_q),
        .acc_last_q          (acc_last_q),
        .ovw_valid_q         (ovw_valid_q),
        .ovw_row_q           (ovw_row_q),
        .ovw_zero_q          (ovw_zero_q),
        .head_done_q         (head_done_q),
        .drain_parity_valid_q(drain_parity_valid_q),
        .drain_parity_q      (drain_parity_q),
        .stall               (stall[TC_STALL_DRAIN])
    );

    // ---- systolic array ----------------------------------------------------
    logic [tensor_pkg::TENSOR_ARRAY_OUT_ROW_BITS-1:0] out_row_data_q;

    tensor_array u_array (
        .clk            (clk),
        .rst_n          (rst_n),
        .w_row_valid_q  (w_row_valid_q),
        .w_row_data_q   (w_row_data_q),
        .a_row_valid_q  (a_row_valid_q),
        .a_row_data_q   (a_row_data_q),
        // PINCONNECTEMPTY waiver: the array's own beat valid, row index and
        // end-of-tile marker restate what the drain walk already carries to
        // tensor_mem (see the alignment argument in the header), and the
        // drain's is the derivation the spec assigns the orchestrator — it is
        // also the one that stays correct for a clamped row, where the beat is
        // presented but the write is dropped.
        /* verilator lint_off PINCONNECTEMPTY */
        .out_row_valid_q(),
        .out_row_idx_q  (),
        .out_row_last_q (),
        /* verilator lint_on PINCONNECTEMPTY */
        .out_row_data_q (out_row_data_q),
        .stall          (stall[DIM-1:0])
    );

    // ---- array exit: 20-bit lanes -> INT32 ---------------------------------
    // tensor_array's datapath is TENSOR_ARRAY_PSUM_W wide because the tile it
    // emits is a raw product bounded by DIM * 16384 = 2^18 (its header derives
    // the width); tensor_mem accumulates in the spec's wrapping INT32. The
    // conversion is a per-lane sign-extension — pure wiring off the array's
    // output flops, adding no register and no arithmetic, and lossless in both
    // directions because no representable lane value is outside PSUM_W's range.
    logic [tensor_pkg::TENSOR_OUT_ROW_BITS-1:0] acc_data;
    always_comb begin
        acc_data = '0;
        for (int j = 0; j < DIM; j++) begin
            acc_data[j*ACC_W +: ACC_W] =
                {{(ACC_W - PSUM_W){out_row_data_q[j*PSUM_W + PSUM_W - 1]}},
                 out_row_data_q[j*PSUM_W +: PSUM_W]};
        end
    end

    // ---- overwrite payload mux (the node's only logic) ---------------------
    // TMEMZ presents the all-zero row; TMEMLD presents its assembled burst.
    // The two selector terms are never both live — see the alignment argument
    // in the header, which also proves burst_data_valid_q is high on precisely
    // the cycle tensor_drain drives the port for a TMEMLD.
    //
    // A TMEM row is §7.1's TMEM_COLS INT32 accumulators and a scratchpad bank
    // row is §5.7's BANKS x 32 b, so a burst is BURST_BEATS bank rows read at
    // ASCENDING addresses and beat k carries TMEM columns
    // k*BANKS .. k*BANKS+BANKS-1. The composition below is that order: the
    // beats tensor_stage held in its assembly register, then the live one on
    // top. No packing beyond the concatenation — the bytes are already in TMEM
    // column order within a bank row.
    logic [FULL_W-1:0] burst_row;
    always_comb begin
        burst_row = '0;
        for (int unsigned b = 0; b + 1 < BURST_BEATS; b++) begin
            burst_row[b*FILL_W +: FILL_W] = burst_hold_q[b*FILL_W +: FILL_W];
        end
        burst_row[(BURST_BEATS-1)*FILL_W +: FILL_W] = smem_rd_data_q;
    end

    logic [FULL_W-1:0] ovw_data;
    assign ovw_data = (!ovw_zero_q && burst_data_valid_q) ? burst_row : '0;

    // ---- tensor memory -----------------------------------------------------
    tensor_mem u_tmem (
        .clk               (clk),
        .rst_n             (rst_n),
        .acc_valid_q       (acc_valid_q),
        .acc_row_q         (acc_row_q),
        .acc_half_q        (acc_half_q),
        .acc_last_q        (acc_last_q),
        .acc_data_q        (acc_data),
        .ovw_valid_q       (ovw_valid_q),
        .ovw_row_q         (ovw_row_q),
        .ovw_data_q        (ovw_data),
        .rd_valid_q        (rd_valid_q),
        .rd_row_q          (rd_row_q),
        .zero_start        (zero_start),
        .rd_data_valid_q   (rd_data_valid_q),
        .rd_data_q         (rd_data_q),
        // PINCONNECTEMPTY waiver: tensor_mem's write-present pulses are
        // observability. The cluster's completion event is tensor_drain's
        // head_done_q, which the same schedule places on the same cycles and
        // which alone carries the arrival order tensor_cmd_fe retires in (spec
        // §4.6.1's serialization rule) — tensor_mem sees writes, not ops.
        /* verilator lint_off PINCONNECTEMPTY */
        .acc_commit_valid_q(),
        .acc_commit_last_q (),
        .ovw_commit_valid_q(),
        /* verilator lint_on PINCONNECTEMPTY */
        .zero_busy_q       (zero_busy_q),
        .rd_stall          (rd_stall),
        .stall             (stall[TC_STALL_TMEM +: 2])
    );

endmodule
