// tensor_smem_cluster — the tensor cluster wired to the real scratchpad
// (spec §4.6.1, §5.7, §7.1). A THIN STRUCTURAL COMPOSITION: one
// tensor_core_cluster, one smem_unit, the six scratchpad-side streamer signals
// closed between them, and every other edge of both units re-exported unchanged.
// The node contains NO logic — not a mux, not a register — only the
// elaboration-time geometry check below, which produces no hardware.
//
// Sim mirror: TensorUnit + FunctionalTensorMemory (from tensor_core_cluster)
// together with SharedMemoryUnit and the cross-stage shared_mem_fifo_ it pops
// (from smem_unit). This is the first node where both objects' shared boundary —
// timing_discipline.md row 21(a) — has a real counterpart on each side.
//
// ---------------------------------------------------------------------
// WHAT THIS COMPOSITION PINS
//
// The §5.7 read-port handshake, closed here between the two real units. Six
// signals, all of them contracts already stated in the two units' headers; the
// node names them and connects them, and adds nothing:
//
//   tensor side          smem side           dir  contract
//   -------------------  ------------------  ---  --------------------------
//   smem_rd_en       ->  strm_rd_en          C-fwd  the synchronous-RAM
//   smem_rd_addr     ->  strm_rd_addr        C-fwd  address-port shape;
//                                                   smem_unit "tensor-streamer
//                                                   read edge", tensor_stage
//                                                   "THE SMEM READ PIPELINE"
//   smem_rd_data_q   <-  strm_rd_data_q      R      the addressed bank row one
//                                                   cycle later, straight off
//                                                   smem_bank_array with no
//                                                   logic in between
//   smem_owned_q     ->  strm_owned_q        R      the streamer's committed
//                                                   grant register; smem_unit
//                                                   "OWNERSHIP"
//   smem_port_busy_q <-  strm_port_busy_q    R      the committed
//                                                   read-port-busy predicate
//                                                   read before acquiring
//   smem_acquire     ->  strm_acquire        C      the backward wire that
//                                                   resolves the one-cycle
//                                                   acquisition tie in the
//                                                   streamer's favor
//
// The requester holds the grant, not the scratchpad — so the pairing is
// complete: tensor_stage's smem_owned_q register IS the grant smem_unit's load
// pop gate reads, and smem_unit's busy predicate IS what that register is
// allowed to be set against. Neither unit changes; what was an SVA assumption on
// each side is now a wire.
//
// NO COMBINATIONAL LOOP CROSSES THE PAIR. The two backward-flowing signals from
// the scratchpad (strm_rd_data_q, strm_port_busy_q) are both zero-logic
// functions of smem_unit's committed registers, with no path from strm_rd_en,
// strm_rd_addr or strm_acquire. The forward-flowing three are combinational out
// of tensor_stage's committed fill state. Every cycle therefore settles in one
// pass, in both directions.
//
// smem_req has NO CONSUMER on the scratchpad side and is re-exported as a
// cluster output. It is the streamer's request LEVEL (tensor_stage's
// compute_needs_smem_request()), a pure function of committed state; §5.7's
// protocol is grant-and-busy, so the scratchpad never sees the request itself.
// Carried out rather than left internal because it is the observable that makes
// the grant window interpretable at this boundary — the SVA obligations relating
// acquire, grant and request are written on it.
//
// ---------------------------------------------------------------------
// WHAT REMAINS TB-DRIVEN
//
// Three edges of smem_unit have no producer or consumer in this node and are
// exposed at the cluster boundary for the harness (and, later, the AGU, the
// writeback arbiter and the copy engine):
//
//   SIMT push       fifo_push / fifo_entry, with fifo_full_q / fifo_size_q back
//   writeback       wb_valid_q / wb_warp_q / wb_dest_q / wb_data_q + wb_take
//   engine write    eng_cl_* + eng_owned_q / eng_acquire, eng_wr_port_busy_q back
//
// plus the two scheduler-facing observables: completions_q, the §4.3 SHLD
// reserved-writeback gate's completion total, and store_path_quiescent_q, the
// §5.7 BARRIER-release visibility output whose AND into the release belongs to
// the scheduler. On the tensor side the dispatch
// in, TMEMRD port, zero sweep, occupancy, drain-parity status, completion and
// stall edges are TensorUnit's boundary set, unchanged from tensor_core_cluster.
//
// INPUT CONTRACTS, inherited verbatim from smem_unit's header and unguarded here
// (each an SVA assumption on this node's driver):
//   - fifo_entry.active_mask is NON-ZERO (spec §2.6).
//   - fifo_push while fifo_full_q, and wb_take while !wb_valid_q, are illegal.
//   - eng_acquire only when !eng_wr_port_busy_q; eng_cl_en only under the
//     engine's committed grant.
// The streamer's two clauses of that list — strm_acquire only against a free
// port, strm_rd_en only under the grant — are DISCHARGED here rather than
// assumed: tensor_stage is what drives them and its own SVA proves both.
// tensor_core_cluster's dispatch and TMEMRD contracts carry up unchanged.
//
// ---------------------------------------------------------------------
// FREEZE ASYMMETRY. `stall` reaches only the tensor half. smem_unit is
// structurally exempt from the global writeback-stall freeze (spec §4.7's
// exemption bullet; its header's "THE ONE UNIT IN THE TREE WITH NO `stall`
// PORT"), so the node does not synthesize one for it — an exempt unit given a
// freeze would lose queue entries, which is the hazard that header names.
// Freeze safety on the streamer edge is the PRODUCER's obligation and is already
// met: tensor_stage gates smem_rd_en and smem_acquire on !stall, so a frozen
// cycle issues no read and neither acquires nor releases the port, while
// smem_bank_array holds its registered read data across the freeze because
// nothing drives its read enable. The scratchpad's own drain, pops and writeback
// advance through a frozen cycle, which is exactly what the exemption is for.
//
// Package references are fully qualified in the port list and aliased via
// localparam in the body — no import statement survives the yosys default
// frontend (rtl_coding_standard.md § Imports).
module tensor_smem_cluster #(
    // Command-queue capacity: spec §4.6.1's tensor_fifo_depth.
    parameter int unsigned CMD_DEPTH   = tensor_pkg::TENSOR_FIFO_DEPTH,
    // Tile-pair slots: spec §4.6.1's tensor_stage_pair_slots. Must be >= 2.
    parameter int unsigned SLOTS       = tensor_pkg::TENSOR_STAGE_PAIR_SLOTS,
    // Admitted-but-not-started capacity (tensor_stage's sizing note: it may not
    // change a start cycle once it is at least FILL_READS + 2, which is 10 at
    // the shipped geometry). Same default as tensor_core_cluster's.
    parameter int unsigned ADMIT_DEPTH = 12,
    // The §4.7 freeze replica count on the tensor half's `stall` port, passed
    // through to tensor_core_cluster, whose FREEZE map is what fixes it: one
    // replica per PE row, one for tensor_cmd_fe, tensor_stage's own slice, one
    // each for tensor_seq and tensor_drain, and two for tensor_mem.
    parameter int unsigned TC_STALL_REPL =
        tensor_pkg::TENSOR_ARRAY_DIM + 5 + (2 * SLOTS + 1)
) (
    input  logic                                      clk,
    input  logic                                      rst_n,

    // =====================================================================
    // Tensor cluster edges (tensor_core_cluster's ports, unchanged)
    // =====================================================================

    // Dispatch in (REGISTERED forward: the operand collector's flop outputs,
    // timing_discipline.md row 7). Illegal while full_q.
    input  logic                                      disp_valid_q,
    input  tensor_pkg::tensor_cmd_t                   disp_cmd_q,

    // TMEMRD request in (REGISTERED forward; denied by rd_stall).
    input  logic                                      rd_valid_q,
    input  logic [tensor_pkg::TMEM_ROW_W-1:0]         rd_row_q,

    // TMEM zero sweep start (REGISTERED forward pulse: spec §6.6 CTRL.RESET /
    // the kernel-launch hook).
    input  logic                                      zero_start,

    // Command-queue occupancy out (REGISTERED forward: the scheduler's §4.3
    // tensor-FIFO occupancy gate, timing_discipline.md row 21(b)).
    output logic                                      full_q,
    output logic [$clog2(CMD_DEPTH+1)-1:0]            size_q,
    output logic [$clog2(CMD_DEPTH+1):0]              pushes_q,

    // Drain-read parity status out (REGISTERED forward: the scheduler's §4.3
    // TMEMRD row-parity issue gate).
    output logic                                      drain_parity_valid_q,
    output logic                                      drain_parity_q,

    // TMEMRD data out (REGISTERED forward, 2 accepted cycles after the grant).
    output logic                                      rd_data_valid_q,
    output logic [tensor_pkg::TMEM_FULL_ROW_BITS-1:0] rd_data_q,

    // Zero sweep status out (REGISTERED forward).
    output logic                                      zero_busy_q,

    // Streamer read-port request LEVEL out (a pure function of the streamer's
    // committed state). No consumer on the scratchpad side — see the header.
    output logic                                      smem_req,

    // Completion out (COMBINATIONAL backward: producer = the command front-end's
    // completion serializer, consumer = the scoreboard's per-warp
    // outstanding-tensor counter — timing_discipline.md row 22).
    output logic                                      comp_valid,
    output logic [tensor_pkg::TENSOR_WARP_W-1:0]      comp_warp,
    output tensor_pkg::tensor_op_e                    comp_op,

    // Backward control out (COMBINATIONAL: producer = tensor_mem's port
    // arbiter, consumer = the TMEMRD requester, which holds and retries).
    output logic                                      rd_stall,

    // Backward control in (REGISTERED backward: producer = the writeback
    // arbiter's registered stall, asserted = "this cycle is frozen";
    // consumer = every register in the TENSOR half — the scratchpad is
    // structurally exempt, see the header). One replica per consumer inside
    // the tensor cluster, all carrying the same bit; this node only carries
    // the bank through (tensor_core_cluster's FREEZE holds the map).
    input  logic [TC_STALL_REPL-1:0]                  stall,

    // =====================================================================
    // Scratchpad edges (smem_unit's ports, unchanged)
    // =====================================================================

    // SIMT push edge (REGISTERED forward: the AGU's flop outputs). fifo_push
    // while fifo_full_q is ILLEGAL; fifo_size_q is the scheduler's occupancy
    // gate.
    input  logic                                      fifo_push,
    input  smem_pkg::smem_fifo_entry_t                fifo_entry,
    output logic                                      fifo_full_q,
    output logic [$clog2(smem_pkg::FIFO_DEPTH+1)-1:0] fifo_size_q,

    // Writeback edge out (REGISTERED forward, loser-holds). A completed SHLD
    // (dest != 0) presents here and HOLDS until wb_take.
    output logic                                      wb_valid_q,
    output logic [smem_pkg::WARP_W-1:0]               wb_warp_q,
    output logic [smem_pkg::DEST_W-1:0]               wb_dest_q,
    output logic [smem_pkg::LANES*smem_pkg::WORD_W-1:0] wb_data_q,

    // Backward control in (COMBINATIONAL: producer = the writeback arbiter,
    // consumer = the scratchpad). Legal on any cycle, including a globally
    // stalled one; illegal while !wb_valid_q.
    input  logic                                      wb_take,

    // Copy-engine write edge (spec §5.7, timing_discipline.md row 25), in the
    // scratchpad's write-network CLIENT shape: eng_cl_rec is in source-slot
    // order, slot s at [s*WREC_W +: WREC_W], each record {valid, row, data} as
    // smem_pkg packs it, and eng_cl_mode / eng_cl_value are the network's
    // per-stage controls. Driving eng_cl_en outside the engine's committed
    // grant is ILLEGAL.
    input  logic                                      eng_cl_en,
    input  logic [smem_pkg::BANKS*smem_pkg::WREC_W-1:0] eng_cl_rec,
    input  logic [smem_pkg::BANK_SEL_W-1:0]           eng_cl_mode,
    input  logic [smem_pkg::BANK_SEL_W-1:0]           eng_cl_value,
    input  logic                                      eng_owned_q,
    input  logic                                      eng_acquire,
    output logic                                      eng_wr_port_busy_q,

    // Completion accounting out (REGISTERED forward, WRAPS — `smem_unit`'s
    // contract verbatim): one count per completed SIMT shared-memory op, the
    // total §4.3's SHLD reserved-writeback gate subtracts against.
    output logic [$clog2(smem_pkg::FIFO_DEPTH+1):0]   completions_q,

    // BARRIER-release visibility out (REGISTERED: no SIMT store is queued or
    // draining toward the banks; spec §5.7 Synchronization).
    output logic                                      store_path_quiescent_q
);

    // ---- scratchpad geometry: the two packages must agree ------------------
    // SIZE_WORDS / ADDR_W / BANKS live in BOTH tensor_pkg and smem_pkg, restated
    // rather than referenced because the package layer is a forest, not a graph
    // (smem_pkg's "TWO HOMES FOR THE SCRATCHPAD GEOMETRY" note;
    // rtl_coding_standard.md § Packages). This module is the first that sees
    // both packages legally — a module body may qualify either — so it is where
    // the equality those headers promise gets checked mechanically instead of by
    // review. Until the tree-wide root package absorbs the constants, this is
    // the only thing standing between a one-sided edit and a silently mismatched
    // streamer port.
    //
    // The check is exact on all four restated constants — the three scratchpad
    // geometry knobs plus the warp-id width (smem_pkg::WARP_W vs
    // tensor_pkg::TENSOR_WARP_W, whose drift would leave the two halves'
    // warp-tagged ports at different widths with no other elaboration error,
    // since no warp signal crosses the pair here). The bank ROW WIDTH is
    // covered transitively: tensor_pkg spells it SMEM_BANKS * 32 and smem_pkg
    // spells it BANKS * WORD_W with WORD_W = 32, so equal BANKS gives equal
    // rows, and the port connections below would fail on width regardless.
    //
    // The static assert is an instance of a module that does not exist, so a
    // violated guard fails elaboration with the assertion's NAME as the tool
    // diagnostic — the same idiom, chosen for the same empirical reasons, as
    // tensor_stage's read-out window guard: an elaboration $error is rejected as
    // a syntax error by Quartus even when the guard holds, and every
    // silent-arithmetic trick is accepted by at least one frontend. A missing
    // module is legal in all three frontends when the branch is not taken and
    // fatal in both AUTHORITIES when it is (Verilator MODMISSING, Quartus error
    // 12006). The yosys smoke is a read_verilog parse and does not resolve
    // instances, so it is inert here — within its stated role.
    localparam int GEO_MISMATCH =
          ((smem_pkg::SIZE_WORDS == tensor_pkg::SMEM_SIZE_WORDS) ? 0 : 1)
        + ((smem_pkg::ADDR_W     == tensor_pkg::SMEM_ADDR_W)     ? 0 : 1)
        + ((smem_pkg::BANKS      == tensor_pkg::SMEM_BANKS)      ? 0 : 1)
        + ((smem_pkg::WARP_W     == tensor_pkg::TENSOR_WARP_W)   ? 0 : 1);

    generate
    if (GEO_MISMATCH != 0) begin : g_geo_guard
        tensor_smem_cluster_scratchpad_geometry_differs_between_packages
            u_static_assert ();
    end
    endgenerate

    // ---- the closed streamer edge (spec §5.7, row 21(a)) -------------------
    logic                               smem_rd_en;
    logic [smem_pkg::ADDR_W-1:0]        smem_rd_addr;
    logic [smem_pkg::BANK_ROW_BITS-1:0] smem_rd_data_q;
    logic                               smem_owned_q;
    logic                               smem_port_busy_q;
    logic                               smem_acquire;

    tensor_core_cluster #(
        .CMD_DEPTH    (CMD_DEPTH),
        .SLOTS        (SLOTS),
        .ADMIT_DEPTH  (ADMIT_DEPTH),
        .TC_STALL_REPL(TC_STALL_REPL)
    ) u_tensor (
        .clk                 (clk),
        .rst_n               (rst_n),
        .disp_valid_q        (disp_valid_q),
        .disp_cmd_q          (disp_cmd_q),
        .rd_valid_q          (rd_valid_q),
        .rd_row_q            (rd_row_q),
        .zero_start          (zero_start),
        .smem_rd_data_q      (smem_rd_data_q),
        .smem_port_busy_q    (smem_port_busy_q),
        .full_q              (full_q),
        .size_q              (size_q),
        .pushes_q            (pushes_q),
        .drain_parity_valid_q(drain_parity_valid_q),
        .drain_parity_q      (drain_parity_q),
        .rd_data_valid_q     (rd_data_valid_q),
        .rd_data_q           (rd_data_q),
        .zero_busy_q         (zero_busy_q),
        .smem_rd_en          (smem_rd_en),
        .smem_rd_addr        (smem_rd_addr),
        .smem_req            (smem_req),
        .smem_owned_q        (smem_owned_q),
        .comp_valid          (comp_valid),
        .comp_warp           (comp_warp),
        .comp_op             (comp_op),
        .smem_acquire        (smem_acquire),
        .rd_stall            (rd_stall),
        .stall               (stall)
    );

    smem_unit #(
        // The write-network client shape for the engine edge (spec §5.7 /
        // §4.6.2): the engine's records ride the same network a SIMT store
        // does, so every bank write in the scratchpad is a delivered record.
        .ENG_WRITE_CLIENT(1'b1)
    ) u_smem (
        .clk                   (clk),
        .rst_n                 (rst_n),
        .fifo_push             (fifo_push),
        .fifo_entry            (fifo_entry),
        .fifo_full_q           (fifo_full_q),
        .fifo_size_q           (fifo_size_q),
        .wb_valid_q            (wb_valid_q),
        .wb_warp_q             (wb_warp_q),
        .wb_dest_q             (wb_dest_q),
        .wb_data_q             (wb_data_q),
        .wb_take               (wb_take),
        .strm_rd_en            (smem_rd_en),
        .strm_rd_addr          (smem_rd_addr),
        .strm_rd_data_q        (smem_rd_data_q),
        .strm_owned_q          (smem_owned_q),
        .strm_acquire          (smem_acquire),
        .strm_port_busy_q      (smem_port_busy_q),
        .eng_cl_en             (eng_cl_en),
        .eng_cl_rec            (eng_cl_rec),
        .eng_cl_mode           (eng_cl_mode),
        .eng_cl_value          (eng_cl_value),
        // The dedicated engine port group is unused in the client shape this
        // node instantiates (smem_unit's ENG_WRITE_CLIENT default).
        .eng_wr_en             (1'b0),
        .eng_wr_addr           ({smem_pkg::ADDR_W{1'b0}}),
        .eng_wr_mask           ({smem_pkg::BANKS{1'b0}}),
        .eng_wr_data           ({smem_pkg::BANK_ROW_BITS{1'b0}}),
        .eng_owned_q           (eng_owned_q),
        .eng_acquire           (eng_acquire),
        .eng_wr_port_busy_q    (eng_wr_port_busy_q),
        .completions_q         (completions_q),
        .store_path_quiescent_q(store_path_quiescent_q)
    );

endmodule
