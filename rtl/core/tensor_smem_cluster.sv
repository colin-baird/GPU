// tensor_smem_cluster: one tensor_core_cluster and one smem_unit with the §5.7 streamer read-port
// edge closed between them and every other port of both re-exported unchanged; no logic.
//
// Spec: §4.6.1 (streamer), §5.7 (read-port ownership), §4.7 (freeze exemption), §7.1 (TMEM).
//
// Sim mirror: TensorUnit and FunctionalTensorMemory (through tensor_core_cluster) with
// SharedMemoryUnit and its shared_mem_fifo_ (through smem_unit); the closed edge is
// timing_discipline.md row 21(a). A verification composition: sm_top closes the same edge
// itself, between tensor_core_cluster and copy_mem_smem_cluster.
//
// The closed edge (tensor side, smem side):
//   smem_rd_en, smem_rd_addr  ->  strm_rd_en, strm_rd_addr  COMBINATIONAL fwd, RAM address shape
//   smem_rd_data_q            <-  strm_rd_data_q            REGISTERED, the bank row a cycle later
//   smem_owned_q              ->  strm_owned_q              REGISTERED, the streamer's grant
//   smem_port_busy_q          <-  strm_port_busy_q          REGISTERED, read before acquiring
//   smem_acquire              ->  strm_acquire              COMBINATIONAL backward tie-break
// The two smem-side signals are functions of smem_unit's registers alone, so no combinational
// loop crosses the edge.
//
// Port groups:
//   tensor edges      tensor_core_cluster's ports, unchanged.
//   smem_req          the streamer's request level, a function of committed state; the
//                     scratchpad has no port for it, so it is re-exported as an observable.
//   scratchpad edges  smem_unit's ports, unchanged, with the engine edge in its write-client
//                     shape. Their input contracts are smem_unit's; strm_acquire / strm_rd_en
//                     legality is tensor_stage's (rtl/formal/tensor_stage_sva.sv
//                     p_acquire_shape, p_no_read_without_grant).
//   stall             the tensor half only: smem_unit is exempt from the freeze (§4.7).
//                     tensor_stage gates smem_rd_en and smem_acquire on it, and smem_bank_array
//                     holds rd_data_q while rd_en is low.
//
// Invariants:
//   1. smem_pkg and tensor_pkg agree on SIZE_WORDS, ADDR_W, BANKS and the warp-id width.
//
// Package references are fully qualified in the port list and aliased via localparam in the body
// (rtl_coding_standard.md § Imports).
module tensor_smem_cluster #(
    // Command-queue capacity: spec §4.6.1's tensor_fifo_depth.
    parameter int unsigned CMD_DEPTH   = tensor_pkg::TENSOR_FIFO_DEPTH,
    // Tile-pair slots: spec §4.6.1's tensor_stage_pair_slots. Must be >= 2.
    parameter int unsigned SLOTS       = tensor_pkg::TENSOR_STAGE_PAIR_SLOTS,
    // Admitted-but-not-started capacity; tensor_stage requires >= FILL_READS + 2.
    parameter int unsigned ADMIT_DEPTH = 12,
    // Freeze replicas on the tensor half's `stall`, fixed by tensor_core_cluster's TC_STALL_*
    // map: one per PE row, tensor_cmd_fe, tensor_stage's slice, tensor_seq, tensor_drain, and
    // two for tensor_mem.
    parameter int unsigned TC_STALL_REPL =
        tensor_pkg::TENSOR_ARRAY_DIM + 5 + (2 * SLOTS + 1)
) (
    input  logic                                      clk,
    input  logic                                      rst_n,

    // ==== Tensor cluster edges (tensor_core_cluster's ports, unchanged) ====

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

    // Backward control in (REGISTERED backward: the writeback arbiter's registered stall, high on
    // the frozen cycle). Reaches the tensor half only; this node carries the replica bank through
    // to tensor_core_cluster, which holds the map.
    input  logic [TC_STALL_REPL-1:0]                  stall,

    // ==== Scratchpad edges (smem_unit's ports, unchanged) ====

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
    // SIZE_WORDS, ADDR_W, BANKS and the warp-id width are restated in smem_pkg and tensor_pkg,
    // because a package may not reference another (rtl_coding_standard.md § Packages). Equal
    // BANKS gives equal bank-row widths, and the port connections below check those as well.
    // House static-assert idiom: a violated guard instantiates a module that does not exist.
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
