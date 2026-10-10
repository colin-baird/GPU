// copy_mem_smem_cluster — the COPY PATH END TO END as one hierarchy node: the
// asynchronous global->SMEM copy engine (`copy_engine`, spec §2.7 / §4.6.2)
// wired to the two contracts it is the real producer of — the shared
// external-memory transport as its SECOND read client (`lsu_cluster`, and the
// `l1_cluster` face inside it, spec §5.3.4) and the scratchpad's ENGINE WRITE
// EDGE (`smem_unit` at ENG_WRITE_CLIENT = 1, spec §5.7).
//
// THE NODE CONTAINS NO LOGIC — it is wires only, in the `lsu_mem_cluster` /
// `tensor_smem_cluster` tradition. The one piece of arbitration the copy path
// needs lives one level down, in `l1_cluster`, where the transport is; nothing
// here selects, registers or gates anything. Its reasons to exist are those
// nodes' two:
//
//   1. It is the DUT for the composed testbench, and the first simulation in
//      which a CPASYNC descriptor's bytes actually travel Avalon -> transport
//      -> line buffers -> write network -> bank arrays. Each half's contract is
//      only meaningful against the neighbour that paces it: the engine's yield
//      decision IS the cache's staging decision, the engine's response pops ARE
//      the heads the cache leaves behind, and the engine's grant IS what the
//      scratchpad's store-pop gate reads. A read the mux dropped, a beat
//      captured under the wrong id, a group written to the wrong bank row and a
//      grant taken from under a draining SHST are all invisible to a cycle
//      count and all visible here.
//   2. It is the fit-probe unit (P31). The three members are separately probed
//      (P30 the engine, P27 the composed LSU, P14 the scratchpad); what only
//      the composition can measure is the cones reaching ACROSS those
//      boundaries — the formatter's rotate and record placement feeding the
//      write network's input rank through a real module boundary for the first
//      time, and the transport read slot's new 2:1 select.
//
// ---------------------------------------------------------------------
// WHAT IS CLOSED HERE, AND WHAT IS EXPORTED
//
// TWO EDGES ARE CLOSED between real units, and each was TB-driven until now:
//
//   TRANSPORT CLIENT (§5.3.4, timing_discipline.md row 24)
//     engine                    LSU / L1                     dir  contract
//     ------------------------  ---------------------------  ---  -----------
//     mem_rd_req_valid_q     -> copy_rd_req_valid_q          R    registered
//     mem_rd_req_addr_q      -> copy_rd_req_addr_q           R    request, the
//     mem_rd_req_id_q        -> copy_rd_req_id_q             R    FULL id
//     mem_rd_slot_staged     <- copy_rd_slot_staged          C    THE YIELD
//     mem_resp_valid_q/_id_q <- copy_resp_valid_q/_id_q      R    show-ahead
//     mem_resp_pop           -> copy_resp_pop                C    head + pop
//     fill_beat_*_q          <- copy_fill_beat_*_q           R    broadcast
//
//     THE YIELD WIRE IS THE LOAD-BEARING CONNECTION. `copy_rd_slot_staged`
//     reports the cache's STAGING decision this cycle — the term `l1_mshr`
//     flops into its request slot — so an engine that stages only while it
//     reads low can never present on the same cycle the cache does, and the
//     strict-cache-priority mux inside `l1_cluster` never actually drops a
//     request. That is what makes the read slot safe without a backward wire.
//     It is ALSO the exact information the sim's pre-flop
//     `next_read_request_staged()` peek carries, so the engine's registered
//     divergence D1 has no cycle-level content at this composition: the peek
//     is produced one boundary earlier, as `lsu_mem_if`'s AMBIGUITY 1 asks the
//     muxing cluster to do, and means the same thing at the same time.
//
//   SCRATCHPAD WRITE PORT (§5.7, row 25)
//     engine                    scratchpad                   dir  contract
//     ------------------------  ---------------------------  ---  -----------
//     eng_cl_en / _rec / _mode  eng_cl_en / _rec / _mode      C   the client
//       / _value             ->   / _value                        presentation
//     eng_owned_q            -> eng_owned_q                   R   the grant the
//                                                                 REQUESTER
//                                                                 holds
//     eng_acquire            -> eng_acquire                   C   the tie the
//                                                                 engine wins
//     eng_wr_port_busy_q     <- eng_wr_port_busy_q            R   read BEFORE
//                                                                 acquiring
//
//     The engine's exclusivity obligations — `eng_cl_en` only under the
//     committed grant, `eng_acquire` only against an idle write port — are
//     DISCHARGED here rather than assumed: the engine is what drives them and
//     its own gating is what proves both.
//
// EVERYTHING ELSE IS EXPORTED, because its producer or consumer lives outside
// this node (the dispatch shims and the issue side; TB-driven in standalone
// builds):
//
//   - the engine's DISPATCH ACCEPT (`cp_acc_*`), its FIFO OCCUPANCY, its
//     COMPLETION pulse and its writeback-stall FREEZE (`cp_stall`);
//   - the LSU's dispatch/operand-collect face, its writeback request, its
//     Avalon-MM master, its status group, and its §2.4 SHARED-MEMORY PUSH face
//     (which does NOT connect to the scratchpad's queue here — the AGU's
//     beat/meta record and `smem_fifo_entry_t` are different shapes and the
//     adapter is `smem_front`, not this node);
//   - the scratchpad's SIMT PUSH edge, its writeback edge, and its TENSOR
//     STREAMER read edge (no streamer in this node — the mirror of
//     `tensor_smem_cluster`, which exports the engine edge for the same
//     reason).
//
// FREEZE ASYMMETRY, inherited from both neighbours. `cp_stall` reaches only the
// COPY ENGINE. `smem_unit` is structurally exempt from the global
// writeback-stall freeze (spec §4.7's exemption bullet), and `lsu_cluster` has
// no freeze port at all — its producer spaces presentations instead. A node
// that synthesized one for either would lose queue entries.
//
// INPUT CONTRACTS, inherited verbatim and unguarded here (each an SVA
// obligation on this node's driver at settle):
//   - `cp_acc_valid_q` while `cp_fifo_full_q` is illegal, and the descriptor is
//     LEGAL by spec §2.7.2 with a row that fits the line-buffer file
//     (L <= 1924 bytes at the shipped geometry — `copy_engine`'s INPUT
//     CONTRACTS).
//   - `sm_fifo_push` while `sm_fifo_full_q`, and `sm_wb_take` while
//     `!sm_wb_valid_q`, are illegal; `sm_fifo_entry.active_mask` is non-zero.
//   - the LSU's `op_*_q` presentation and hold rules (`lsu_cluster`'s header).
//   - `sm_strm_acquire` only against a free read port, and `sm_strm_rd_en` only
//     under the streamer's grant — assumed here, since the streamer is absent.
//
// Package references are fully qualified in the port list and aliased via
// localparam in the body — no import statement survives the yosys default
// frontend (rtl_coding_standard.md § Imports).
module copy_mem_smem_cluster #(
    // Copy-engine command-FIFO depth (spec §4.6.2's copy_fifo_depth).
    parameter int unsigned COPY_FIFO_DEPTH = 16,
    // Lanes per warp (spec WARP_SIZE) and the two beat widths (§5.1 / §5.3).
    parameter int unsigned LANES           = 32,
    parameter int unsigned AGEN_BEAT_LANES = 8,
    parameter int unsigned BEAT_LANES      = 8,
    // Direct-mapped sets and the line geometry (§5.3).
    parameter int unsigned LINES           = 256,
    parameter int unsigned LINE_WORDS      = 32,
    parameter int unsigned WORD_W          = 32,
    parameter int unsigned NUM_MSHRS       = lsu_pkg::NUM_MSHRS,
    // §5.1's decoupling-FIFO depth.
    parameter int unsigned FIFO_ENTRIES    = 4,
    // Resident warps (§5.2.1) and the gather buffers each of them owns.
    parameter int unsigned NUM_WARPS       = lsu_pkg::NUM_WARPS,
    parameter int unsigned WARP_W          = lsu_pkg::WARP_W,
    parameter int unsigned ENTRIES         = 4,
    parameter int unsigned DEST_W          = 5,
    parameter int unsigned CLIENT_TAG_W    = 16,
    // Derived record widths on the exported shared-memory push face, as
    // `lsu_cluster` declares them (the port list needs them).
    parameter int unsigned BEAT_REC_W      = 2 * AGEN_BEAT_LANES * WORD_W,
    parameter int unsigned META_W          = LANES + 1 + 2 + 1 + DEST_W + WARP_W
) (
    input  logic                             clk,
    input  logic                             rst_n,

    // ---- §4.9.1 L1 flash invalidate in (REGISTERED forward, one cycle) ----
    // The grid barrier's release event, forwarded verbatim to the tag array's
    // valid vector (§5.3's RTL note: L1 validity is cleared by MECHANISMS —
    // kernel launch and `GBARRIER` release — never by an ISA operation). Pure
    // wire here.
    input  logic                                            flash_inv,

    // =====================================================================
    // Copy engine edges (`copy_engine`'s ports, unchanged)
    // =====================================================================

    // Backward control in (REGISTERED backward: the writeback arbiter's
    // registered stall, asserted = "this cycle is frozen"). Reaches the
    // ENGINE only — see FREEZE ASYMMETRY.
    input  logic                             cp_stall,

    // Descriptor accept in (REGISTERED forward — `copy_dispatch` owns the
    // producing boundary; TB-driven here). Illegal while `cp_fifo_full_q`.
    input  logic                             cp_acc_valid_q,
    input  logic [lsu_pkg::WARP_W-1:0]       cp_acc_warp_q,
    input  logic [31:0]                      cp_acc_g_q,
    input  logic [31:0]                      cp_acc_d_q,
    input  logic [31:0]                      cp_acc_s_q,
    input  logic [15:0]                      cp_acc_l_q,
    input  logic [11:0]                      cp_acc_r_q,
    input  logic [3:0]                       cp_acc_mode_q,

    // Command-queue occupancy out (REGISTERED forward: the scheduler's §4.3
    // copy-FIFO gate). `cp_fifo_pushes_q` WRAPS.
    output logic                             cp_fifo_full_q,
    output logic [$clog2(COPY_FIFO_DEPTH+1)-1:0] cp_fifo_size_q,
    output logic [$clog2(COPY_FIFO_DEPTH+1):0]   cp_fifo_pushes_q,

    // Completion out (REGISTERED forward, one pulse per retired descriptor, in
    // FIFO arrival order — spec §4.6.2's RTL obligation).
    output logic                             cp_comp_valid_q,
    output logic [lsu_pkg::WARP_W-1:0]       cp_comp_warp_q,

    // The §4.6.2 / §6.5 drain predicate out.
    output logic                             cp_busy_q,

    // =====================================================================
    // LSU edges (`lsu_cluster`'s ports, unchanged apart from the copy face,
    // which is closed inside this node)
    // =====================================================================

    // Dispatch / operand-collect face in (REGISTERED forward, PROVISIONAL).
    input  logic                             op_valid_q,
    input  logic [WARP_W-1:0]                op_warp_q,
    input  logic [DEST_W-1:0]                op_dest_q,
    input  logic                             op_is_store_q,
    input  logic                             op_is_shared_q,
    input  logic [1:0]                       op_size_q,
    input  logic                             op_signed_q,
    input  logic [LANES-1:0]                 op_mask_q,
    input  logic [WORD_W-1:0]                op_imm_q,
    input  logic [LANES*WORD_W-1:0]          op_base_q,
    input  logic [LANES*WORD_W-1:0]          op_stdata_q,
    output logic                             lsu_busy_q,

    // §2.4's shared-memory push face out (REGISTERED forward,
    // guaranteed-accept) with its occupancy back. TB-terminated: the absent
    // shared-memory front end owns both.
    output logic                             s_beat_push_q,
    output logic [BEAT_REC_W-1:0]            s_beat_data_q,
    output logic                             s_meta_push_q,
    output logic [META_W-1:0]                s_meta_data_q,
    input  logic                             s_entry_free_q,

    // Avalon-MM master (§5.6.1).
    output logic                             avl_read,
    output logic                             avl_write,
    output logic [lsu_pkg::ADDR_W-1:0]       avl_address,
    output logic [lsu_pkg::BURSTCOUNT_W-1:0] avl_burstcount,
    output logic [lsu_pkg::AVL_DATA_W-1:0]   avl_writedata,
    output logic [lsu_pkg::AVL_BE_W-1:0]     avl_byteenable,
    input  logic                             avl_waitrequest,
    input  logic                             avl_readdatavalid,
    input  logic [lsu_pkg::AVL_DATA_W-1:0]   avl_readdata,

    // Writeback request out (REGISTERED forward, HELD until `wbr_accept`).
    output logic                             wbr_valid_q,
    output logic [WARP_W-1:0]                wbr_warp_q,
    output logic [DEST_W-1:0]                wbr_dest_q,
    output logic [LANES-1:0]                 wbr_mask_q,
    output logic [LANES*WORD_W-1:0]          wbr_data_q,
    input  logic                             wbr_accept,

    // Status out (`lsu_cluster`'s group verbatim).
    output logic                             st_idle,
    output logic                             st_mem_transport_idle,
    output logic [$clog2(FIFO_ENTRIES+1)-1:0] st_fifo_count_q,
    output logic [$clog2(FIFO_ENTRIES+1):0]  st_fifo_pushes_q,
    output logic [3:0]                       st_l1_stall_q,
    output logic                             eret_valid_q,
    output logic [WARP_W-1:0]                eret_warp_q,
    output logic                             gxd_valid_q,
    output logic [WARP_W-1:0]                gxd_warp_q,

    // The transport's post-flop slot observable (§5.3.4), exported for the
    // harness: the shared read slot carries a claim this cycle, from EITHER
    // client. The engine's yield reads the cluster's `copy_rd_slot_staged`,
    // which is closed inside this node.
    output logic                             mem_rd_slot_staged,

    // =====================================================================
    // Closed-edge observables (zero-logic taps, no consumer in the design)
    // =====================================================================
    // The two edges this node closes are the whole reason it exists, and both
    // become invisible once closed. These pins carry them out — the
    // `tensor_smem_cluster` `smem_req` precedent: an observable exported so the
    // handshake it belongs to is interpretable at this boundary, and the thing
    // the arbitration SVAs are written on at settle. Each is a bare wire that
    // already exists; none is read inside the design.
    output logic                             obs_copy_rd_req_valid_q,
    output logic [lsu_pkg::MEM_ID_W-1:0]     obs_copy_rd_req_id_q,
    output logic                             obs_copy_rd_slot_staged,
    // The CACHE's own claim on the shared slot. Carried so the yield term --
    // a re-derivation of `l1_mshr`'s private staging expression -- can be
    // pinned to the flop it re-derives:
    // `obs_l1_rd_req_valid_q == $past(obs_copy_rd_slot_staged)`, checked every
    // cycle of every composed scenario.
    output logic                             obs_l1_rd_req_valid_q,
    output logic                             obs_copy_resp_valid_q,
    output logic [lsu_pkg::MEM_ID_W-1:0]     obs_copy_resp_id_q,
    output logic                             obs_copy_resp_pop,
    output logic                             obs_eng_cl_en,
    output logic                             obs_eng_owned_q,
    output logic                             obs_eng_acquire,
    output logic                             obs_eng_wr_port_busy_q,

    // =====================================================================
    // Scratchpad edges (`smem_unit`'s ports, unchanged)
    // =====================================================================

    // SIMT push edge in (REGISTERED forward: the AGU's flop outputs).
    // `sm_fifo_push` while `sm_fifo_full_q` is ILLEGAL.
    input  logic                             sm_fifo_push,
    input  smem_pkg::smem_fifo_entry_t       sm_fifo_entry,
    output logic                             sm_fifo_full_q,
    output logic [$clog2(smem_pkg::FIFO_DEPTH+1)-1:0] sm_fifo_size_q,

    // Writeback edge out (REGISTERED forward, loser-holds).
    output logic                             sm_wb_valid_q,
    output logic [smem_pkg::WARP_W-1:0]      sm_wb_warp_q,
    output logic [smem_pkg::DEST_W-1:0]      sm_wb_dest_q,
    output logic [smem_pkg::LANES*smem_pkg::WORD_W-1:0] sm_wb_data_q,
    input  logic                             sm_wb_take,

    // Tensor-streamer read edge (spec §5.7, row 21(a)). No streamer in this
    // node; the harness owns the whole group.
    input  logic                             sm_strm_rd_en,
    input  logic [smem_pkg::ADDR_W-1:0]      sm_strm_rd_addr,
    output logic [smem_pkg::BANK_ROW_BITS-1:0] sm_strm_rd_data_q,
    input  logic                             sm_strm_owned_q,
    input  logic                             sm_strm_acquire,
    output logic                             sm_strm_port_busy_q,

    // Completion accounting out (REGISTERED forward, WRAPS — `smem_unit`'s
    // contract verbatim): one count per completed SIMT shared-memory op, which
    // §4.3's SHLD reserved-writeback gate subtracts its issued total against.
    output logic [$clog2(smem_pkg::FIFO_DEPTH+1):0] sm_completions_q,

    // BARRIER-release visibility out (spec §5.7 Synchronization).
    output logic                             sm_store_path_quiescent_q
);

    // ---- the two closed edges ---------------------------------------------
    // Transport client (§5.3.4, row 24).
    logic                                    cp_rd_req_valid_q;
    logic [lsu_pkg::ADDR_W-1:0]              cp_rd_req_addr_q;
    logic [lsu_pkg::MEM_ID_W-1:0]            cp_rd_req_id_q;
    logic                                    cp_rd_slot_staged;
    logic                                    cp_cache_rd_req_valid_q;
    logic                                    cp_resp_valid_q;
    logic [lsu_pkg::MEM_ID_W-1:0]            cp_resp_id_q;
    logic [lsu_pkg::ADDR_W-1:0]              cp_resp_addr_q;
    logic                                    cp_resp_pop;
    logic                                    cp_fill_beat_valid_q;
    logic [lsu_pkg::MEM_ID_W-1:0]            cp_fill_beat_id_q;
    logic [$clog2(lsu_pkg::LINE_BEATS)-1:0]  cp_fill_beat_idx_q;
    logic [lsu_pkg::AVL_DATA_W-1:0]          cp_fill_beat_data_q;

    // Scratchpad write port (§5.7, row 25).
    logic                                    cp_eng_cl_en;
    logic [smem_pkg::BANKS*smem_pkg::WREC_W-1:0] cp_eng_cl_rec;
    logic [smem_pkg::BANK_SEL_W-1:0]         cp_eng_cl_mode;
    logic [smem_pkg::BANK_SEL_W-1:0]         cp_eng_cl_value;
    logic                                    cp_eng_owned_q;
    logic                                    cp_eng_acquire;
    logic                                    cp_eng_wr_port_busy_q;

    // Zero tie-offs for the unused dedicated engine write port (see the
    // instantiation comment for why these are named wires).
    logic [smem_pkg::ADDR_W-1:0]             eng_wr_addr_tie;
    logic [smem_pkg::BANKS-1:0]              eng_wr_mask_tie;
    logic [smem_pkg::BANK_ROW_BITS-1:0]      eng_wr_data_tie;
    assign eng_wr_addr_tie = '0;
    assign eng_wr_mask_tie = '0;
    assign eng_wr_data_tie = '0;

    // The response-metadata head's ADDRESS has NO CONSUMER TODAY: the engine
    // routes a response by its ID alone (the id IS the line-buffer slot), so
    // the address is an observable of the shared head and not an input of the
    // client. It is carried across the cluster face for the settle-time replay
    // and SVA collateral, which pairs completions with line addresses, and sunk
    // here in the transport's own idiom so the lint gate keeps its teeth
    // elsewhere.
    logic unused_resp_addr_sink;
    assign unused_resp_addr_sink = |cp_resp_addr_q;

    // ---- the observables (see the port group) -------------------------------
    assign obs_copy_rd_req_valid_q = cp_rd_req_valid_q;
    assign obs_copy_rd_req_id_q    = cp_rd_req_id_q;
    assign obs_copy_rd_slot_staged = cp_rd_slot_staged;
    assign obs_l1_rd_req_valid_q   = cp_cache_rd_req_valid_q;
    assign obs_copy_resp_valid_q   = cp_resp_valid_q;
    assign obs_copy_resp_id_q      = cp_resp_id_q;
    assign obs_copy_resp_pop       = cp_resp_pop;
    assign obs_eng_cl_en           = cp_eng_cl_en;
    assign obs_eng_owned_q         = cp_eng_owned_q;
    assign obs_eng_acquire         = cp_eng_acquire;
    assign obs_eng_wr_port_busy_q  = cp_eng_wr_port_busy_q;

    // =====================================================================
    // The copy engine (spec §2.7, §4.6.2)
    // =====================================================================
    copy_engine #(
        .FIFO_DEPTH (COPY_FIFO_DEPTH),
        // Dual-port banks (spec §5.7's shipped `shared_mem_dual_port`), so the
        // streamer's read grant and the engine's write grant are independent
        // and `strm_owned_q` folds away inside the engine.
        .SINGLE_PORT(1'b0)
    ) u_copy (
        .clk                (clk),
        .rst_n              (rst_n),
        .stall              (cp_stall),
        .acc_valid_q        (cp_acc_valid_q),
        .acc_warp_q         (cp_acc_warp_q),
        .acc_g_q            (cp_acc_g_q),
        .acc_d_q            (cp_acc_d_q),
        .acc_s_q            (cp_acc_s_q),
        .acc_l_q            (cp_acc_l_q),
        .acc_r_q            (cp_acc_r_q),
        .acc_mode_q         (cp_acc_mode_q),
        .fifo_full_q        (cp_fifo_full_q),
        .fifo_size_q        (cp_fifo_size_q),
        .fifo_pushes_q      (cp_fifo_pushes_q),
        .mem_rd_req_valid_q (cp_rd_req_valid_q),
        .mem_rd_req_addr_q  (cp_rd_req_addr_q),
        .mem_rd_req_id_q    (cp_rd_req_id_q),
        // THE YIELD: the cache's staging decision, one cycle ahead of the slot.
        .mem_rd_slot_staged (cp_rd_slot_staged),
        .mem_resp_valid_q   (cp_resp_valid_q),
        .mem_resp_id_q      (cp_resp_id_q),
        .mem_resp_pop       (cp_resp_pop),
        .fill_beat_valid_q  (cp_fill_beat_valid_q),
        .fill_beat_id_q     (cp_fill_beat_id_q),
        .fill_beat_idx_q    (cp_fill_beat_idx_q),
        .fill_beat_data_q   (cp_fill_beat_data_q),
        .eng_cl_en          (cp_eng_cl_en),
        .eng_cl_rec         (cp_eng_cl_rec),
        .eng_cl_mode        (cp_eng_cl_mode),
        .eng_cl_value       (cp_eng_cl_value),
        .eng_owned_q        (cp_eng_owned_q),
        .eng_acquire        (cp_eng_acquire),
        .eng_wr_port_busy_q (cp_eng_wr_port_busy_q),
        // No tensor streamer in this node; at dual-port banks the term folds to
        // a constant inside the engine (its `strm_owned_q` waiver).
        .strm_owned_q       (1'b0),
        .comp_valid_q       (cp_comp_valid_q),
        .comp_warp_q        (cp_comp_warp_q),
        .busy_q             (cp_busy_q)
    );

    // =====================================================================
    // The load/store unit and the L1 it owns (spec §5.1 – §5.3, §5.6)
    // =====================================================================
    lsu_cluster #(
        .LANES          (LANES),
        .AGEN_BEAT_LANES(AGEN_BEAT_LANES),
        .BEAT_LANES     (BEAT_LANES),
        .LINES          (LINES),
        .LINE_WORDS     (LINE_WORDS),
        .WORD_W         (WORD_W),
        .NUM_MSHRS      (NUM_MSHRS),
        .FIFO_ENTRIES   (FIFO_ENTRIES),
        .NUM_WARPS      (NUM_WARPS),
        .WARP_W         (WARP_W),
        .ENTRIES        (ENTRIES),
        .DEST_W         (DEST_W),
        .CLIENT_TAG_W   (CLIENT_TAG_W),
        .BEAT_REC_W     (BEAT_REC_W),
        .META_W         (META_W)
    ) u_lsu (
        .clk                   (clk),
        .rst_n                 (rst_n),
        .flash_inv             (flash_inv),
        .op_valid_q            (op_valid_q),
        .op_warp_q             (op_warp_q),
        .op_dest_q             (op_dest_q),
        .op_is_store_q         (op_is_store_q),
        .op_is_shared_q        (op_is_shared_q),
        .op_size_q             (op_size_q),
        .op_signed_q           (op_signed_q),
        .op_mask_q             (op_mask_q),
        .op_imm_q              (op_imm_q),
        .op_base_q             (op_base_q),
        .op_stdata_q           (op_stdata_q),
        .busy_q                (lsu_busy_q),
        .s_beat_push_q         (s_beat_push_q),
        .s_beat_data_q         (s_beat_data_q),
        .s_meta_push_q         (s_meta_push_q),
        .s_meta_data_q         (s_meta_data_q),
        .s_entry_free_q        (s_entry_free_q),
        .copy_rd_req_valid_q   (cp_rd_req_valid_q),
        .copy_rd_req_addr_q    (cp_rd_req_addr_q),
        .copy_rd_req_id_q      (cp_rd_req_id_q),
        .copy_rd_slot_staged   (cp_rd_slot_staged),
        .cache_rd_req_valid_q  (cp_cache_rd_req_valid_q),
        .copy_resp_valid_q     (cp_resp_valid_q),
        .copy_resp_id_q        (cp_resp_id_q),
        .copy_resp_addr_q      (cp_resp_addr_q),
        .copy_resp_pop         (cp_resp_pop),
        .copy_fill_beat_valid_q(cp_fill_beat_valid_q),
        .copy_fill_beat_id_q   (cp_fill_beat_id_q),
        .copy_fill_beat_idx_q  (cp_fill_beat_idx_q),
        .copy_fill_beat_data_q (cp_fill_beat_data_q),
        .avl_read              (avl_read),
        .avl_write             (avl_write),
        .avl_address           (avl_address),
        .avl_burstcount        (avl_burstcount),
        .avl_writedata         (avl_writedata),
        .avl_byteenable        (avl_byteenable),
        .avl_waitrequest       (avl_waitrequest),
        .avl_readdatavalid     (avl_readdatavalid),
        .avl_readdata          (avl_readdata),
        .wbr_valid_q           (wbr_valid_q),
        .wbr_warp_q            (wbr_warp_q),
        .wbr_dest_q            (wbr_dest_q),
        .wbr_mask_q            (wbr_mask_q),
        .wbr_data_q            (wbr_data_q),
        .wbr_accept            (wbr_accept),
        .st_idle               (st_idle),
        .st_mem_transport_idle (st_mem_transport_idle),
        .st_fifo_count_q       (st_fifo_count_q),
        .st_fifo_pushes_q      (st_fifo_pushes_q),
        .st_l1_stall_q         (st_l1_stall_q),
        .eret_valid_q          (eret_valid_q),
        .eret_warp_q           (eret_warp_q),
        .gxd_valid_q           (gxd_valid_q),
        .gxd_warp_q            (gxd_warp_q),
        .mem_rd_slot_staged    (mem_rd_slot_staged)
    );

    // =====================================================================
    // The scratchpad (spec §5.7)
    // =====================================================================
    smem_unit #(
        // The write-network client shape for the engine edge (spec §5.7 /
        // §4.6.2): the engine's records ride the same network a SIMT store
        // does, so every bank write in the scratchpad is a delivered record.
        .ENG_WRITE_CLIENT(1'b1)
    ) u_smem (
        .clk                   (clk),
        .rst_n                 (rst_n),
        .fifo_push             (sm_fifo_push),
        .fifo_entry            (sm_fifo_entry),
        .fifo_full_q           (sm_fifo_full_q),
        .fifo_size_q           (sm_fifo_size_q),
        .wb_valid_q            (sm_wb_valid_q),
        .wb_warp_q             (sm_wb_warp_q),
        .wb_dest_q             (sm_wb_dest_q),
        .wb_data_q             (sm_wb_data_q),
        .wb_take               (sm_wb_take),
        .strm_rd_en            (sm_strm_rd_en),
        .strm_rd_addr          (sm_strm_rd_addr),
        .strm_rd_data_q        (sm_strm_rd_data_q),
        .strm_owned_q          (sm_strm_owned_q),
        .strm_acquire          (sm_strm_acquire),
        .strm_port_busy_q      (sm_strm_port_busy_q),
        .eng_cl_en             (cp_eng_cl_en),
        .eng_cl_rec            (cp_eng_cl_rec),
        .eng_cl_mode           (cp_eng_cl_mode),
        .eng_cl_value          (cp_eng_cl_value),
        // The dedicated engine port group is unused in the client shape this
        // node instantiates (smem_unit's ENG_WRITE_CLIENT default). The
        // tie-offs are named wires rather than in-place replications: Quartus
        // mis-scopes a package-qualified replication count inside a port
        // expression (it created implicit nets for the parameters), which is
        // the multi-frontend class rule 2 guards against.
        .eng_wr_en             (1'b0),
        .eng_wr_addr           (eng_wr_addr_tie),
        .eng_wr_mask           (eng_wr_mask_tie),
        .eng_wr_data           (eng_wr_data_tie),
        .eng_owned_q           (cp_eng_owned_q),
        .eng_acquire           (cp_eng_acquire),
        .eng_wr_port_busy_q    (cp_eng_wr_port_busy_q),
        .completions_q         (sm_completions_q),
        .store_path_quiescent_q(sm_store_path_quiescent_q)
    );

endmodule
