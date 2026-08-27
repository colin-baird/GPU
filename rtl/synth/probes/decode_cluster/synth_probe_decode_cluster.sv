// synth_probe_decode_cluster — standalone fit probe (P45) for the §4.2 front
// end's decode half: one `decode_cluster`, i.e. `decode_unit` (the flat
// instruction-word decode map, the pending slot and the `busy_q` backpressure
// bit) composed with `instr_buffer` (the eight shift-style per-warp FIFOs that
// present the two-deep head face), with every face driven from harness
// registers.
//
// This is the ONLY node in the tree whose input face is 66 bits and whose
// output face is 1,796 — one instruction word in, sixteen entry slots out —
// so the probe is deliberately capture-heavy: the thing being priced is the
// buffer's storage-plus-write-mux fabric and the decode map that feeds it, and
// both live on the output side of the netlist.
//
// WHAT THIS PROBE EXISTS TO ANSWER. Three things.
//
//   1. THE STORAGE, as a RULE rather than a measurement: M10K == 0,
//      MLAB == 0, DSP == 0, EXACTLY. The cluster instantiates no `rtl/prim/`
//      wrapper at all, and it is not supposed to: the buffer's
//      8 x 3 x 110 = 2,640 entry flops plus 24 valid bits are held in fabric
//      BY CONSTRUCTION, because the two-deep head face is read
//      COMBINATIONALLY by the issue stage on every cycle and every warp's
//      slot 0 and slot 1 are presented at once. That is exactly the shape a
//      RAM cannot serve — sixteen simultaneous reads with no address — so a
//      single M10K or MLAB appearing here means the fitter inferred a memory
//      behind the design's back, whose read semantics nothing in this unit
//      would satisfy. That is a rule-2 violation and the gate is RED.
//
//   2. THE TIMING, as a HARD gate — worst_setup_slack_ns >= 0 at 150 MHz
//      (6.667 ns, leaf-unit policy, standard effort). The honest prediction is
//      COMFORTABLE POSITIVE SLACK, and the prediction is part of the claim:
//      the decode map is a flat opcode dispatch roughly two LUT levels deep off
//      an already-registered instruction word, and the head face is `assign`-
//      only fan-out straight off flops with no combinational path from push,
//      pop or flush into it. If this unit is anywhere near the gate, something
//      about its structure is not what the source says it is. The watch list
//      of candidate lead families, with a schedule-free remedy named for each,
//      is pre-registered in expected.json.
//
//   3. THE FABRIC PRICE of the decode half, measured with no bracket, split
//      per entity so the two halves can be read apart in the fit report's
//      by-entity table. The buffer's price is a known quantity that only a fit
//      can confirm — 2,640 entry flops each behind a small write/shift mux —
//      while the decode map's own ALM is the number that decides whether a
//      lookup-ROM decoder could ever pay for itself against the cost of a new
//      primitive class. Predicting it before the run and letting the harvest
//      falsify the prediction is what makes that argument honest rather than
//      rhetorical.
//
// HARNESS SHAPE — the standing probe rules: shift-chain stimulus (one narrow
// control chain, one wide chain sliced disjointly across the two 32-bit input
// words), a `dont_merge` input re-rank so the launches are parallel and freely
// placeable, a direct output capture rank with zero logic levels off the DUT
// pins, and a two-level XOR fold a cycle later. EVERY output of the cluster
// enters the capture rank — both head faces in full, both valid vectors,
// `ib_full_q`, `busy_q` and the three NEXT-STATE fetch-scan exports
// (`ib_occ_d`, `dq_oh_d`, `pend_oh_d`) — so no pin is trimmable and no gate
// can read zero for the wrong reason.
//
// THE FETCH-SCAN EXPORTS ARE NOW LOGIC, NOT FAN-OUT, and capturing them is
// therefore load-bearing rather than tidy. `ib_occ_d` is the buffer's
// next-state valid array, so it carries the whole push/pop/flush select
// network; `dq_oh_d` and `pend_oh_d` are decode's next-state staging
// one-hots. Their real consumer is the fetch stage's registered eligibility
// precompute, one adaptive-LUT level past this pin, so a capture rank
// standing directly on them is the closest honest stand-in this node can
// offer — and leaving them dangling would let the fitter trim the network the
// machine really pays for.
//
// The backward inputs (`hd_pop`, `rdr_oh_q`) are driven from harness
// registers. That is the honest stand-in: their real producers present them
// from registered state — the scheduler's issue decision and the front-end
// boundary's redirect rank — and the composed node is where they are measured
// at their real sources. `fd_live` is driven as its own parallel launch
// beside `fd_valid_q`, which is what its producer does: it is the doom mask,
// one level off the same register.
//
// THE §8 MAINTENANCE PORTS ARE PART OF THE PRICE. The buffer keeps three
// pending bits beside every entry it holds and maintains them from the
// scoreboard's set and clear ports (`instr_buffer`'s header), so the probe
// drives all three sources — the committed plane on the wide chain, the two
// narrow ports on the control chain — and captures both exported faces. The
// plane read is the unit's only indexed read and it lands on a flop input, so
// pricing it here is pricing it where it lives.
//
// `hd_pop` off a shift chain sets several bits at once, which the machine
// never does but the buffer explicitly permits. That is deliberate: it puts
// every warp's shift and write-select network in play on the same cycle, which
// is the widest the write side can ever be. `rdr_oh_q` and `fd_oh_q` come off
// the same chain and are likewise not constrained to one hot: the DUT reads
// each of them per warp as an AND against its own slot one-hot, so a
// multi-bit vector only widens the cones the probe is pricing.
module synth_probe_decode_cluster (
    input  logic clk,
    input  logic rst_n,
    input  logic din,
    output logic dout
);

    // ---- geometry ----------------------------------------------------------
    // The shipped default shape, and the same head-face geometry the issue
    // probes use: a mismatch would make the two sides' numbers incomparable
    // and would price a face that does not exist.
    localparam int unsigned NW       = issue_pkg::NUM_WARPS;      // 8
    localparam int unsigned WARP_W   = issue_pkg::WARP_W;         // 3
    localparam int unsigned IB_W     = issue_pkg::IB_ENTRY_W;     // 110
    localparam int unsigned PD_W     = issue_pkg::IB_PEND_W;      // 3
    localparam int unsigned DEST_W   = issue_pkg::DEST_W;         // 5
    localparam int unsigned NUM_REGS = issue_pkg::NUM_REGS;       // 32
    localparam int unsigned IB_DEPTH = 3;                         // §4.2 default

    // ---- narrow stimulus: one control chain, disjoint slices per field -----
    localparam int unsigned F_FDW   = 0;
    localparam int unsigned F_FDOH  = F_FDW + WARP_W;
    localparam int unsigned F_POP   = F_FDOH + NW;
    localparam int unsigned F_RDROH = F_POP + NW;
    // The §8 scoreboard ports the buffers maintain their per-entry pending
    // bits from: the arbiter's committed-writeback clear and the issue
    // stage's set face delayed one cycle, both narrow and both registered at
    // their real producers.
    localparam int unsigned F_CMTW  = F_RDROH + NW;
    localparam int unsigned F_CMTD  = F_CMTW + WARP_W;
    localparam int unsigned F_SPW   = F_CMTD + DEST_W;
    localparam int unsigned F_SPR   = F_SPW  + WARP_W;
    localparam int unsigned CTRL_W  = F_SPR  + DEST_W;            // 43

    logic [CTRL_W-1:0] ctrl_q;

    // The single-bit faces launch in PARALLEL off the chain: each is its own
    // flop with a distinct D-function, never a chain member, so a valid and
    // the payload it qualifies are independently placeable.
    logic fd_valid_q;
    logic fd_live_q;
    logic cmt_v_q;
    logic set_prev_v_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ctrl_q       <= '0;
            fd_valid_q   <= 1'b0;
            fd_live_q    <= 1'b0;
            cmt_v_q      <= 1'b0;
            set_prev_v_q <= 1'b0;
        end else begin
            ctrl_q       <= {ctrl_q[CTRL_W-2:0], din};
            fd_valid_q   <= ctrl_q[1] ^ din;
            fd_live_q    <= ctrl_q[5] ^ din;
            cmt_v_q      <= ctrl_q[7] ^ din;
            set_prev_v_q <= ctrl_q[9] ^ din;
        end
    end

    // ---- wide stimulus: one chain, disjoint slices per word ----------------
    // The PC and the instruction word ride DISJOINT slices rather than one
    // replicated body: they are independent 32-bit stimuli in the machine (the
    // PC is copied into the entry untouched, the instruction word feeds the
    // whole decode map), and sharing bits between them would let the fitter
    // collapse cones that are genuinely separate.
    localparam int unsigned D_PC    = 0;
    localparam int unsigned D_INSTR = D_PC + 32;                  // 32
    // The committed §8 pending plane. It is the buffer's ONE indexed read
    // (`instr_buffer`'s header) and it is wide, so it rides the wide chain
    // in its own slice — its real producer, the scoreboard's plane register,
    // is a rank of freely placeable flops exactly like the input re-rank.
    localparam int unsigned D_PEND  = D_INSTR + 32;               // 64
    localparam int unsigned DATA_W  = D_PEND + NW * NUM_REGS;     // 320

    logic [DATA_W-1:0] data_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            data_q <= '0;
        end else begin
            data_q <= {data_q[DATA_W-2:0], ctrl_q[CTRL_W-1]};
        end
    end

    // ---- the input re-rank: parallel, freely placeable ---------------------
    // dont_merge is LOAD-BEARING: rank bit i and chain bit i+1 share the same
    // D-input, so without it the fitter merges the rank back into the chain
    // and the DUT launches from mid-chain flops whose placement is pinned by
    // the chain. The real launches — the fetch stage's output register and the
    // scheduler's and ALU's own resolve ranks — are all freely placeable.
    (* dont_merge *) logic [CTRL_W-1:0] ctrl_r_q;
    (* dont_merge *) logic [DATA_W-1:0] data_r_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ctrl_r_q <= '0;
            data_r_q <= '0;
        end else begin
            ctrl_r_q <= ctrl_q;
            data_r_q <= data_q;
        end
    end

    // ---- DUT ---------------------------------------------------------------
    logic                  busy_q;
    logic [NW-1:0]         hd0_valid_q;
    logic [NW*IB_W-1:0]    hd0_entry_q;
    logic [NW-1:0]         hd1_valid_q;
    logic [NW*IB_W-1:0]    hd1_entry_q;
    logic [NW-1:0]         ib_full_q;
    logic [NW-1:0][IB_DEPTH-1:0] ib_occ_d;
    logic [NW-1:0]         dq_oh_d;
    logic [NW-1:0]         pend_oh_d;
    logic [NW*PD_W-1:0]    hd0_pend_q;
    logic [NW*PD_W-1:0]    hd1_pend_q;

    logic [NW-1:0][NUM_REGS-1:0] pending_in;
    assign pending_in = data_r_q[D_PEND +: NW * NUM_REGS];

    decode_cluster #(
        .NUM_WARPS   (NW),
        .WARP_W      (WARP_W),
        .IB_DEPTH    (IB_DEPTH)
    ) u_dut (
        .clk         (clk),
        .rst_n       (rst_n),
        .fd_valid_q  (fd_valid_q),
        .fd_live     (fd_live_q),
        .fd_oh_q     (ctrl_r_q[F_FDOH +: NW]),
        .fd_warp_q   (ctrl_r_q[F_FDW +: WARP_W]),
        .fd_pc_q     (data_r_q[D_PC    +: 32]),
        .fd_instr_q  (data_r_q[D_INSTR +: 32]),
        .pending_q   (pending_in),
        .cmt_valid_q (cmt_v_q),
        .cmt_warp_q  (ctrl_r_q[F_CMTW +: WARP_W]),
        .cmt_dest_q  (ctrl_r_q[F_CMTD +: DEST_W]),
        .set_prev_valid_q (set_prev_v_q),
        .set_prev_warp_q  (ctrl_r_q[F_SPW +: WARP_W]),
        .set_prev_reg_q   (ctrl_r_q[F_SPR +: DEST_W]),
        .busy_q      (busy_q),
        .hd0_valid_q (hd0_valid_q),
        .hd0_entry_q (hd0_entry_q),
        .hd1_valid_q (hd1_valid_q),
        .hd1_entry_q (hd1_entry_q),
        .hd0_pend_q  (hd0_pend_q),
        .hd1_pend_q  (hd1_pend_q),
        .ib_full_q   (ib_full_q),
        .ib_occ_d    (ib_occ_d),
        .dq_oh_d     (dq_oh_d),
        .pend_oh_d   (pend_oh_d),
        .hd_pop      (ctrl_r_q[F_POP +: NW]),
        .rdr_oh_q    (ctrl_r_q[F_RDROH +: NW])
    );

    // ---- output capture rank -----------------------------------------------
    // EVERY output of the cluster, captured DIRECTLY with zero logic levels off
    // the pins. The head face's capture stands exactly where the scheduler's
    // eligibility conjunction reads it, and `ib_full_q`'s where the fetch
    // scan's occupancy read stands. A reduction tree hung straight on the head
    // face would add XOR levels no real consumer pays and would report them as
    // the buffer's timing.
    localparam int unsigned CAP_W = 1                // busy_q
                                  + NW               // hd0_valid_q
                                  + NW * IB_W        // hd0_entry_q
                                  + NW               // hd1_valid_q
                                  + NW * IB_W        // hd1_entry_q
                                  + NW               // ib_full_q
                                  + NW * IB_DEPTH    // ib_occ_d
                                  + NW               // dq_oh_d
                                  + NW               // pend_oh_d
                                  + 2 * NW * PD_W;   // the two pend faces
    logic [CAP_W-1:0] out_cap_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            out_cap_q <= '0;
        end else begin
            out_cap_q <= {busy_q,
                          hd0_valid_q, hd0_entry_q,
                          hd1_valid_q, hd1_entry_q,
                          ib_full_q, ib_occ_d, dq_oh_d, pend_oh_d,
                          hd0_pend_q, hd1_pend_q};
        end
    end

    // ---- output fold -------------------------------------------------------
    // 16 parts rather than eight: the capture rank is ~1.8 K bits, almost all
    // of it the two head faces, and a 16-way first level keeps each part's XOR
    // tree at the depth the narrower probes' parts have. That matters more
    // here than anywhere: the DUT is predicted to have comfortable slack, so
    // an under-parted fold would make the harness's own reduction the reported
    // critical path and hide the number this probe exists to take.
    localparam int unsigned FOLD_PARTS  = 16;
    localparam int unsigned FOLD_PART_W = (CAP_W + FOLD_PARTS - 1)
                                          / FOLD_PARTS;
    localparam int unsigned FOLD_PAD_W  = FOLD_PARTS * FOLD_PART_W;

    logic [FOLD_PAD_W-1:0] fold_src;
    assign fold_src = {{(FOLD_PAD_W - CAP_W){1'b0}}, out_cap_q};

    logic [FOLD_PARTS-1:0] fold_p_q;
    logic                  fold_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            fold_p_q <= '0;
            fold_q   <= 1'b0;
        end else begin
            for (int unsigned k = 0; k < FOLD_PARTS; k++) begin
                fold_p_q[k] <= ^fold_src[k*FOLD_PART_W +: FOLD_PART_W];
            end
            fold_q <= ^fold_p_q;
        end
    end

    assign dout = fold_q;

endmodule
