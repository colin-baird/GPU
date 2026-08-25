// tensor_mem — the SM-global Tensor Memory unit (spec §7.1): TMEM_COLS = 32
// columns ("banks" in the sim/spec vocabulary) of INT32 accumulators over
// TMEM_ROWS rows, plus the accumulate read-modify-write datapath that applies
// the tensor array's output rows (§4.6.1) and the TMEMRD read port.
//
// Sim mirror: FunctionalTensorMemory (architectural state and clamp rules) and
// TensorUnit's completion timing (tmma_completion_offset() =
// array_dim + array_latency() + tmem_rmw_pipeline_depth). The array
// (rtl/core/tensor_array.sv) commits a tile's last output row at S+52; this
// unit presents that row's TMEM write — and fires the op's completion —
// TMEM_RMW_PIPE cycles later at S+55, the same cycle the model computes.
// This unit's own term, TMEM_RMW_PIPE, is what the cross-check against the
// sim pins.
//
// ---------------------------------------------------------------------
// Row-parity banking (spec §7.1)
//
// TMMA is `+=`, so each output row costs 1R + 1W — the entire port budget of
// a simple-dual-port BRAM — leaving TMEMRD portless. Each column is therefore
// two TMEM_ROWS/2 x 32 prim_ram_sdp slices: row bit 0 selects the PHYSICAL ROW
// PARITY slice, row bits [8:1] are the slice address. (These physical parities
// are NOT §9.1's software "accumulator parities" — see tensor_pkg.) A TMMA
// drain walks consecutive rows one per cycle, so the accumulate read strictly
// alternates slices, and the odd RMW depth puts the RMW's own read and write on
// opposite slices in every cycle: the accumulate path never contends with
// itself, and each slice carries exactly 1R + 1W.
//
// TMEMRD arbitrates for the read port of its row's parity and LOSES to the
// accumulate read (`rd_stall`) — a fixed-cadence systolic array has no
// backpressure path. In an integrated machine that arbitration never fires,
// because the §4.3 TMEMRD parity issue-gate holds a colliding TMEMRD out of
// issue two cycles earlier. **That gate's two-ahead drain-parity status is
// published by the ORCHESTRATOR from its stream counters, not by this unit**:
// tensor_mem sees rows only as they arrive and cannot honestly look ahead. The
// arbiter here is defense-in-depth, and "gate-obeying TMEMRD traffic never sees
// rd_stall" is a standing cluster-level invariant.
//
// ---------------------------------------------------------------------
// Port contract
//
//   - Every forward input is REGISTERED forward (the producer's flop outputs),
//     sampled on ACCEPTED cycles only. Acceptance predicates:
//         accumulate beat : acc_valid_q && !stall[0]
//         overwrite       : ovw_valid_q && !stall[1]
//         TMEMRD request  : rd_valid_q  && !rd_stall && !stall[1]
//     `rd_stall` reports the port conflict alone; the global freeze is not
//     folded into it, exactly as the accumulate port has no stall wire at all
//     (the producer freezes itself on the same `stall`).
//   - `stall` is the REGISTERED backward global writeback freeze — the
//     arbiter's registered stall, high on the frozen cycle itself — arriving
//     as TWO identical replicas. Every register in this unit CE-gates on a
//     tick enable derived from one of them, and every RAM `wen`/`ren` is
//     gated with it, so a frozen cycle accepts nothing, writes nothing, and
//     re-evaluates identically after release. The two replicas split the
//     unit's registers into halves of roughly equal mass, so neither driver
//     carries the whole unit's clock-enable load: replica 0 gates the
//     accumulate RMW pipeline — its valid chain, its metadata and addend
//     pipes, the capture rank and the sum rank — and the accumulate port's
//     fire terms; replica 1 gates the overwrite port, the zero sweep and the
//     TMEMRD return path with theirs. No register reads both, and both carry
//     the same bit on every cycle, so the split is physical only. The freeze
//     is correctness-critical rather than cosmetic: on a frozen cycle
//     tensor_array HOLDS out_row_valid_q high, so an unfrozen tensor_mem
//     would accumulate the same row twice.
//   - Completion pulses (acc_commit_valid_q / acc_commit_last_q /
//     ovw_commit_valid_q) fire the cycle the corresponding write is PRESENTED,
//     which is the uniform completion rule of §4.6.1. They fire for a
//     row-clamped op too — the write is dropped, but the op still completes
//     (FunctionalTensorMemory drops the effect, the orchestrator still retires
//     the entry). On a frozen cycle the pulse HOLDS while the write is
//     suppressed, so the consumer — frozen by the same wire — sees exactly one
//     accepted commit cycle.
//
// Driver contract (checked as SVA ASSUMPTIONS in rtl/formal/tensor_mem_sva.sv,
// never as logic — the orchestrator's strict FIFO ordering guarantees them):
//   - An overwrite never overlaps an in-flight accumulate RMW to any row (a
//     TMEMLD/TMEMZ starts only after every prior FIFO op has completed, §4.6.1).
//   - No accumulate / overwrite / TMEMRD traffic while zero_busy_q: the sweep
//     owns the write ports and writes every slice address, so a concurrent
//     read would be a same-address read-during-write, which the M10K leaves
//     UNDEFINED (prim_ram_sdp artifact 4, spec §7.1 UNPREDICTABLE).
//   - A TMEMRD never targets a row with an accumulate/overwrite write in
//     flight to it (same UNPREDICTABLE same-row R+W case).
//   - A stalled TMEMRD request is held stable until accepted.
//
// ---------------------------------------------------------------------
// Why the slices are instantiated with OUTPUT_REG = 0
//
// prim_ram_sdp's internal read pipeline has NO clock enable. With OUTPUT_REG=1
// its second stage advances on every real edge, so a read accepted at t
// presents its data during exactly one real cycle t+2 — but a consumer frozen
// by `stall` at t+2 lives in logical time and would read t+2's port one real
// cycle later, by which point a read accepted at t+1 (back-to-back reads are
// the steady state of a drain) has already pushed its data through. The datum
// would be silently lost. With OUTPUT_REG=0 the wrapper's only read state
// (rd_s1_q) updates ONLY when `ren` is high, and `ren` is gated by !stall — so
// the RAM freezes with the unit — and the unit's own CE-gated capture register
// below supplies the second read stage. Architecturally nothing moves: the
// capture flop IS §4.6.1's "RAM q registered (c1)" stage, the RMW depth stays
// exactly TMEM_RMW_PIPE = 3, and TMEMRD data still lands 2 accepted cycles
// after its grant. Physically one register moves out of the M10K's output
// register into fabric (the block count is unchanged; SYNTH-PENDING).
//
// Package references are fully qualified in the port list and aliased via
// localparam in the body — no import statement survives the yosys default
// frontend (rtl_coding_standard.md § Imports).
module tensor_mem (
    input  logic                                       clk,
    input  logic                                       rst_n,

    // Accumulate stream in (REGISTERED forward: tensor_array's output rows,
    // with the absolute effective row and the LO/HI column half supplied by
    // the orchestrator from the in-flight TMMA's descriptor).
    input  logic                                       acc_valid_q,
    input  logic [tensor_pkg::TMEM_ROW_W-1:0]          acc_row_q,
    input  logic                                       acc_half_q,   // 0: cols 0-15
    input  logic                                       acc_last_q,
    input  logic [tensor_pkg::TENSOR_OUT_ROW_BITS-1:0] acc_data_q,

    // Overwrite port in (REGISTERED forward: TMEMZ zeros, TMEMLD's SMEM row).
    input  logic                                       ovw_valid_q,
    input  logic [tensor_pkg::TMEM_ROW_W-1:0]          ovw_row_q,
    input  logic [tensor_pkg::TMEM_FULL_ROW_BITS-1:0]  ovw_data_q,

    // TMEMRD request in (REGISTERED forward; denied by rd_stall below).
    input  logic                                       rd_valid_q,
    input  logic [tensor_pkg::TMEM_ROW_W-1:0]          rd_row_q,

    // Zero sweep start (REGISTERED forward pulse: §6.6 CTRL.RESET /
    // kernel-launch hook).
    input  logic                                       zero_start,

    // TMEMRD data out (REGISTERED forward, 2 accepted cycles after the grant).
    output logic                                       rd_data_valid_q,
    output logic [tensor_pkg::TMEM_FULL_ROW_BITS-1:0]  rd_data_q,

    // Completion pulses out (REGISTERED forward; the source for the future
    // scoreboard's backward outstanding-tensor decrement).
    output logic                                       acc_commit_valid_q,
    output logic                                       acc_commit_last_q,
    output logic                                       ovw_commit_valid_q,

    // Zero sweep status out (REGISTERED forward).
    output logic                                       zero_busy_q,

    // Backward control out (COMBINATIONAL: producer = this unit's port
    // arbiter, consumer = the TMEMRD requester, which holds and retries).
    output logic                                       rd_stall,

    // Backward control in (REGISTERED backward: producer = the writeback
    // arbiter's registered stall, routed through the orchestrator; asserted
    // = "this cycle is frozen", consumer = every register in this unit). Two
    // replicas carrying the same bit; the header states which half each gates.
    input  logic [1:0]                                 stall
);

    localparam int COLS        = tensor_pkg::TMEM_COLS;            // 32
    localparam int HALF        = tensor_pkg::TENSOR_ARRAY_DIM;     // 16
    localparam int ACC_W       = tensor_pkg::TENSOR_ACC_W;         // 32
    localparam int ROW_W       = tensor_pkg::TMEM_ROW_W;           // 12
    localparam int RMW         = tensor_pkg::TMEM_RMW_PIPE;        // 3
    localparam int SLICE_DEPTH = tensor_pkg::TMEM_ROWS / 2;        // 256
    localparam int SLICE_AW    = 8;                                // $clog2(256)
    localparam int FULL_BITS   = tensor_pkg::TMEM_FULL_ROW_BITS;   // 1024
    localparam int HALF_BITS   = tensor_pkg::TENSOR_OUT_ROW_BITS;  // 512
    localparam int META_W      = ROW_W + 2;                        // row, half, last

    // The freeze, split across the unit's two register halves (header).
    logic tick_en_acc;
    logic tick_en_mov;
    assign tick_en_acc = !stall[0];
    assign tick_en_mov = !stall[1];

    // ---- row decode -------------------------------------------------------
    // row[0] = physical parity, row[SLICE_AW:1] = slice address, and anything
    // above is out of range: spec §7.1 clamps by dropping writes and returning
    // zero for reads (the 12-bit imm12 row index spans 4096 rows, TMEM has 512).
    logic                acc_clamp;
    logic                acc_par;
    logic [SLICE_AW-1:0] acc_raddr;
    assign acc_clamp = |acc_row_q[ROW_W-1:SLICE_AW+1];
    assign acc_par   = acc_row_q[0];
    assign acc_raddr = acc_row_q[SLICE_AW:1];

    logic                rd_clamp;
    logic                rd_par;
    logic [SLICE_AW-1:0] rd_raddr;
    assign rd_clamp = |rd_row_q[ROW_W-1:SLICE_AW+1];
    assign rd_par   = rd_row_q[0];
    assign rd_raddr = rd_row_q[SLICE_AW:1];

    // ---- read-port arbitration (spec §7.1: TMEMRD loses) ------------------
    // The accumulate read is the port demand of THIS cycle; a clamped beat
    // performs no read and so blocks nothing (strictly more permissive than
    // the §4.3 issue gate, which is clamp-blind — gate-obeying traffic is
    // unaffected either way).
    // A clamped TMEMRD needs no port either — it returns zeros — but it still
    // arbitrates, keeping rd_stall exactly the clamp-blind expression the §4.3
    // issue gate reasons about. Denying a read that would not have used the
    // port is conservative and costs a retry, never correctness.
    logic acc_read_active;
    logic acc_ren_fire;
    logic rd_grant;
    logic rd_ren_fire;
    assign acc_read_active = acc_valid_q && !acc_clamp;
    assign acc_ren_fire    = acc_read_active && tick_en_acc;
    assign rd_stall        = rd_valid_q && acc_read_active && (acc_par == rd_par);
    assign rd_grant        = rd_valid_q && !rd_stall && tick_en_mov;
    assign rd_ren_fire     = rd_grant && !rd_clamp;

    // ---- slice storage ----------------------------------------------------
    logic [COLS-1:0]      ren_mask   [2];
    logic [COLS-1:0]      wen_mask   [2];
    logic [SLICE_AW-1:0]  raddr_sel  [2];
    logic [SLICE_AW-1:0]  waddr_sel  [2];
    logic [FULL_BITS-1:0] slice_rdata[2];
    logic [FULL_BITS-1:0] w_data;

    // genvars declared outside the loop headers: Quartus Lite rejects the
    // inline form (multi-frontend subset rule).
    genvar gp;
    genvar gc;
    generate
    for (gp = 0; gp < 2; gp++) begin : g_parity
        for (gc = 0; gc < COLS; gc++) begin : g_col
            prim_ram_sdp #(
                .WIDTH     (ACC_W),
                .DEPTH     (SLICE_DEPTH),
                .OUTPUT_REG(0)              // see the header: freeze discipline
            ) u_slice (
                .clk    (clk),
                .wen    (wen_mask[gp][gc]),
                .waddr  (waddr_sel[gp]),
                .wdata  (w_data[gc*ACC_W +: ACC_W]),
                .ren    (ren_mask[gp][gc]),
                .raddr  (raddr_sel[gp]),
                .rdata_q(slice_rdata[gp][gc*ACC_W +: ACC_W])
            );
        end
    end
    endgenerate

    // Column masks: an accumulate beat touches one 16-column half, everything
    // else touches the whole row.
    logic [COLS-1:0] acc_col_mask;
    assign acc_col_mask = acc_half_q ? {{HALF{1'b1}}, {HALF{1'b0}}}
                                     : {{HALF{1'b0}}, {HALF{1'b1}}};

    logic [1:0] acc_par_oh;
    logic [1:0] rd_par_oh;
    assign acc_par_oh = acc_par ? 2'b10 : 2'b01;
    assign rd_par_oh  = rd_par  ? 2'b10 : 2'b01;

    // Read ports. A granted TMEMRD and the accumulate read never target the
    // same parity (that is exactly what rd_stall denies), so the two arms
    // below are mutually exclusive per slice.
    always_comb begin
        for (int p = 0; p < 2; p++) begin
            ren_mask[p]  = '0;
            raddr_sel[p] = acc_raddr;
            if (acc_ren_fire && acc_par_oh[p]) begin
                ren_mask[p] = acc_col_mask;
            end
            if (rd_ren_fire && rd_par_oh[p]) begin
                ren_mask[p]  = {COLS{1'b1}};
                raddr_sel[p] = rd_raddr;
            end
        end
    end

    // ---- accumulate RMW pipeline (depth TMEM_RMW_PIPE) --------------------
    // c0: beat accepted, read address presented (above)
    // c1: slice data available, captured
    // c2: 16 wrapping-INT32 adds, sum registered
    // c3: write presented, completion fires
    //
    // Consecutive beats pipeline one per cycle. Chained accumulates into the
    // SAME row are safe without any interlock: a row recurs no sooner than the
    // array's 16-cycle tile cadence, far beyond the depth-3 pipe, so the later
    // beat's read is accepted strictly after the earlier beat's write (the
    // wrapper guarantees a write is visible to every LATER accepted read).
    logic [RMW-1:0] acc_vld_q;   // [0] live in c1, [1] in c2, [2] in c3
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            acc_vld_q <= '0;
        end else if (tick_en_acc) begin
            acc_vld_q <= {acc_vld_q[RMW-2:0], acc_valid_q};
        end
    end

    // Beat metadata rides the same depth. The c1 tap selects the captured
    // slice/half; the c3 tap addresses the write and carries `last`.
    logic [META_W-1:0] meta_in;
    logic [META_W-1:0] meta_d1;
    logic [META_W-1:0] meta_d3;
    assign meta_in = {acc_last_q, acc_half_q, acc_row_q};
    pipe_delay #(
        .WIDTH(META_W),
        .DEPTH(1)
    ) u_meta_c1 (
        .clk(clk),
        .en (tick_en_acc),
        .d  (meta_in),
        .q  (meta_d1)
    );
    pipe_delay #(
        .WIDTH(META_W),
        .DEPTH(RMW - 1)
    ) u_meta_c3 (
        .clk(clk),
        .en (tick_en_acc),
        .d  (meta_d1),
        .q  (meta_d3)
    );

    logic                m1_par;
    logic                m1_half;
    assign m1_par  = meta_d1[0];
    assign m1_half = meta_d1[ROW_W];

    logic [ROW_W-1:0]    m3_row;
    logic                m3_half;
    logic                m3_last;
    logic                m3_clamp;
    logic [SLICE_AW-1:0] m3_waddr;
    logic [1:0]          m3_par_oh;
    assign m3_row    = meta_d3[ROW_W-1:0];
    assign m3_half   = meta_d3[ROW_W];
    assign m3_last   = meta_d3[ROW_W+1];
    assign m3_clamp  = |m3_row[ROW_W-1:SLICE_AW+1];
    assign m3_waddr  = m3_row[SLICE_AW:1];
    assign m3_par_oh = m3_row[0] ? 2'b10 : 2'b01;

    // The beat's addend rides to c2 alongside.
    logic [HALF_BITS-1:0] acc_data_d2;
    pipe_delay #(
        .WIDTH(HALF_BITS),
        .DEPTH(RMW - 1)
    ) u_acc_data (
        .clk(clk),
        .en (tick_en_acc),
        .d  (acc_data_q),
        .q  (acc_data_d2)
    );

    // c1 capture: the unit-owned read register (see the OUTPUT_REG note).
    logic [FULL_BITS-1:0] acc_slice_sel;
    logic [HALF_BITS-1:0] acc_rdata_sel;
    logic [HALF_BITS-1:0] acc_rdata_q;
    assign acc_slice_sel = m1_par ? slice_rdata[1] : slice_rdata[0];
    assign acc_rdata_sel = m1_half ? acc_slice_sel[HALF_BITS +: HALF_BITS]
                                   : acc_slice_sel[0 +: HALF_BITS];

    // no-reset: acc_rdata_q is only consumed under acc_vld_q[1] (reset).
    always_ff @(posedge clk) begin
        if (tick_en_acc && acc_vld_q[0]) begin
            acc_rdata_q <= acc_rdata_sel;
        end
    end

    // c2: 16 wrapping-INT32 adds. Two's-complement wraparound is the
    // architectural semantics (FunctionalTensorMemory::accumulate), so the
    // adds are plain unsigned adds on 32-bit vectors.
    logic [HALF_BITS-1:0] acc_sum_d;
    always_comb begin
        acc_sum_d = '0;
        for (int j = 0; j < HALF; j++) begin
            acc_sum_d[j*ACC_W +: ACC_W] = acc_rdata_q[j*ACC_W +: ACC_W]
                                        + acc_data_d2[j*ACC_W +: ACC_W];
        end
    end

    // no-reset: acc_sum_q is only consumed under acc_vld_q[2] (reset).
    logic [HALF_BITS-1:0] acc_sum_q;
    always_ff @(posedge clk) begin
        if (tick_en_acc && acc_vld_q[1]) begin
            acc_sum_q <= acc_sum_d;
        end
    end

    logic acc_wr_fire;
    assign acc_wr_fire        = acc_vld_q[RMW-1] && !m3_clamp && tick_en_acc;
    assign acc_commit_valid_q = acc_vld_q[RMW-1];
    assign acc_commit_last_q  = m3_last;

    // ---- overwrite port (depth 1) ----------------------------------------
    logic                 ovw_wr_valid_q;
    logic [ROW_W-1:0]     ovw_wr_row_q;
    logic [FULL_BITS-1:0] ovw_wr_data_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ovw_wr_valid_q <= 1'b0;
        end else if (tick_en_mov) begin
            ovw_wr_valid_q <= ovw_valid_q;
        end
    end

    // no-reset: the row/data are only consumed under ovw_wr_valid_q (reset).
    always_ff @(posedge clk) begin
        if (tick_en_mov && ovw_valid_q) begin
            ovw_wr_row_q  <= ovw_row_q;
            ovw_wr_data_q <= ovw_data_q;
        end
    end

    logic                ovw_wr_clamp;
    logic                ovw_wr_fire;
    logic [SLICE_AW-1:0] ovw_waddr;
    logic [1:0]          ovw_par_oh;
    assign ovw_wr_clamp       = |ovw_wr_row_q[ROW_W-1:SLICE_AW+1];
    assign ovw_wr_fire        = ovw_wr_valid_q && !ovw_wr_clamp && tick_en_mov;
    assign ovw_waddr          = ovw_wr_row_q[SLICE_AW:1];
    assign ovw_par_oh         = ovw_wr_row_q[0] ? 2'b10 : 2'b01;
    assign ovw_commit_valid_q = ovw_wr_valid_q;

    // ---- zero sweep (spec §6.6) ------------------------------------------
    // SLICE_DEPTH accepted cycles, writing both parities' full rows at one
    // slice address per cycle (rows 2a and 2a+1), i.e. all TMEM_ROWS rows.
    // Write ports only — the sweep never touches a read port — but the driver
    // contract still forbids concurrent traffic, because a read of the address
    // being swept is an UNDEFINED same-address read-during-write.
    // Widths: SLICE_AW == 8 is fixed by TMEM_ROWS == 512 (tensor_array's
    // DIM == 16 counters set the precedent).
    logic [SLICE_AW-1:0] sweep_addr_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            zero_busy_q  <= 1'b0;
            sweep_addr_q <= '0;
        end else if (tick_en_mov) begin
            if (!zero_busy_q) begin
                if (zero_start) begin
                    zero_busy_q  <= 1'b1;
                    sweep_addr_q <= '0;
                end
            end else begin
                sweep_addr_q <= sweep_addr_q + 8'd1;
                if (sweep_addr_q == {SLICE_AW{1'b1}}) begin
                    zero_busy_q <= 1'b0;
                end
            end
        end
    end

    logic sweep_wr_fire;
    assign sweep_wr_fire = zero_busy_q && tick_en_mov;

    // ---- write ports ------------------------------------------------------
    // Priority sweep > overwrite > accumulate. The three are mutually
    // exclusive under the driver contract; the priority only makes the
    // hardware deterministic if that contract is ever broken.
    always_comb begin
        for (int p = 0; p < 2; p++) begin
            wen_mask[p]  = '0;
            waddr_sel[p] = m3_waddr;
            if (acc_wr_fire && m3_par_oh[p]) begin
                wen_mask[p] = m3_half ? {{HALF{1'b1}}, {HALF{1'b0}}}
                                      : {{HALF{1'b0}}, {HALF{1'b1}}};
            end
            if (ovw_wr_fire && ovw_par_oh[p]) begin
                wen_mask[p]  = {COLS{1'b1}};
                waddr_sel[p] = ovw_waddr;
            end
            if (sweep_wr_fire) begin
                wen_mask[p]  = {COLS{1'b1}};
                waddr_sel[p] = sweep_addr_q;
            end
        end
    end

    always_comb begin
        w_data = '0;                     // the sweep writes zeros
        if (!zero_busy_q) begin
            if (ovw_wr_valid_q) begin
                w_data = ovw_wr_data_q;
            end else begin
                // Only the enabled half's columns are written, so mapping
                // column c to sum lane c mod HALF serves both halves.
                for (int c = 0; c < COLS; c++) begin
                    w_data[c*ACC_W +: ACC_W] = acc_sum_q[(c % HALF)*ACC_W +: ACC_W];
                end
            end
        end
    end

    // ---- TMEMRD read data path -------------------------------------------
    // Grant at c0 -> slice data at c1 -> captured and presented at c2. A
    // clamped row returns all-zero data on exactly the same schedule.
    logic [1:0] rd_meta_in;
    logic [1:0] rd_meta_d1;
    assign rd_meta_in = {rd_clamp, rd_par};
    pipe_delay #(
        .WIDTH(2),
        .DEPTH(1)
    ) u_rd_meta (
        .clk(clk),
        .en (tick_en_mov),
        .d  (rd_meta_in),
        .q  (rd_meta_d1)
    );

    logic rd_v1_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            rd_v1_q         <= 1'b0;
            rd_data_valid_q <= 1'b0;
        end else if (tick_en_mov) begin
            rd_v1_q         <= rd_grant;
            rd_data_valid_q <= rd_v1_q;
        end
    end

    logic [FULL_BITS-1:0] rd_slice_sel;
    assign rd_slice_sel = rd_meta_d1[0] ? slice_rdata[1] : slice_rdata[0];

    // no-reset: rd_data_q is only consumed under rd_data_valid_q (reset).
    always_ff @(posedge clk) begin
        if (tick_en_mov && rd_v1_q) begin
            rd_data_q <= rd_meta_d1[1] ? '0 : rd_slice_sel;
        end
    end

endmodule
