// tensor_mem — the SM-global Tensor Memory: TMEM_COLS INT32 columns ("banks" in the spec)
// over TMEM_ROWS rows, the accumulate read-modify-write that applies the array's output rows,
// the overwrite port for TMEMLD/TMEMZ, the TMEMRD read port and the reset zero sweep.
//
// Spec: §7.1, §4.6.1, §4.3, §6.6, §4.7.
// Sim mirror: FunctionalTensorMemory (sim/include/gpu_sim/functional/tensor_memory.h) for
// state and clamps; TensorUnit::tmma_completion_offset() (sim/src/timing/tensor_unit.cpp)
// for timing. The array presents a tile's last row at S + DIM + TENSOR_ARRAY_LAT; this unit
// presents its write TMEM_RMW_PIPE later, at S + tensor_pkg::TENSOR_TMMA_LAT.
//
// Row-parity banking (§7.1): each column is two TMEM_ROWS/2 x 32 prim_ram_sdp slices; row[0]
// selects the physical-parity slice (not §9.1's software accumulator parities), row[8:1] is
// the slice address, and higher bits mean out of range.
//
// Ports (every forward input is REGISTERED forward and sampled on accepted cycles only):
//   acc_*  accumulate beat from tensor_array (data) and tensor_drain (row, half, last);
//     accepted on acc_valid_q && !stall[0]. No backpressure.
//   ovw_*  overwrite row (TMEMZ zeros, TMEMLD's scratchpad row); accepted on
//     ovw_valid_q && !stall[1].
//   rd_*, rd_stall  TMEMRD request, accepted on rd_valid_q && !rd_stall && !stall[1];
//     rd_stall is COMBINATIONAL backward and reports the port conflict alone. Data returns
//     REGISTERED 2 accepted cycles after the grant.
//   zero_start / zero_busy_q  §6.6 CTRL.RESET sweep: REGISTERED pulse in, status out.
//   *_commit_*  REGISTERED pulses on the cycle the matching write is presented (§4.6.1's
//     uniform completion rule), also for a row-clamped op whose write is dropped.
//   stall  REGISTERED backward global writeback freeze (§4.7), high on the frozen cycle, as
//     two identical replicas: [0] gates the accumulate pipeline and its fire terms, [1] the
//     overwrite port, zero sweep and TMEMRD path. No register reads both.
//
// Driver contract (the a_* properties in rtl/formal/tensor_mem_sva.sv): producers freeze
// on the same stall; an overwrite never overlaps an in-flight accumulate RMW; no traffic
// while zero_busy_q; no TMEMRD of a row with a write in flight to it; a denied TMEMRD
// request holds stable until accepted.
//
// Invariants:
//   1. The accumulate path never contends with itself: consecutive drain rows alternate
//      slices and the odd RMW depth puts each cycle's read and write on opposite slices.
//   2. TMEMRD loses to the accumulate read; gate-obeying traffic never sees rd_stall,
//      because the §4.3 parity gate (fed by tensor_drain's drain_parity_*) holds it at issue.
//   3. Every register and every RAM wen/ren is freeze-gated: a frozen cycle accepts and
//      writes nothing. tensor_array holds out_row_valid_q while frozen, so an unfrozen
//      tensor_mem would accumulate a row twice.
//   4. While frozen the commit pulses hold and the write is suppressed, so a consumer frozen
//      by the same wire sees exactly one accepted commit.
//
// Package references are fully qualified in the port list and aliased via localparam in the
// body; no import form survives the yosys default frontend (rtl_coding_standard.md § Imports).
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

    // Zero sweep start (REGISTERED forward pulse: §6.6 CTRL.RESET).
    input  logic                                       zero_start,

    // TMEMRD data out (REGISTERED forward, 2 accepted cycles after the grant).
    output logic                                       rd_data_valid_q,
    output logic [tensor_pkg::TMEM_FULL_ROW_BITS-1:0]  rd_data_q,

    // Completion pulses out (REGISTERED forward). Unconnected in tensor_core_cluster, where
    // op completion is tensor_drain's head_done_q; the unit TB and SVA observe them.
    output logic                                       acc_commit_valid_q,
    output logic                                       acc_commit_last_q,
    output logic                                       ovw_commit_valid_q,

    // Zero sweep status out (REGISTERED forward).
    output logic                                       zero_busy_q,

    // Backward control out (COMBINATIONAL: producer = this unit's port
    // arbiter, consumer = the TMEMRD requester, which holds and retries).
    output logic                                       rd_stall,

    // Global freeze (REGISTERED backward), high on the frozen cycle; two replicas carrying
    // the same bit, split as the header states.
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

    // [0] gates the accumulate half, [1] the overwrite / sweep / TMEMRD half.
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
    // A clamped accumulate beat performs no read and blocks nothing, which is more permissive
    // than the clamp-blind §4.3 gate. A clamped TMEMRD (it returns zeros) still arbitrates,
    // so rd_stall stays the clamp-blind expression the gate reasons about; a needless denial
    // costs a retry, never correctness.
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

    // genvars declared outside the loop headers (rtl_coding_standard.md, frontend subset).
    genvar gp;
    genvar gc;
    generate
    for (gp = 0; gp < 2; gp++) begin : g_parity
        for (gc = 0; gc < COLS; gc++) begin : g_col
            prim_ram_sdp #(
                .WIDTH     (ACC_W),
                .DEPTH     (SLICE_DEPTH),
                .OUTPUT_REG(0)              // freeze discipline, see acc_rdata_q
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
    // c0 read address presented; c1 slice data captured; c2 HALF wrapping adds registered;
    // c3 write presented and completion fires. One beat per cycle. No forwarding, no
    // interlock: an abutting same-half tile based 13 to 15 rows above the previous one reads
    // their shared rows inside the pipe and loses the earlier update.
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

    // c1 capture, the slices' second read stage. The slices run at OUTPUT_REG = 0 because
    // prim_ram_sdp's output register has no freeze enable: a frozen consumer would lose the
    // datum of a back-to-back read. At 0 the wrapper's only read state updates on ren, which
    // is freeze-gated, and this CE-gated register is §4.6.1's "RAM q registered (c1)" stage.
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
    // SLICE_DEPTH accepted cycles, writing rows 2a and 2a+1 in full at slice address a.
    // Write ports only; concurrent traffic is still forbidden because a read of the swept
    // address is an undefined same-address read-during-write (prim_ram_sdp).
    // SLICE_AW == 8 assumes TMEM_ROWS == 512.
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
