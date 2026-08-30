// synth_probe_l1_mshr — standalone fit-assertion top for the L1 data cache's
// MISS BOOKKEEPING at its default shape: `l1_mshr` (4 entries, a 25-bit line
// address, a COLUMNED metadata plane of one 275-bit control column and four
// 256-bit store-word columns, and NO data plane — the fetched line never
// enters this unit) beside `l1_pin_file` (256 sets, one chain-pin bit each,
// two query ports).
//
// WHY THE TWO ARE ONE PROBE. They share no wire — both talk only to the cache
// controller, which does not exist yet — so this is not a cluster node and no
// `l1_*_cluster` module is created for it (contrast `lsu_mem_cluster`, whose
// two halves DO have an internal boundary worth composing). They are probed
// together because they are one changeset, one budget row and one question:
// does ANY of this land in block RAM. Their structures are separately
// identifiable in the ALM/register composition below, so a failure still names
// which one fired.
//
// WHAT THIS PROBE EXISTS TO ANSWER. Two things.
//
//   1. THE STORAGE, as a rule-2 assertion in BOTH directions. **MLAB == 80**,
//      **M10K == 0** and DSP == 0. The metadata plane is asked-for LUTRAM and
//      everything else here is deliberately fabric, so the MLAB equality is an
//      exact geometry check and any block is an inference class rule 2 exists
//      to catch:
//        - THE PIN LEDGER, `l1_pin_file`'s 256-bit chain-pin vector. It is
//          flat packed with a whole-vector synchronous reset, and the reset is
//          the argument for why inference is impossible (block RAM has no
//          reset) — this assertion is what PROVES that argument rather than
//          asserting it. Inference would also defeat the structure outright:
//          the ledger must clear in one cycle, and it must serve two
//          single-bit writes and two queries in the same cycle, which no
//          single-port block can do.
//        - THE METADATA COLUMNS, `l1_mshr`'s `prim_ram_mlab` instances: the
//          control column replicated once per independent reader (the
//          entry-read port and the always-published drain candidate, since an
//          MLAB is simple-dual-port only) at ceil(275/20) = 14 blocks each,
//          plus four payload columns at ceil(256/20) = 13 each, all 4 deep.
//          2 x 14 + 4 x 13 = 80. A shortfall is the P16 fragmentation class —
//          the `ramstyle` request refused and the array back in flops, which
//          shows as `registers` jumping by the same bits — and a displacement
//          into blocks shows as a shortfall here AND a surplus on `m10k`.
//
//   2. THE TIMING, as a **gate**. `worst_setup_slack_ns >= 0` at the shared
//      150 MHz constraint. Nothing here is deep: the widest cones are LUTRAM
//      read legs of a 4-deep array and a 256:1 read mux of two bits, both two
//      or three logic levels by construction. If it cannot close 150 MHz
//      STANDALONE that is a **finding to ESCALATE**, not a campaign to open —
//      report the failing cone and the candidate remedies rather than
//      iterating. In expected order, with what each would mean:
//        (1) THE THREE METADATA READ LEGS — the two control banks'
//            asynchronous reads at a registered index, terminating in the
//            entry-read and drain-candidate ranks, and the PAYLOAD COLUMN
//            READ, which is a 4:1 one-hot select over the four columns'
//            `rdata` leaving the unit UNREGISTERED on `pay_rd_data`. The
//            payload leg is the new one and the only one whose terminus is
//            outside this DUT, so this harness gives it a zero-logic capture
//            flop; a violation on it is a LUTRAM-plus-select depth finding,
//            and the remedy shape (registering the leg) is only admissible if
//            a schedule-free form exists.
//        (2) THE QUERY READ MUXES — two 256:1 selects of one bit each, the
//            same shape P19 pre-registered as its own leading candidate and
//            then measured comfortably inside the period (252 ALM, +1.176 ns
//            for a 256:1 x 1 bit plus a 17-bit compare). Round 1 could not
//            separate them from the counter RMW that shared their vector;
//            round 2 measures them clean for the first time, so a violation
//            here is now attributable.
//        (3) THE CHAIN SCANS — NUM_MSHRS x NUM_MSHRS bits of AND-OR plus four
//            25-bit line-address equalities into `alloc_full` / the tail
//            one-hot. Trivial at 4 entries; if THIS leads, something is wrong
//            with the fit rather than with the design.
//
// ---------------------------------------------------------------------
// HARNESS SHAPE — the P9/P10/P14/P15/P18/P19 lessons, applied from the start.
//
//   - THE STIMULUS DECODE IS REGISTERED. Every DUT input is a flop output:
//     command fields are bare slices of one shift register with ZERO logic
//     between the flop and the DUT pin, and the request levels come off
//     separate taps so the groups assert independently.
//   - THE STIMULUS MUST BE DISTINCT BITS. The line address drives the four
//     same-line comparators; the two MSHR indices drive the release and
//     entry-read decoders; the four set indices drive the ledger's two write
//     decoders and its two query read muxes. Every one of those comes from a
//     DIFFERENT window of the shift register, so no comparator collapses to a
//     constant and no two decoders share a driver.
//   - THE WIDE WRITE DATA IS NOT REPLICATED. `alloc_meta_q` (275 b, the
//     control column) and `pay_wr_data_q` (256 b, one store-word column) are
//     driven from two DISJOINT windows of a second, wide shift register rather
//     than by fanning one bit out, so each column's write fan-out is the real
//     one and the two write ports share no driver.
//   - THE TWO STIMULUS REGISTERS CARRY `dont_merge`. Both shift `din`, so
//     `wide_q[k]` and `ctrl_q[k]` are the same function of the input and the
//     fitter is free to collapse them into one launch node — placed for the
//     wide register's data fan-out, which then owns the measured launch of
//     every control cone. That is the P25 round-4 artifact exactly (a control
//     tap merged into a data shifter cost that probe a spurious 15 ps miss),
//     and composed reality keeps the launches separate, so suppressing the
//     merge is what makes this probe faithful rather than what makes it pass.
//   - THERE IS NO STALL STORM, and its absence is structural: neither unit has
//     a stall or clock-enable port, so the CE-network artifact that cost P10
//     its first pass cannot arise.
//   - THE COMBINATIONAL OUTPUTS GET ZERO-LOGIC CAPTURE FLOPS. `alloc_full`,
//     `alloc_merge` and `alloc_tail_idx` each terminate in one register —
//     their real consumer shape (the controller's stall term, its store-miss
//     fork and its chain-growth verdict) — which keeps them
//     register-terminated for STA without hanging a fold tree off any of them.
//     `alloc_merge` and `alloc_tail_idx` share the same-line comparator bank,
//     so this is the path that measures it and its one-hot encode.
//     `pay_rd_data` is captured the same way and for a stronger reason: it is
//     the payload column read leaving the unit unregistered, and the
//     controller latches it in the array's record row, so a 256-bit zero-logic
//     capture is both the faithful consumer shape and the only way that leg is
//     measured as a path instead of disappearing into a fold tree.
//   - THE OUTPUT FOLD IS PIPELINED. A single-stage XOR would BE the worst path
//     (the P9 lesson). The fold is four partial groups — the two control
//     metadata ports, the captured payload column, the narrow MSHR control,
//     the pin control — and two combines, each in its own rank.
//
// Synthesis-only: never simulated, never part of the SM. Probe assertions live
// in expected.json, checked by ../common/parse_fit.py. Written to the
// conservative multi-frontend subset (explicit widths, no apostrophe casts):
// Quartus Lite is one of the consumers.
module synth_probe_l1_mshr (
    input  logic clk,
    input  logic rst_n,
    input  logic din,
    output logic dout
);

    localparam int unsigned NUM_MSHRS  = 4;
    localparam int unsigned ADDR_W     = 32;
    localparam int unsigned LINE_BYTES = 128;
    localparam int unsigned MEM_ID_W   = 4;
    localparam int unsigned META_CTL_W = 275;
    localparam int unsigned PAY_BEAT_W = 256;
    localparam int unsigned PAY_COLS   = 4;
    localparam int unsigned LINES      = 256;

    localparam int unsigned IDX_W  = $clog2(NUM_MSHRS);            // 2
    localparam int unsigned PCOL_W = $clog2(PAY_COLS);             // 2
    localparam int unsigned OFF_W  = $clog2(LINE_BYTES);           // 7
    localparam int unsigned LADR_W = ADDR_W - OFF_W;               // 25
    localparam int unsigned SET_W  = $clog2(LINES);                // 8
    localparam int unsigned LINE_BEATS = 4;
    localparam int unsigned BEAT_W = $clog2(LINE_BEATS);           // 2

    // ---- narrow stimulus ----------------------------------------------------
    // Field placement inside the control shift register: one line address, four
    // MSHR indices, one transport id, two payload column indices, and four
    // independent set indices.
    localparam int unsigned F_LADR    = 0;
    localparam int unsigned F_RELIDX  = F_LADR   + LADR_W;         // 25
    localparam int unsigned F_ERDIDX  = F_RELIDX + IDX_W;          // 27
    localparam int unsigned F_FILLID  = F_ERDIDX + IDX_W;          // 29
    localparam int unsigned F_FILLBT  = F_FILLID + MEM_ID_W;       // 33
    localparam int unsigned F_SETA    = F_FILLBT + BEAT_W;         // 35
    localparam int unsigned F_SETB    = F_SETA   + SET_W;          // 43
    localparam int unsigned F_SETC    = F_SETB   + SET_W;          // 51
    localparam int unsigned F_SETD    = F_SETC   + SET_W;          // 59
    localparam int unsigned F_PWBT    = F_SETD   + SET_W;          // 67
    localparam int unsigned F_PRIDX   = F_PWBT   + PCOL_W;         // 69
    localparam int unsigned F_PRBT    = F_PRIDX  + IDX_W;          // 71
    localparam int unsigned CTRL_W    = F_PRBT   + PCOL_W;         // 73

    // dont_merge: `ctrl_q` and `wide_q` both shift `din`, so their equivalent
    // bits are one function and the fitter may collapse them onto a launch node
    // placed for the wide register's data fan-out — the P25 round-4 artifact.
    (* dont_merge *) logic [CTRL_W-1:0] ctrl_q;
    logic              alloc_req_q;
    logic              alloc_store_q;
    logic              rel_req_q;
    logic              erd_req_q;
    logic              fill_req_q;
    logic              pwr_req_q;
    logic              cset_req_q;
    logic              cclr_req_q;
    logic              luq_req_q;
    logic              flq_req_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ctrl_q        <= '0;
            alloc_req_q   <= 1'b0;
            alloc_store_q <= 1'b0;
            rel_req_q     <= 1'b0;
            erd_req_q     <= 1'b0;
            fill_req_q    <= 1'b0;
            pwr_req_q     <= 1'b0;
            cset_req_q    <= 1'b0;
            cclr_req_q    <= 1'b0;
            luq_req_q     <= 1'b0;
            flq_req_q     <= 1'b0;
        end else begin
            ctrl_q        <= {ctrl_q[CTRL_W-2:0], din};
            alloc_req_q   <= ctrl_q[0]  ^ din;
            alloc_store_q <= ctrl_q[3];
            rel_req_q     <= ctrl_q[7]  ^ din;
            erd_req_q     <= ctrl_q[11] ^ din;
            fill_req_q    <= ctrl_q[15] ^ din;
            cset_req_q    <= ctrl_q[19] ^ din;
            cclr_req_q    <= ctrl_q[23] ^ din;
            luq_req_q     <= ctrl_q[35] ^ din;
            flq_req_q     <= ctrl_q[39] ^ din;
            // The payload column write enable, on its own tap: it is what
            // decodes to the four columns' write ports, so it must assert
            // independently of the allocate that fills the control column.
            pwr_req_q     <= ctrl_q[27] ^ din;
        end
    end

    // ---- wide stimulus ------------------------------------------------------
    // A separate wide shift register supplies the two wide write ports from
    // DISJOINT windows, so each column's write fan-out is the real one and the
    // control and payload writes share no driver.
    localparam int unsigned W_META  = 0;
    localparam int unsigned W_PAY   = W_META + META_CTL_W;          // 275
    localparam int unsigned WIDE_W  = W_PAY  + PAY_BEAT_W;          // 531

    // dont_merge: the pair of the attribute on `ctrl_q` — either register left
    // mergeable lets the fitter re-create the shared launch node.
    (* dont_merge *) logic [WIDE_W-1:0] wide_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            wide_q <= '0;
        end else begin
            wide_q <= {wide_q[WIDE_W-2:0], din};
        end
    end

    // ---- DUT 1: the MSHR file ----------------------------------------------
    logic                alloc_done_q;
    logic [IDX_W-1:0]    alloc_idx_q;
    logic                alloc_secondary_q;
    logic                erd_valid_q;
    logic [LADR_W-1:0]   erd_line_addr_q;
    logic                erd_is_store_q;
    logic                erd_secondary_q;
    logic                erd_chained_q;
    logic [META_CTL_W-1:0] erd_meta_q;
    logic                drain_valid_q;
    logic [IDX_W-1:0]    drain_idx_q;
    logic [LADR_W-1:0]   drain_line_addr_q;
    logic                drain_is_store_q;
    logic                drain_last_q;
    logic [META_CTL_W-1:0] drain_meta_q;
    logic [PAY_BEAT_W-1:0] pay_rd_data;
    logic [NUM_MSHRS-1:0] fill_ready_q;
    logic [NUM_MSHRS-1:0] active_q;
    logic                alloc_full;
    logic                alloc_merge;
    logic [IDX_W-1:0]    alloc_tail_idx;
    logic                rd_req_valid_q;
    logic [ADDR_W-1:0]   rd_req_addr_q;
    logic [MEM_ID_W-1:0] rd_req_id_q;

    l1_mshr #(
        .NUM_MSHRS (NUM_MSHRS),
        .ADDR_W    (ADDR_W),
        .LINE_BYTES(LINE_BYTES),
        .MEM_ID_W  (MEM_ID_W),
        .LINE_BEATS(LINE_BEATS),
        .META_CTL_W(META_CTL_W),
        .PAY_BEAT_W(PAY_BEAT_W),
        .PAY_COLS  (PAY_COLS)
    ) u_mshr (
        .clk               (clk),
        .rst_n             (rst_n),
        .alloc_valid_q     (alloc_req_q),
        .alloc_line_addr_q (ctrl_q[F_LADR +: LADR_W]),
        // The unmuxed pair: slot 0 is the line, slot 1 its complement (a
        // distinct comparator bank, as the composition has), the seat a
        // stimulus bit — so the merge scan is fitted at its real width.
        .alloc_line_addr_lo_q (ctrl_q[F_LADR +: LADR_W]),
        .alloc_line_addr_hi_q (~ctrl_q[F_LADR +: LADR_W]),
        .alloc_line_sel_q  (ctrl_q[F_LADR]),
        .alloc_is_store_q  (alloc_store_q),
        .alloc_meta_q      (wide_q[W_META +: META_CTL_W]),
        .pay_wr_valid_q    (pwr_req_q),
        .pay_wr_beat_q     (ctrl_q[F_PWBT +: PCOL_W]),
        .pay_wr_data_q     (wide_q[W_PAY +: PAY_BEAT_W]),
        .alloc_done_q      (alloc_done_q),
        .alloc_idx_q       (alloc_idx_q),
        .alloc_secondary_q (alloc_secondary_q),
        .rel_valid_q       (rel_req_q),
        .rel_idx_q         (ctrl_q[F_RELIDX +: IDX_W]),
        .erd_req_valid_q   (erd_req_q),
        .erd_req_idx_q     (ctrl_q[F_ERDIDX +: IDX_W]),
        .erd_valid_q       (erd_valid_q),
        .erd_line_addr_q   (erd_line_addr_q),
        .erd_is_store_q    (erd_is_store_q),
        .erd_secondary_q   (erd_secondary_q),
        .erd_chained_q     (erd_chained_q),
        .erd_meta_q        (erd_meta_q),
        .drain_valid_q     (drain_valid_q),
        .drain_idx_q       (drain_idx_q),
        .drain_line_addr_q (drain_line_addr_q),
        .drain_is_store_q  (drain_is_store_q),
        .drain_last_q      (drain_last_q),
        .drain_meta_q      (drain_meta_q),
        .pay_rd_idx        (ctrl_q[F_PRIDX +: IDX_W]),
        .pay_rd_beat       (ctrl_q[F_PRBT +: PCOL_W]),
        .pay_rd_data       (pay_rd_data),
        .fill_ready_q      (fill_ready_q),
        .active_q          (active_q),
        .alloc_full        (alloc_full),
        .alloc_merge       (alloc_merge),
        .alloc_tail_idx    (alloc_tail_idx),
        .rd_req_valid_q    (rd_req_valid_q),
        .rd_req_addr_q     (rd_req_addr_q),
        .rd_req_id_q       (rd_req_id_q),
        .fill_beat_valid_q (fill_req_q),
        .fill_beat_id_q    (ctrl_q[F_FILLID +: MEM_ID_W]),
        .fill_beat_idx_q   (ctrl_q[F_FILLBT +: BEAT_W])
    );

    // ---- DUT 2: the pin ledger ---------------------------------------------
    logic             lu_pin_valid_q;
    logic             lu_pinned_q;
    logic             fl_pin_valid_q;
    logic             fl_pinned_q;

    l1_pin_file #(
        .LINES (LINES)
    ) u_pins (
        .clk               (clk),
        .rst_n             (rst_n),
        .cpin_set_valid_q  (cset_req_q),
        .cpin_set_set_q    (ctrl_q[F_SETA +: SET_W]),
        .cpin_clr_valid_q  (cclr_req_q),
        .cpin_clr_set_q    (ctrl_q[F_SETB +: SET_W]),
        .lu_q_valid_q      (luq_req_q),
        .lu_q_set_q        (ctrl_q[F_SETC +: SET_W]),
        .lu_pin_valid_q    (lu_pin_valid_q),
        .lu_pinned_q       (lu_pinned_q),
        .fl_q_valid_q      (flq_req_q),
        .fl_q_set_q        (ctrl_q[F_SETD +: SET_W]),
        .fl_pin_valid_q    (fl_pin_valid_q),
        .fl_pinned_q       (fl_pinned_q)
    );

    // ---- output capture + fold ---------------------------------------------
    // Stage 1: zero-logic capture of the combinational outputs, plus partial
    // folds of the registered ports. The two control metadata ports fold
    // through eight partials rather than one tree — a single fold's inputs are
    // flops the fitter has spread across the whole placement, so the wide form
    // is routing-bound (the P9 lesson, re-learned here at −0.078 ns: the DUT
    // closed and the monolithic meta fold carried every violating path).
    localparam int unsigned MFOLD_SRC_W  = 2 * META_CTL_W;
    localparam int unsigned MFOLD_PARTS  = 8;
    localparam int unsigned MFOLD_PART_W = (MFOLD_SRC_W + MFOLD_PARTS - 1)
                                           / MFOLD_PARTS;
    localparam int unsigned MFOLD_PAD_W  = MFOLD_PARTS * MFOLD_PART_W;

    logic [MFOLD_PAD_W-1:0] meta_fold_src;
    assign meta_fold_src = {{(MFOLD_PAD_W - MFOLD_SRC_W){1'b0}},
                            drain_meta_q, erd_meta_q};

    // The captured payload column folds in its own partials for the same
    // reason: 256 bits in one XOR would be the probe's worst path.
    localparam int unsigned PFOLD_PARTS  = 4;
    localparam int unsigned PFOLD_PART_W = PAY_BEAT_W / PFOLD_PARTS;  // 64

    logic full_cap_q;
    logic merge_cap_q;
    logic [IDX_W-1:0] tail_cap_q;
    logic [PAY_BEAT_W-1:0] pay_cap_q;
    logic [MFOLD_PARTS-1:0] fold_meta_q;
    logic [PFOLD_PARTS-1:0] fold_pay_q;
    logic fold_mshr_q;
    logic fold_pin_q;

    // Stage 2: two combines.
    logic fold_a_q;
    logic fold_b_q;

    // Stage 3: one output flop, driving the (virtual) output pin.
    logic fold_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            full_cap_q  <= 1'b0;
            merge_cap_q <= 1'b0;
            tail_cap_q  <= '0;
            pay_cap_q   <= '0;
            fold_meta_q <= '0;
            fold_pay_q  <= '0;
            fold_mshr_q <= 1'b0;
            fold_pin_q  <= 1'b0;
            fold_a_q    <= 1'b0;
            fold_b_q    <= 1'b0;
            fold_q      <= 1'b0;
        end else begin
            full_cap_q  <= alloc_full;
            merge_cap_q <= alloc_merge;
            tail_cap_q  <= alloc_tail_idx;
            pay_cap_q   <= pay_rd_data;
            for (int unsigned k = 0; k < MFOLD_PARTS; k++) begin
                fold_meta_q[k] <= ^meta_fold_src[k*MFOLD_PART_W +: MFOLD_PART_W];
            end
            for (int unsigned k = 0; k < PFOLD_PARTS; k++) begin
                fold_pay_q[k] <= ^pay_cap_q[k*PFOLD_PART_W +: PFOLD_PART_W];
            end
            fold_mshr_q <= ^{alloc_done_q, alloc_idx_q, alloc_secondary_q,
                             erd_valid_q, erd_line_addr_q, erd_is_store_q,
                             erd_secondary_q, erd_chained_q,
                             drain_valid_q, drain_idx_q, drain_line_addr_q,
                             drain_is_store_q, drain_last_q,
                             fill_ready_q, active_q,
                             rd_req_valid_q, rd_req_addr_q, rd_req_id_q};
            fold_pin_q  <= ^{lu_pin_valid_q, lu_pinned_q,
                             fl_pin_valid_q, fl_pinned_q};
            fold_a_q    <= (^fold_meta_q) ^ (^fold_pay_q);
            fold_b_q    <= fold_mshr_q ^ fold_pin_q ^ full_cap_q ^ merge_cap_q
                           ^ (^tail_cap_q);
            fold_q      <= fold_a_q ^ fold_b_q;
        end
    end

    assign dout = fold_q;

endmodule
