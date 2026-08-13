// synth_probe_copy_engine — standalone fit-assertion top for `copy_engine`
// alone (P30), at the shipped shape: `FIFO_DEPTH = 16`, `SINGLE_PORT = 0`, the
// asynchronous global->SMEM mover of spec §2.7 / §4.6.2 with its command FIFO,
// row walker, line-buffer file, write formatter, grant and completion. The DUT
// transitively pins its two wrappers — the 16 `prim_ram_sdp` line-buffer word
// lanes and the command `fifo_ram` — so this one fit prices the whole unit.
//
// The prerequisite of P31, discharged on resources by round 1: the engine's
// blocks are measured, so the composed copy path's `m10k == 135` rests on three
// fit-measured terms and a miss there CAN be attributed to a member.
//
// ROUND 1 (2026-08-12): 18 M10K / 0 DSP / 0 Memory LABs / 8,808 ALM / 2,309
// registers, setup slack -5.943 — resources PASS as a budget finding, timing
// FAILS. Round 2 is the timing round; both questions below carry its verdict.
//
// ---------------------------------------------------------------------
// THE QUESTIONS THIS FIT EXISTS TO ANSWER
//
//   1. **THE RESOURCES — M10K == 18 EXACT, DSP == 0 HARD.** The 18 was
//      RE-PINNED from a pre-fit geometry of 20 by round 1, which is the
//      BUDGET-FINDING deviation the pre-fit prose named rather than a miss: the
//      fitter WIDTH-PACKED the line-buffer file into **14** blocks and not 16,
//      because all 16 lanes share one write address and one read address and
//      differ only in their enables. The harvested grouping is lanes 0-7 into 7
//      blocks, lanes 8-14 into 6, and lane 15 alone in 1 with its output
//      register ABSORBED into the block — the same same-control class that
//      packed TMEM 64 → 52 (P6) and the tensor command queue into one block
//      (P12). 14 + 4 (the command FIFO) = 18. A later fit at 19-20 is the
//      packing REGROUPING under a changed formatter — a re-pin decision to
//      bring back, not a rule-2 call; above 20 still is one. The GEOMETRY the
//      fitter packed is the sum of the unit's two wrapper instantiations and
//      nothing else: **16** line
//      buffers' worth of word lanes as `prim_ram_sdp #(WIDTH 32, DEPTH 16,
//      OUTPUT_REG 0)`, one block per lane (the `l1_bank_array` pattern — an
//      ENTRY is a half line addressed `{slot, half}`, a beat writes 8 lanes and
//      a group read hits all 16, which is what sustains §5.7's one group per
//      port-owned cycle), plus **4** for the 16-entry command `fifo_ram` at a
//      131-bit descriptor record sliced at the M10K's ×40 SDP ceiling
//      (⌈131/40⌉ = 4). The two deviations mean opposite things:
//        - FEWER than 20 is a BUDGET FINDING, not a failure: the 16 lanes share
//          one write address and one read address and differ only in their
//          enables, which is the same-control shape that let the fitter pack
//          TMEM from 64 blocks into 52 (P6) and the copy FIFO's queue into one
//          block (P12). A lane pair packed into one block halves the line-buffer
//          term, and `fpga_resource_budget.md`'s copy-engine row changes to
//          whatever comes back.
//        - MORE than 20 is a RULE-2 VIOLATION — storage inferred behind the
//          design's back, the P13 verdict-sidecar failure class. The standing
//          suspects are the row window (`COPY_MAX_INFLIGHT + 1` = 9 entries of
//          row state, written at a variable index) and the formatter's hold
//          register; both are flat packed vectors with decoded per-slot
//          enables precisely because the unpacked-array-at-a-variable-index
//          form is the inference pattern.
//      **DSP == 0 IS A HARD DESIGN RULE for this unit, not a formality.** All
//      112 blocks on this device are committed to the tensor array, and this
//      unit is written so it can never want one: every source and destination
//      address is a WORD index stepped INCREMENTALLY — the row base by `S` per
//      row, LINEAR's destination by `L` per row and 16 words per group, TILE's
//      by 4 words per row, `L*4` every 16 rows and 256 words per group — with
//      §2.2's swizzle as the XOR `dw ^= (dw >> 4) & 0x1C`. A non-zero count
//      means one of those steps was written as a multiply.
//      The **ALM and register totals are FIRST MEASUREMENTS, asserted at
//      nothing**: no probe has priced the formatter, the AGU or the FSM, and
//      the budget note's only prior is "low thousands". They become the
//      fit-confirmed values of the budget's copy-engine row.
//
//   2. **THE TIMING — 150 MHz AS A HARD GATE** (slack >= 0 at the 6.667 ns
//      constraint), the leaf-unit policy: a standalone unit closes on its own
//      before anything composes against its schedule, and this one has two
//      pre-registered watch cones, in expected order — AND ROUND 1'S VERDICT
//      ON BOTH, which is that neither bound in the shape it was sketched:
//        (a) THE ROW-OFFSET WORD ROTATE. A row starts at word offset
//            `rot = (G + r*S)/4 mod 16` inside a buffer entry, so a group's 16
//            words straddle TWO consecutive entries whenever `rot != 0`. It was
//            named the first candidate as the widest select in the unit.
//            **ROUND 1 REFUTED THAT ORDERING**: not one of the 100 worst paths
//            launches from the buffer file's read bus or from `hold_q`.
//        (b) THE 672-BIT RECORD-BUS ENABLE CONE. The per-word destination
//            arithmetic, the clamp-tolerant out-of-range drop, and the AND-OR
//            that PLACES each record at the source slot equal to its
//            destination bank, all folding into `eng_cl_rec`. **ROUND 1's
//            VIOLATOR FAMILY IS THE ARITHMETIC HALF OF THIS CONE, AND ONLY
//            THAT HALF**: 97 of the 100 worst launch from `fmt_dstw_q[*]` (and
//            its fitter DUPLICATEs), 3 more from `fmt_words_q`, 8 levels and
//            ~11.9 ns — of which the first ~2.0 ns is a SINGLE 30-BIT CARRY
//            CHAIN (`Add30~*`), the per-record FULL-WIDTH destination add,
//            followed by ~2.9 ns of out-of-range compare, ~1.9 ns of record
//            gating and ~2.2 ns of placement AND-OR. The enable's fan-out was
//            not the binding term. Here the cone terminates in this probe's
//            capture rank; at P31 it crosses a real module boundary into
//            `smem_unit`'s write-network input register.
//      **THE PRE-SKETCHED REMEDY WAS REFUTED BY THAT SHAPE AND NOT TAKEN.**
//      Registering the formatter's OUTPUT RANK shortens nothing when the cone
//      already TERMINATES at the record bus — a rank there cuts the path after
//      its last gate — and it would have bought the `WNET_LAT + 1` accounting
//      (a registered-divergence decision against the timing model's D4) for no
//      timing gain.
//      **WHAT ROUND 2 SHIPS INSTEAD IS SCHEDULE-INVARIANT.** A record's
//      {destination bank, row, valid} depends only on the descriptor and the
//      (row, group) indices and NEVER on line data, so the whole computation
//      moves into a STAGING RANK one cycle ahead, computed while the previous
//      group presents; and the wide add is replaced by a once-per-group
//      resolve into a 9-bit low field plus a 4-bit upper that each record steps
//      by an elaboration constant, so no record carries a full-width carry
//      chain. The source rotate and the destination placement COMPOSE into one
//      staged index, leaving the presentation cycle as: entry pair → ONE 31:1
//      word select at the registered index → the record, with row and valid
//      coming straight off flops. Presentation cadence, grant protocol,
//      `WNET_LAT` and completion timing are ALL UNCHANGED — the standalone TB's
//      port trace is bit-identical cycle by cycle — so this is a probe
//      iteration and NOT a divergence entry. It adds 241 staging flops and
//      touches neither wrapper instantiation, so question 1's 18 should hold.
//      **WHAT TO READ ON THE ROUND-2 HARVEST**: the residual should launch
//      from the line-buffer read bus or `pl_src_q` (the word select), and the
//      staging cone `fmt_dstw_q` → `pl_*_q` should be ~5 narrow levels. A
//      family launching from `fmt_dstw_q` into the capture rank again means the
//      narrowing did not take. Anything else that binds is a finding to bring
//      back before remediating.
//
// ---------------------------------------------------------------------
// HARNESS SHAPE (the P9/P14/P26/P27 lessons, applied together)
//
//   - THE STIMULUS DECODE IS REGISTERED: every DUT input is a bare slice of one
//     shift register with zero logic between flop and pin. There is exactly ONE
//     exception, and it is a structural obligation a real driver carries rather
//     than a decode: `acc_valid_q` qualified by `!fifo_full_q`, because pushing
//     a full `fifo_ram` is an unguarded input contract (the scheduler's §4.3
//     copy-FIFO occupancy gate is what discharges it upstream).
//   - THE STIMULUS MUST BE DISTINCT BITS in two windows that must not overlap:
//     the 256-bit FILL BEAT is the line-buffer file's write payload, and the
//     three 32-bit descriptor words `G`/`D`/`S` ARE the walker's and the
//     formatter's address arithmetic. A replicated payload would collapse the
//     lane write muxes and the destination computation at once — every
//     structure this probe exists to measure.
//   - THE TRANSPORT IDs ARE FREE 4-BIT FIELDS, not tied into the copy range.
//     The unit screens incoming response and beat ids against `[NUM_MSHRS,
//     NUM_MSHRS + COPY_MAX_INFLIGHT)` itself (§5.3.4's id partition, both
//     halves owned here), and tying them in-range would fold the screens away.
//   - `stall`, `mem_rd_slot_staged`, `eng_wr_port_busy_q` AND `strm_owned_q`
//     ARE REAL STIMULUS BITS. The first three gate the top-of-unit freeze, the
//     read-slot yield and the acquire predicate; tying any of them off would
//     delete the gate it guards. `strm_owned_q` folds to a constant at the
//     default dual-port banks (the unit's own lint waiver) and is driven anyway
//     so the port list this probe measures is the shipped one.
//   - THE COMBINATIONAL OUTPUTS GET A PER-BIT CAPTURE STAGE: one flop per bit,
//     wired 1:1 with ZERO logic in between. That is their real consumer shape —
//     `eng_cl_rec`/`eng_cl_en` terminate in `smem_unit`'s write-network input
//     register, `eng_acquire` in the scratchpad's grant flop, `mem_resp_pop` in
//     the transport's pop gate — and it keeps every output register-terminated
//     for STA without stacking a fold tree on the cones of question 2.
//   - THE OUTPUT FOLD IS PIPELINED, in partials rather than one tree (the P9
//     lesson: an unpipelined fold becomes the probe's own worst path). The
//     record bus folds in SIX 112-bit partials — 672 is not a multiple of 128,
//     and 112 keeps every partial under the width that cost P9 two fits.
//
// Synthesis-only: never simulated, never part of the SM. Probe assertions live
// in expected.json, checked by ../common/parse_fit.py. Written to the
// conservative multi-frontend subset (explicit widths, no apostrophe casts):
// Quartus Lite is one of the consumers.
module synth_probe_copy_engine (
    input  logic clk,
    input  logic rst_n,
    input  logic din,
    output logic dout
);

    localparam int unsigned WARP_W   = lsu_pkg::WARP_W;                   // 3
    localparam int unsigned ADDR_W   = lsu_pkg::ADDR_W;                   // 32
    localparam int unsigned ID_W     = lsu_pkg::MEM_ID_W;                 // 4
    localparam int unsigned BIDX_W   = $clog2(lsu_pkg::LINE_BEATS);       // 2
    localparam int unsigned AVL_W    = lsu_pkg::AVL_DATA_W;               // 256

    localparam int unsigned SEL_W    = smem_pkg::BANK_SEL_W;              // 4
    localparam int unsigned CL_REC_W = smem_pkg::BANKS * smem_pkg::WREC_W;  // 672

    // The DUT's defaults, mirrored so the occupancy port widths match.
    localparam int unsigned FIFO_DEPTH = 16;
    localparam int unsigned SZ_W       = $clog2(FIFO_DEPTH + 1);          // 5
    localparam int unsigned PU_W       = SZ_W + 1;                        // 6

    // Descriptor field widths (spec §2.7.1's packed shape).
    localparam int unsigned L_W      = 16;
    localparam int unsigned R_W      = 12;
    localparam int unsigned MODE_W   = 4;

    // ---- stimulus -----------------------------------------------------------
    // The narrow fields first, then the two windows that must hold distinct
    // bits at once: the descriptor's three 32-bit address words and the fill
    // beat's payload (see HARNESS SHAPE).
    localparam int unsigned F_WARP = 0;
    localparam int unsigned F_MODE = F_WARP + WARP_W;                     // 3
    localparam int unsigned F_R    = F_MODE + MODE_W;                     // 7
    localparam int unsigned F_L    = F_R + R_W;                           // 19
    localparam int unsigned F_RID  = F_L + L_W;                           // 35
    localparam int unsigned F_BID  = F_RID + ID_W;                        // 39
    localparam int unsigned F_BIDX = F_BID + ID_W;                        // 43
    localparam int unsigned F_CTL  = F_BIDX + BIDX_W;                     // 45
    localparam int unsigned CTL_W  = 7;
    localparam int unsigned F_G    = F_CTL + CTL_W;                       // 52
    localparam int unsigned F_D    = F_G + 32;                            // 84
    localparam int unsigned F_S    = F_D + 32;                            // 116
    localparam int unsigned F_BDAT = F_S + 32;                            // 148
    localparam int unsigned STIM_W = F_BDAT + AVL_W;                      // 404

    logic [STIM_W-1:0] stim_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            stim_q <= '0;
        end else begin
            stim_q <= {stim_q[STIM_W-2:0], din};
        end
    end

    // ---- DUT ----------------------------------------------------------------
    logic                fifo_full_q;
    logic [SZ_W-1:0]     fifo_size_q;
    logic [PU_W-1:0]     fifo_pushes_q;
    logic                mem_rd_req_valid_q;
    logic [ADDR_W-1:0]   mem_rd_req_addr_q;
    logic [ID_W-1:0]     mem_rd_req_id_q;
    logic                mem_resp_pop;
    logic                eng_cl_en;
    logic [CL_REC_W-1:0] eng_cl_rec;
    logic [SEL_W-1:0]    eng_cl_mode;
    logic [SEL_W-1:0]    eng_cl_value;
    logic                eng_owned_q;
    logic                eng_acquire;
    logic                comp_valid_q;
    logic [WARP_W-1:0]   comp_warp_q;
    logic                busy_q;

    // The one structural gate (see HARNESS SHAPE): a push into a full command
    // FIFO is an unguarded input contract, so a real driver carries this AND.
    logic acc_valid;
    assign acc_valid = stim_q[F_CTL] && !fifo_full_q;

    copy_engine u_dut (
        .clk                (clk),
        .rst_n              (rst_n),
        .stall              (stim_q[F_CTL+1]),
        .acc_valid_q        (acc_valid),
        .acc_warp_q         (stim_q[F_WARP +: WARP_W]),
        .acc_g_q            (stim_q[F_G +: 32]),
        .acc_d_q            (stim_q[F_D +: 32]),
        .acc_s_q            (stim_q[F_S +: 32]),
        .acc_l_q            (stim_q[F_L +: L_W]),
        .acc_r_q            (stim_q[F_R +: R_W]),
        .acc_mode_q         (stim_q[F_MODE +: MODE_W]),
        .fifo_full_q        (fifo_full_q),
        .fifo_size_q        (fifo_size_q),
        .fifo_pushes_q      (fifo_pushes_q),
        .mem_rd_req_valid_q (mem_rd_req_valid_q),
        .mem_rd_req_addr_q  (mem_rd_req_addr_q),
        .mem_rd_req_id_q    (mem_rd_req_id_q),
        .mem_rd_slot_staged (stim_q[F_CTL+2]),
        .mem_resp_valid_q   (stim_q[F_CTL+3]),
        .mem_resp_id_q      (stim_q[F_RID +: ID_W]),
        .mem_resp_pop       (mem_resp_pop),
        .fill_beat_valid_q  (stim_q[F_CTL+4]),
        .fill_beat_id_q     (stim_q[F_BID +: ID_W]),
        .fill_beat_idx_q    (stim_q[F_BIDX +: BIDX_W]),
        .fill_beat_data_q   (stim_q[F_BDAT +: AVL_W]),
        .eng_cl_en          (eng_cl_en),
        .eng_cl_rec         (eng_cl_rec),
        .eng_cl_mode        (eng_cl_mode),
        .eng_cl_value       (eng_cl_value),
        .eng_owned_q        (eng_owned_q),
        .eng_acquire        (eng_acquire),
        .eng_wr_port_busy_q (stim_q[F_CTL+5]),
        .strm_owned_q       (stim_q[F_CTL+6]),
        .comp_valid_q       (comp_valid_q),
        .comp_warp_q        (comp_warp_q),
        .busy_q             (busy_q)
    );

    // ---- output capture + fold ---------------------------------------------
    // 672 is not a multiple of 128, so the record bus folds in six 112-bit
    // partials -- every partial stays under the width the P9 lesson set.
    localparam int unsigned PART_W    = 112;
    localparam int unsigned CL_PARTS  = CL_REC_W / PART_W;                // 6
    localparam int unsigned CTL_CAP_W = 1 + 1 + 1 + 2*SEL_W;              // 11

    // Stage 1a: zero-logic capture of the combinational outputs -- the record
    // bus and the three single-wire ones. This rank IS the cone terminus the
    // two watch cones are measured against.
    logic [CL_REC_W-1:0]  cap_rec_q;
    logic [CTL_CAP_W-1:0] cap_ctl_q;

    // Stage 1b: the fold over the registered outputs (`busy_q` among them: a
    // zero-logic function of committed state, stable for the whole cycle).
    logic fold_narrow_q;

    // Stage 2: the fold over the captures, then one combine flop.
    logic [CL_PARTS-1:0] fold_rec_q;
    logic                fold_ctl_q;
    logic                fold_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            cap_rec_q     <= '0;
            cap_ctl_q     <= '0;
            fold_narrow_q <= 1'b0;
            fold_rec_q    <= '0;
            fold_ctl_q    <= 1'b0;
            fold_q        <= 1'b0;
        end else begin
            cap_rec_q     <= eng_cl_rec;
            cap_ctl_q     <= {eng_cl_en, eng_acquire, mem_resp_pop,
                              eng_cl_mode, eng_cl_value};
            fold_narrow_q <= ^{fifo_full_q, fifo_size_q, fifo_pushes_q,
                               mem_rd_req_valid_q, mem_rd_req_addr_q,
                               mem_rd_req_id_q, eng_owned_q,
                               comp_valid_q, comp_warp_q, busy_q};
            for (int unsigned k = 0; k < CL_PARTS; k++) begin
                fold_rec_q[k] <= ^cap_rec_q[k*PART_W +: PART_W];
            end
            fold_ctl_q <= ^cap_ctl_q;
            fold_q     <= (^fold_rec_q) ^ fold_ctl_q ^ fold_narrow_q;
        end
    end

    assign dout = fold_q;

endmodule
