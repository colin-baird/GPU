// sfu_unit -- the special-function unit and its local dispatch controller: a NUM_LANES-lane
// piecewise-linear evaluator (TLOOKUP and the CLAMP, EXP_SPLIT, CLZ_NORM, CLZ_NORM_EVEN and
// WRAP families) that drains one warp in GROUPS lane-groups into the §4.7 FIXED_SFU client.
//
// Spec: §2.3 (§2.3.1 datapath, §2.3.3 image and descriptor layout, §2.3.4 mapping), §4.3
//   (unit-busy countdown), §4.5 (self-select, panic drain), §4.6, §4.7 (writeback, freeze),
//   §6.6 (images survive reset), §6.7 (image-load window).
// Sim mirror: sim/src/functional/sfu_eval.cpp (values), sim/src/timing/sfu_unit.cpp (SfuUnit).
//
// Ports:
//   dp_*             REGISTERED forward from opcol / gprf_file; acts iff dp_valid_q and
//                    unit == UNIT_SFU; accept is unconditional, the §4.3 countdown owes spacing.
//   tl_*             REGISTERED forward from load_bridge; the loader owes machine-idle writes.
//   fx_*             COMBINATIONAL forward: the skid rank while wb_stall_q, else the result rank.
//   wb_stall_q,      REGISTERED backward from wb_arbiter: high freezes every rank but ld_*,
//   wb_stall_skid_q  the table read enable and the DSP this edge; the skid copies steer one
//                    band each.
//
// Parameters: NUM_LANES divides LANES with GROUPS = LANES/NUM_LANES >= 2. WORD_W = 32 is
//   structural: the 18-bit interpolant, 2^15 pre-scale and leading-one encode assume it.
//
// Schedule (E = the scheduler's evaluate cycle): face (DSEL) at E+4; group g in lane stage Sk
//   during face+1+g+k; fx_* presents at E + issue_pkg::WB_OFF_SFU; occupancy
//   dispatch_pkg::SFU_OCCUPANCY.
//
// Invariants:
//   1. The all-zero descriptor record is the decode of the all-zero word (RAW, §2.3.3).
//   2. The table copies and the descriptor file have no reset; the image survives rst_n.
//   3. A frozen edge moves nothing: the table RAMs update their read register only on ren.
//   4. Under a TLOOKUP every derived per-op constant is dead (index mask cleared, raw select).
//   5. cap_* still holds the completing op at its last group's S7 (accepts are occupancy apart).
//   6. The result and skid ranks are never valid together at the occupancy accept spacing.
//   7. Out-of-range table addresses wrap to the low TBL_ADDR_W bits (§2.3.3).
//   8. An op with no rd or rd == x0 drains but never raises fx_valid_q (§4.7).
//   9. Occupancy is dr_act_q | v0_q..v6_q | col_last_q | fx_valid_q | fxs_valid_q (§4.5).
//  10. Bit-exact with the model over model-defined descriptors and the architected inputs.
//
// Design note: resources/rtl_units/sfu_unit.md
module sfu_unit #(
    parameter int unsigned NUM_LANES = dispatch_pkg::SFU_LANES  // §2.3.4
) (
    input  logic                                   clk,
    input  logic                                   rst_n,

    // Dispatch face (REGISTERED forward: opcol's rank and the GPRF read registers,
    // §4.4/§4.5). rs1 carries the arguments; rs2 is unused (§2.3).
    input  logic                                   dp_valid_q,
    input  dispatch_pkg::dispatch_bundle_t         dp_bundle_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     dp_rs1_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     dp_rs2_q,

    // Image load face (REGISTERED forward from load_bridge, §2.3.3/§6.7; written only
    // while the machine is idle).
    input  logic                                   tl_wen,
    input  logic [dispatch_pkg::SFU_LD_ADDR_W-1:0] tl_addr,
    input  logic [dispatch_pkg::WORD_W-1:0]        tl_data,

    // §4.7 FIXED_SFU face (COMBINATIONAL forward: the skid rank while wb_stall_q is
    // high, else the result rank; one select from flops).
    output logic                                   fx_valid,
    output logic [dispatch_pkg::WARP_W-1:0]        fx_warp,
    output logic [dispatch_pkg::DEST_W-1:0]        fx_dest,
    output logic [dispatch_pkg::LANES-1:0]         fx_mask,
    output logic [dispatch_pkg::OPERAND_W-1:0]     fx_data,

    // §4.7 writeback stall (REGISTERED backward from wb_arbiter): high freezes this edge.
    input  logic                                   wb_stall_q,
    // The same stall, WB_SKID_REPL more copies: copy b steers band b of fx_mask / fx_data
    // (LANES/WB_SKID_REPL lanes each); the control fields read wb_stall_q.
    input  logic [dispatch_pkg::WB_SKID_REPL-1:0]  wb_stall_skid_q
);

    // Geometry aliases (package-qualified, no import: rtl_coding_standard.md § Imports).
    localparam int unsigned LANES      = dispatch_pkg::LANES;
    localparam int unsigned WORD_W     = dispatch_pkg::WORD_W;
    localparam int unsigned WARP_W     = dispatch_pkg::WARP_W;
    localparam int unsigned DEST_W     = dispatch_pkg::DEST_W;
    localparam int unsigned OPERAND_W  = dispatch_pkg::OPERAND_W;
    localparam int unsigned GROUPS     = LANES / NUM_LANES;
    localparam int unsigned GRP_DATA_W = NUM_LANES * WORD_W;
    localparam int unsigned TBL_WORDS  = dispatch_pkg::SFU_TABLE_WORDS;
    localparam int unsigned TBL_ADDR_W = 10;   // $clog2(TBL_WORDS)
    localparam int unsigned NUM_DESC   = dispatch_pkg::SFU_NUM_DESC;
    localparam int unsigned DESC_SEL_W = 4;    // $clog2(NUM_DESC)
    // The §2.3.2 fixed CLZ-family fraction width, in the field's own width.
    localparam logic [4:0]  CLZ_FW     = dispatch_pkg::SFU_CLZ_FW[4:0];

    // Drain-cursor reset value: the cursor starts at group 1, group 0 being the face.
    localparam logic [GROUPS-1:0] GRP1_OH = {{(GROUPS-2){1'b0}}, 1'b1, 1'b0};

    // §2.3.3 descriptor PRE / SYM / POST codes.
    localparam logic [3:0] PRE_RAW    = 4'd0;
    localparam logic [3:0] PRE_CLAMP  = 4'd1;
    localparam logic [3:0] PRE_EXP    = 4'd2;
    localparam logic [3:0] PRE_CNORM  = 4'd3;
    localparam logic [3:0] PRE_CEVEN  = 4'd4;
    localparam logic [3:0] PRE_WRAP   = 4'd5;
    localparam logic [1:0] SYM_ODD    = 2'd1;
    localparam logic [1:0] SYM_GLU    = 2'd2;
    localparam logic [1:0] SYM_COMPL  = 2'd3;
    localparam logic [2:0] POST_SHR_E = 3'd2;
    localparam logic [2:0] POST_ADD_E = 3'd4;
    localparam logic [2:0] POST_NPACK = 3'd5;

    // The §2.3.1 COMPL complement constant (the Q0.15 representation of 1.0)
    // and the WRAP quarter-point saturation value (exactly +1.0 in S Q1.14).
    localparam logic [WORD_W-1:0] COMPL_ONE = 32'd32768;
    localparam logic [WORD_W-1:0] WRAP_ONE  = 32'd16384;

    // ==== Load face and write-time descriptor decode ========================

    // genvars declared ahead of the generate region (rtl_coding_standard.md pinned subset).
    genvar gd;
    genvar gs;
    genvar gsk;

    // §2.3.3 descriptor fields, split off the incoming image word.
    logic [3:0] w_pre;
    logic [1:0] w_sym;
    logic [2:0] w_post;
    logic       w_ovf;
    logic [3:0] w_fin;
    logic [3:0] w_l2s;
    logic [9:0] w_tbase;
    logic       w_bunsg;
    logic [1:0] w_aux;
    assign w_pre   = tl_data[3:0];
    assign w_sym   = tl_data[5:4];
    assign w_post  = tl_data[8:6];
    assign w_ovf   = tl_data[9];
    assign w_fin   = tl_data[13:10];
    assign w_l2s   = tl_data[17:14];
    assign w_tbase = tl_data[27:18];
    assign w_bunsg = tl_data[28];
    assign w_aux   = tl_data[30:29];

    // PRE class one-hots, not yet qualified by the variant bit (DSEL does that: a TLOOKUP
    // forces the raw path, §2.3). A PRE code above the defined range lights no class.
    logic w_nraw;
    logic w_clamp;
    logic w_exp;
    logic w_cnorm;
    logic w_ceven;
    logic w_wrap;
    logic w_clz;
    assign w_nraw  = (w_pre != PRE_RAW);
    assign w_clamp = (w_pre == PRE_CLAMP);
    assign w_exp   = (w_pre == PRE_EXP);
    assign w_cnorm = (w_pre == PRE_CNORM);
    assign w_ceven = (w_pre == PRE_CEVEN);
    assign w_wrap  = (w_pre == PRE_WRAP);
    assign w_clz   = w_cnorm || w_ceven;

    // Result-arm classes. Only CLZ_NORM reads the POST field (EXP_SPLIT always shifts by
    // its integer part, CLZ_NORM_EVEN by e/2; CLAMP and WRAP run their own fixups), and
    // CLZ_NORM's unhandled POST codes pass the interpolant through.
    logic w_shift;
    logic w_adde;
    logic w_npack;
    logic w_clzpass;
    assign w_shift   = w_exp || w_ceven || (w_cnorm && (w_post == POST_SHR_E));
    assign w_adde    = w_cnorm && (w_post == POST_ADD_E);
    assign w_npack   = w_cnorm && (w_post == POST_NPACK);
    assign w_clzpass = w_cnorm && !w_shift && !w_adde && !w_npack;

    // SYM folds apply to CLAMP alone (WRAP carries its own half-wave sign), and the
    // linear-overflow substitution only under GLU.
    logic w_sym_odd;
    logic w_sym_glu;
    logic w_sym_compl;
    logic w_sym_any;
    logic w_ovf_sub;
    assign w_sym_odd   = w_clamp && (w_sym == SYM_ODD);
    assign w_sym_glu   = w_clamp && (w_sym == SYM_GLU);
    assign w_sym_compl = w_clamp && (w_sym == SYM_COMPL);
    assign w_sym_any   = w_sym_odd || w_sym_glu || w_sym_compl;
    assign w_ovf_sub   = w_sym_glu && w_ovf;

    // The funnel's right-shift base, 32 - net (the CLZ families add e per lane).
    // CLZ_NORM_EVEN normalizes against the half-width index, hence the extra +1.
    logic [5:0] w_shb;
    always_comb begin
        w_shb = 6'd0;
        if (w_clamp) begin
            w_shb = 6'd16 - {2'b0, w_l2s} + {2'b0, w_fin} + {4'b0, w_aux};
        end
        if (w_exp) begin
            w_shb = 6'd16 - {2'b0, w_l2s} + {2'b0, w_fin};
        end
        if (w_wrap) begin
            w_shb = 6'd30 - {2'b0, w_l2s};
        end
        if (w_cnorm) begin
            w_shb = 6'd16 - {2'b0, w_l2s};
        end
        if (w_ceven) begin
            w_shb = 6'd17 - {2'b0, w_l2s};
        end
    end

    // The intra-segment fraction width; its mask selects the top fw bits of the
    // funnel's low half.
    logic [4:0]  w_fw;
    always_comb begin
        w_fw = 5'd0;
        if (w_clamp) begin
            w_fw = {1'b0, w_fin} + {3'b0, w_aux} - {1'b0, w_l2s};
        end
        if (w_exp) begin
            w_fw = {1'b0, w_fin} - {1'b0, w_l2s};
        end
        if (w_wrap) begin
            w_fw = 5'd14 - {1'b0, w_l2s};
        end
        if (w_clz) begin
            w_fw = CLZ_FW;
        end
    end
    // Thermometer as one compare per bit: bit i of ~(16'hFFFF >> fw) is (fw >= 16 - i),
    // exact for all 32 values of fw, the saturating ones included.
    logic [15:0] w_fmask;
    generate
    for (gd = 0; gd < 16; gd++) begin : g_fmask
        assign w_fmask[gd] = (w_fw >= 5'(16 - gd));
    end
    endgenerate

    // The index mask (half-width for CLZ_NORM_EVEN) and the half-index one-hot the
    // odd-exponent case ORs in. Bit i of 16'hFFFF >> (16 - l2eff) is (l2eff > i), exact for
    // all 16 values of l2eff, including the 15 a degenerate LOG2SEGS-0 CLZ_NORM_EVEN gives.
    logic [3:0]  w_l2eff;
    logic [15:0] w_kmask;
    logic [15:0] w_l2h_oh;
    assign w_l2eff = w_ceven ? (w_l2s - 4'd1) : w_l2s;
    generate
    for (gd = 0; gd < 16; gd++) begin : g_kmask
        assign w_l2h_oh[gd] = w_ceven && (w_l2eff == 4'(gd));
        if (gd == 15) begin : g_ktop
            // A 4-bit width never exceeds 15, so bit 15 is never set.
            assign w_kmask[gd] = 1'b0;
        end else begin : g_kbit
            assign w_kmask[gd] = (w_l2eff > 4'(gd));
        end
    end
    endgenerate

    // The CLAMP domain bound, held as its largest in-range value so the compare and the
    // clamp share it. Bit i of 19'h7FFFF >> (19 - bshift) is (bshift > i); bshift spans
    // 0..18, so 19 - bshift never wraps.
    logic [4:0]  w_bshift;
    logic [18:0] w_boundm1;
    assign w_bshift = {1'b0, w_fin} + {3'b0, w_aux};
    generate
    for (gd = 0; gd < 19; gd++) begin : g_boundm1
        assign w_boundm1[gd] = (w_bshift > 5'(gd));
    end
    endgenerate

    // Delta planes 4 and 5 of the shift-amount select, derived here because their compares
    // read four and five shift-base bits. The record holds each plane's carry vector, and
    // DSEL XORs the constant k[j] pattern back in, so a zero record is still the decode of
    // the all-zero word (no position carries at base 0).
    localparam logic [WORD_W-1:0] SHDLT_KPAT4 = 32'hFFFF_0000;  // k[4]
    localparam logic [WORD_W-1:0] SHDLT_KPAT5 = 32'h0000_0000;  // k[5], k < 32

    logic [5:4][WORD_W-1:0] w_shcar;
    generate
    for (gs = 4; gs < 6; gs++) begin : g_shcar
        for (gsk = 0; gsk < WORD_W; gsk++) begin : g_shcar_pos
            localparam int unsigned KLOW = gsk % (1 << gs);
            if (KLOW == 0) begin : g_nocarry
                assign w_shcar[gs][gsk] = 1'b0;
            end else begin : g_carry
                assign w_shcar[gs][gsk] =
                    ((w_shb & 6'((1 << gs) - 1)) >= 6'((1 << gs) - KLOW));
            end
        end
    end
    endgenerate

    // The decoded record, one per descriptor slot (invariant 1).
    localparam int unsigned PD_FLAGS_W = 16;
    localparam int unsigned PD_W = PD_FLAGS_W + 4 + 6 + 2 + 16 + 16 + 16
                                   + 19 + TBL_ADDR_W + 2*WORD_W;

    logic [PD_W-1:0] w_pd;
    assign w_pd = {w_shcar, w_tbase, w_boundm1, w_l2h_oh, w_kmask, w_fmask,
                   w_aux, w_shb, w_fin,
                   w_bunsg, w_ovf_sub, w_sym_any, w_sym_compl, w_sym_glu,
                   w_sym_odd, w_clzpass, w_npack, w_adde, w_shift, w_clz,
                   w_wrap, w_ceven, w_exp, w_clamp, w_nraw};

    // Load rank between the decode and the store: a word presented in cycle N is written
    // at the edge that ends N+1, one word per cycle. Outside the freeze: loads arrive only
    // while the machine is idle.
    // no-reset (address/data/record): every consumer is qualified by ld_v_q,
    // which resets.
    logic                ld_v_q;
    logic [TBL_ADDR_W:0] ld_addr_q;
    logic [WORD_W-1:0]   ld_data_q;
    logic [PD_W-1:0]     ld_pd_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ld_v_q <= 1'b0;
        end else begin
            ld_v_q <= tl_wen;
        end
    end

    always_ff @(posedge clk) begin
        if (tl_wen) begin
            ld_addr_q <= tl_addr;
            ld_data_q <= tl_data;
            ld_pd_q   <= w_pd;
        end
    end

    logic ld_desc;
    assign ld_desc = ld_addr_q[TBL_ADDR_W];

    logic                  tbl_wen;
    logic [TBL_ADDR_W-1:0] tbl_waddr;
    assign tbl_wen   = ld_v_q && !ld_desc;
    assign tbl_waddr = ld_addr_q[TBL_ADDR_W-1:0];

    // ==== DSEL (face): record select and per-op constants ===================

    logic take;
    assign take = dp_valid_q && (dp_bundle_q.unit == dispatch_pkg::UNIT_SFU);

    logic face_wb;
    assign face_wb = dp_bundle_q.has_rd && (dp_bundle_q.rd != 5'd0);

    // §4.5 SFU op encoding: op[0] is the variant, op[4:1] the function id.
    logic                  face_pwl;
    logic [DESC_SEL_W-1:0] face_fid;
    logic [PD_W-1:0]       face_pd;
    assign face_pwl = dp_bundle_q.op[0] == dispatch_pkg::SFU_V_SFU;
    assign face_fid = dp_bundle_q.op[4:1];

    // The descriptor file: asynchronous read for the face; no reset, so the image survives
    // rst_n (§6.6); power-up all-zero decodes as RAW. Its rule (never capture a read of the
    // slot being written) holds because writes arrive only while the machine is idle; a
    // stale face_fid may alias the written slot, but nothing captures face_pd then.
    prim_ram_mlab #(
        .WIDTH(PD_W),
        .DEPTH(NUM_DESC)
    ) u_desc_file (
        .clk  (clk),
        .wen  (ld_v_q && ld_desc),
        .waddr(ld_addr_q[DESC_SEL_W-1:0]),
        .wdata(ld_pd_q),
        .raddr(face_fid),
        .rdata(face_pd)
    );

    logic                  d_nraw;
    logic                  d_clamp;
    logic                  d_exp;
    logic                  d_ceven;
    logic                  d_wrap;
    logic                  d_clz;
    logic                  d_shift;
    logic                  d_adde;
    logic                  d_npack;
    logic                  d_clzpass;
    logic                  d_sym_odd;
    logic                  d_sym_glu;
    logic                  d_sym_compl;
    logic                  d_sym_any;
    logic                  d_ovf_sub;
    logic                  d_bunsg;
    logic [3:0]            d_fin;
    logic [5:0]            d_shb;
    logic [1:0]            d_aux;
    logic [15:0]           d_fmask;
    logic [15:0]           d_kmask;
    logic [15:0]           d_l2h_oh;
    logic [18:0]           d_boundm1;
    logic [TBL_ADDR_W-1:0] d_tbase;
    logic [5:4][WORD_W-1:0] d_shcar;
    assign {d_shcar, d_tbase, d_boundm1, d_l2h_oh, d_kmask, d_fmask, d_aux,
            d_shb, d_fin,
            d_bunsg, d_ovf_sub, d_sym_any, d_sym_compl, d_sym_glu,
            d_sym_odd, d_clzpass, d_npack, d_adde, d_shift, d_clz,
            d_wrap, d_ceven, d_exp, d_clamp, d_nraw} = face_pd;

    // The variant qualification, the whole of DSEL's logic: a TLOOKUP forces the raw path
    // whatever the addressed descriptor holds.
    logic f_raw;
    logic f_clamp;
    logic f_exp;
    logic f_ceven;
    logic f_wrap;
    logic f_clz;
    logic f_shift;
    logic f_adde;
    logic f_npack;
    logic f_clzpass;
    logic f_sym_odd;
    logic f_sym_glu;
    logic f_sym_compl;
    logic f_sym_any;
    logic f_ovf_sub;
    assign f_raw       = !(face_pwl && d_nraw);
    assign f_clamp     = face_pwl && d_clamp;
    assign f_exp       = face_pwl && d_exp;
    assign f_ceven     = face_pwl && d_ceven;
    assign f_wrap      = face_pwl && d_wrap;
    assign f_clz       = face_pwl && d_clz;
    assign f_shift     = face_pwl && d_shift;
    assign f_adde      = face_pwl && d_adde;
    assign f_npack     = face_pwl && d_npack;
    assign f_clzpass   = face_pwl && d_clzpass;
    assign f_sym_odd   = face_pwl && d_sym_odd;
    assign f_sym_glu   = face_pwl && d_sym_glu;
    assign f_sym_compl = face_pwl && d_sym_compl;
    assign f_sym_any   = face_pwl && d_sym_any;
    assign f_ovf_sub   = face_pwl && d_ovf_sub;

    // The raw base: the sign-extended immediate for a TLOOKUP, the table base for a RAW
    // descriptor. Only the table-address bits are kept (the §2.3.3 wrap).
    logic [TBL_ADDR_W-1:0] f_rawbase;
    assign f_rawbase = face_pwl ? d_tbase : dp_bundle_q.imm[TBL_ADDR_W-1:0];

    // Delta masks of the shift-amount select: bit k of plane j is set when bit j of
    // shb + k differs from shb[j], i.e. k[j] XOR the carry out of the low j bits. Planes
    // 0..3 form here; planes 4 and 5 come from the record's carry vectors (w_shcar).
    logic [5:0][WORD_W-1:0] f_shdlt;
    assign f_shdlt[4] = d_shcar[4] ^ SHDLT_KPAT4;
    assign f_shdlt[5] = d_shcar[5] ^ SHDLT_KPAT5;

    // genvars declared ahead of the generate region (rtl_coding_standard.md pinned subset).
    genvar gj;
    genvar gk;
    generate
    for (gj = 0; gj < 4; gj++) begin : g_shdlt
        for (gk = 0; gk < WORD_W; gk++) begin : g_shdlt_pos
            // The carry out of the low j bits is one constant compare of the base's low j
            // bits; a position with zero low bits carries nothing, so its bit is the literal
            // k[j] (all of plane 0).
            localparam int unsigned KLOW = gk % (1 << gj);
            localparam logic        KBIT = 1'((gk >> gj) & 1);
            if (KLOW == 0) begin : g_nocarry
                assign f_shdlt[gj][gk] = KBIT;
            end else begin : g_carry
                assign f_shdlt[gj][gk] =
                    ((d_shb & 6'((1 << gj) - 1)) >= 6'((1 << gj) - KLOW))
                    ^ KBIT;
            end
        end
    end
    endgenerate

    // The plane the lane reads: bit k of plane j is bit j of the funnel amount at
    // leading-one position k (shb[j] for a non-CLZ op), so the lane's AND-OR alone yields
    // the amount.
    logic [5:0][WORD_W-1:0] f_shsel;
    generate
    for (gj = 0; gj < 6; gj++) begin : g_shsel
        assign f_shsel[gj] = {WORD_W{d_shb[gj]}}
                           ^ ({WORD_W{f_clz}} & f_shdlt[gj]);
    end
    endgenerate

    // ==== op_* rank: per-op constants held for the drain ====================

    // no-reset: every consumer is qualified by the shadow valid pipe (reset)
    // or by dr_act_q (reset), and the rank is loaded at the take that starts
    // the drain.
    logic                  op_raw_q;
    logic                  op_clamp_q;
    logic                  op_exp_q;
    logic                  op_ceven_q;
    logic                  op_wrap_q;
    logic                  op_clz_q;
    logic                  op_shift_q;
    logic                  op_adde_q;
    logic                  op_npack_q;
    logic                  op_clzpass_q;
    logic                  op_sym_odd_q;
    logic                  op_sym_glu_q;
    logic                  op_sym_compl_q;
    logic                  op_sym_any_q;
    logic                  op_ovf_sub_q;
    logic                  op_bunsg_q;
    logic [3:0]            op_fin_q;
    logic [15:0]           op_fmask_q;
    logic [15:0]           op_kmask_q;
    logic [15:0]           op_l2h_oh_q;
    logic [18:0]           op_boundm1_q;
    logic [15:0]           op_phase_q;
    logic [TBL_ADDR_W-1:0] op_tbase_q;
    logic [TBL_ADDR_W-1:0] op_rawbase_q;

    // The shift-amount planes, one per amount bit; they also carry the shift base, which
    // has no other consumer.
    logic [5:0][WORD_W-1:0] op_shsel_q;

    always_ff @(posedge clk) begin
        if (!wb_stall_q && take) begin
            op_raw_q       <= f_raw;
            op_clamp_q     <= f_clamp;
            op_exp_q       <= f_exp;
            op_ceven_q     <= f_ceven;
            op_wrap_q      <= f_wrap;
            op_clz_q       <= f_clz;
            op_shift_q     <= f_shift;
            op_adde_q      <= f_adde;
            op_npack_q     <= f_npack;
            op_clzpass_q   <= f_clzpass;
            op_sym_odd_q   <= f_sym_odd;
            op_sym_glu_q   <= f_sym_glu;
            op_sym_compl_q <= f_sym_compl;
            op_sym_any_q   <= f_sym_any;
            op_ovf_sub_q   <= f_ovf_sub;
            // Derived constants ride in unqualified: under a TLOOKUP they are dead
            // (invariant 4).
            op_bunsg_q     <= d_bunsg;
            op_fin_q       <= d_fin;
            op_shsel_q     <= f_shsel;
            op_fmask_q     <= d_fmask;
            // Cleared for a raw op, so the S2 addend is zero and the raw address rides the
            // base mux.
            op_kmask_q     <= f_raw ? 16'd0 : d_kmask;
            op_l2h_oh_q    <= d_l2h_oh;
            op_boundm1_q   <= d_boundm1;
            op_phase_q     <= {d_aux, 14'b0};
            op_tbase_q     <= d_tbase;
            op_rawbase_q   <= f_rawbase;
        end
    end

    // The EXP_SPLIT integer part when the u16 clip fires: 2^(16 - F_IN) - 1 clamped at 18
    // (§2.3.1). Derived from op_fin_q rather than stored so the zero record stays the
    // all-zero decode; lane-invariant.
    logic [4:0] isat_hi;
    always_comb begin
        case (op_fin_q)
            4'd12:   isat_hi = 5'd15;
            4'd13:   isat_hi = 5'd7;
            4'd14:   isat_hi = 5'd3;
            4'd15:   isat_hi = 5'd1;
            default: isat_hi = 5'd18;
        endcase
    end

    // The clamp threshold: u16 >> F_IN > 18 exactly when u16 >= 19 << F_IN, so the clamp
    // decision compares the operand's low half against this per-op constant. 2^16 (never
    // reached) for F_IN >= 12, where the integer part cannot exceed 15. Derived from
    // op_fin_q like isat_hi; lane-invariant.
    logic [16:0] i18_thr;
    always_comb begin
        case (op_fin_q)
            4'd0:    i18_thr = 17'h00013;
            4'd1:    i18_thr = 17'h00026;
            4'd2:    i18_thr = 17'h0004C;
            4'd3:    i18_thr = 17'h00098;
            4'd4:    i18_thr = 17'h00130;
            4'd5:    i18_thr = 17'h00260;
            4'd6:    i18_thr = 17'h004C0;
            4'd7:    i18_thr = 17'h00980;
            4'd8:    i18_thr = 17'h01300;
            4'd9:    i18_thr = 17'h02600;
            4'd10:   i18_thr = 17'h04C00;
            4'd11:   i18_thr = 17'h09800;
            default: i18_thr = 17'h10000;
        endcase
    end

    // ==== Capture rank and drain cursor =====================================

    logic              dr_act_q;
    logic [GROUPS-1:0] dr_oh_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            dr_act_q <= 1'b0;
            dr_oh_q  <= '0;
        end else if (!wb_stall_q) begin
            if (take) begin
                dr_act_q <= 1'b1;
                dr_oh_q  <= GRP1_OH;
            end else if (dr_act_q) begin
                dr_oh_q <= {dr_oh_q[GROUPS-2:0], 1'b0};
                if (dr_oh_q[GROUPS-1]) begin
                    dr_act_q <= 1'b0;
                end
            end
        end
    end

    // The op sideband captured at the face.
    // no-reset: consumed only while dr_act_q (reset) drains, and at the
    // last group's S7, qualified by the shadow valid pipe (reset).
    logic [WARP_W-1:0]    cap_warp_q;
    logic [DEST_W-1:0]    cap_dest_q;
    logic [LANES-1:0]     cap_mask_q;
    logic                 cap_wb_q;
    always_ff @(posedge clk) begin
        if (!wb_stall_q && take) begin
            cap_warp_q <= dp_bundle_q.warp;
            cap_dest_q <= dp_bundle_q.rd;
            cap_mask_q <= dp_bundle_q.active_mask;
            cap_wb_q   <= face_wb;
        end
    end

    // The operand shift rank, group-major: the face loads group k+1 into position k, and
    // every other unfrozen edge shifts one group toward position 0, so group g is at
    // position 0 during face+g. The top position holds on a shift.
    // no-reset: consumed only while dr_act_q (reset) drains, always loaded
    // at the face that raised it.
    logic [GROUPS-2:0][GRP_DATA_W-1:0] sh_q;
    always_ff @(posedge clk) begin
        if (!wb_stall_q) begin
            for (int unsigned k = 0; k < GROUPS - 1; k++) begin
                if (take) begin
                    sh_q[k] <= dp_rs1_q[(k+1)*GRP_DATA_W +: GRP_DATA_W];
                end else if (k < GROUPS - 2) begin
                    sh_q[k] <= sh_q[k+1];
                end
            end
        end
    end

    // ==== Pre-select: the group's operands into sel_q (face+g) ==============

    logic                  feed_v;
    logic                  feed_last;
    logic [GRP_DATA_W-1:0] feed_sel;

    always_comb begin
        feed_v    = take || dr_act_q;
        feed_last = !take && dr_act_q && dr_oh_q[GROUPS-1];
        feed_sel  = take ? dp_rs1_q[0 +: GRP_DATA_W] : sh_q[0];
    end

    // no-reset: consumed during S0 only, qualified by v0_q (reset).
    logic [GRP_DATA_W-1:0] sel_q;
    always_ff @(posedge clk) begin
        if (!wb_stall_q && feed_v) begin
            sel_q <= feed_sel;
        end
    end

    // ==== Shadow valid pipe (S0..S6) ========================================

    // Seven valids for eight lane stages: S7's valid is col_en_x_q.
    logic v0_q;
    logic v1_q;
    logic v2_q;
    logic v3_q;
    logic v4_q;
    logic v5_q;
    logic v6_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            v0_q <= 1'b0;
            v1_q <= 1'b0;
            v2_q <= 1'b0;
            v3_q <= 1'b0;
            v4_q <= 1'b0;
            v5_q <= 1'b0;
            v6_q <= 1'b0;
        end else if (!wb_stall_q) begin
            v0_q <= feed_v;
            v1_q <= v0_q;
            v2_q <= v1_q;
            v3_q <= v2_q;
            v4_q <= v3_q;
            v5_q <= v4_q;
            v6_q <= v5_q;
        end
    end

    // The completing flag, delayed to S6: one stage ahead of the results, because the S7
    // enables are registered off v6_q.
    // no-reset (pipe_delay): qualified by v6_q (reset) at the only consumer.
    logic s6_last;
    pipe_delay #(
        .WIDTH (1),
        .DEPTH (7)
    ) u_last_tag (
        .clk (clk),
        .en  (!wb_stall_q),
        .d   (feed_last),
        .q   (s6_last)
    );

    // The S7 result-rank shift enables: one replica of the landing valid per (group, lane)
    // slot, so each slice's enable is a local flop; replicated for fan-out, and undoing it
    // needs a fit. The completing flag is not replicated.
    logic col_last_q;
    (* dont_merge, dont_touch = "yes" *) logic [GROUPS-1:0][NUM_LANES-1:0] col_en_x_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            col_en_x_q <= '0;
            col_last_q <= 1'b0;
        end else if (!wb_stall_q) begin
            for (int unsigned g = 0; g < GROUPS; g++) begin
                col_en_x_q[g] <= {NUM_LANES{v6_q}};
            end
            col_last_q <= v6_q && s6_last;
        end
    end

    // ==== Lane datapath =====================================================

    // Per-lane S0 sideband: the unclamped magnitude and four fixup flags. Per-lane S1
    // sideband: the POST shift amount and the leading-one index.
    localparam int unsigned SB_W = WORD_W + 4;
    localparam int unsigned RB_W = 6 + 5;

    logic [NUM_LANES-1:0][WORD_W-1:0] lane_res;
    logic [NUM_LANES-1:0]             lane_unused;

    // genvars declared ahead of the generate region (rtl_coding_standard.md pinned subset).
    genvar gl;
    genvar gb;
    generate
    for (gl = 0; gl < NUM_LANES; gl++) begin : g_lane

        // ---- S0 PREP (face+1+g) -------------------------------------------
        logic [WORD_W-1:0] x;
        assign x = sel_q[gl*WORD_W +: WORD_W];

        // CLAMP: |INT_MIN| as an unsigned word is the correct magnitude. |x| = xm + neg, and
        // |x| > B is the carry out of xm + ~B + neg, so both carry chains launch off xm.
        logic              s0_neg;
        logic [WORD_W-1:0] s0_bnd;
        logic [WORD_W-1:0] s0_xm;
        logic [WORD_W-1:0] s0_xa;
        logic [WORD_W:0]   s0_cmp;
        logic              s0_over;
        logic [WORD_W-1:0] s0_xc;
        assign s0_neg  = x[WORD_W-1];
        assign s0_bnd  = {13'b0, op_boundm1_q};
        assign s0_xm   = x ^ {WORD_W{s0_neg}};
        assign s0_xa   = s0_xm + {31'b0, s0_neg};
        assign s0_cmp  = {1'b0, s0_xm} + {1'b0, ~s0_bnd} + {32'b0, s0_neg};
        assign s0_over = s0_cmp[WORD_W];
        assign s0_xc   = s0_over ? s0_bnd : s0_xa;

        // EXP_SPLIT: the u16 clip and the saturating integer part. Neither the clip nor the
        // clamp decision sits behind the shifter: a clipped operand takes isat_hi, the clamp
        // is a compare against i18_thr, and the shift runs on the raw low half.
        logic        s0_hi;
        logic [15:0] s0_u16;
        logic [4:0]  s0_ish;
        logic        s0_ibig;
        logic [4:0]  s0_isat;
        assign s0_hi   = |x[WORD_W-1:16];
        assign s0_u16  = s0_hi ? 16'hFFFF : x[15:0];
        assign s0_ish  = 5'(x[15:0] >> op_fin_q);
        assign s0_ibig = ({1'b0, x[15:0]} >= i18_thr);
        assign s0_isat = s0_hi ? isat_hi : (s0_ibig ? 5'd18 : s0_ish);

        // WRAP: the phase add, the quarter-wave fold and the exact quarter-point saturation.
        // The saturation flag is qualified by the mode because every lane computes the fold.
        logic [15:0] s0_p16;
        logic [13:0] s0_r14;
        logic [14:0] s0_t15;
        logic        s0_sat;
        logic [13:0] s0_t14;
        logic        s0_qneg;
        assign s0_p16  = x[15:0] + op_phase_q;
        assign s0_r14  = s0_p16[13:0];
        assign s0_t15  = s0_p16[14] ? (15'h4000 - {1'b0, s0_r14})
                                    : {1'b0, s0_r14};
        assign s0_sat  = op_wrap_q && s0_t15[14];
        assign s0_t14  = s0_t15[14] ? 14'h3FFF : s0_t15[13:0];
        assign s0_qneg = s0_p16[15];

        // The leading-one one-hot by prefix NOR. Bit 0 also takes u == 0, so the vector is
        // exactly one-hot for every input, which the shift-amount select relies on.
        logic [WORD_W-1:0] s0_msb_oh;
        for (gb = 0; gb < WORD_W; gb++) begin : g_msb
            if (gb == WORD_W - 1) begin : g_top
                assign s0_msb_oh[gb] = x[gb];
            end else if (gb == 0) begin : g_bot
                assign s0_msb_oh[gb] = (x[WORD_W-1:1] == '0);
            end else begin : g_mid
                assign s0_msb_oh[gb] = x[gb] && (x[WORD_W-1:gb+1] == '0);
            end
        end

        // The leading-one index e (the model's floor(log2 u), 0 for u == 0), a wired encode
        // of the one-hot. Only the POST arms read it.
        logic [4:0] s0_e;
        assign s0_e = {|(s0_msb_oh & 32'hFFFF0000),
                       |(s0_msb_oh & 32'hFF00FF00),
                       |(s0_msb_oh & 32'hF0F0F0F0),
                       |(s0_msb_oh & 32'hCCCCCCCC),
                       |(s0_msb_oh & 32'hAAAAAAAA)};

        // The funnel's right-shift amount: exactly one one-hot bit is set, so each AND-OR
        // returns that position's plane bit, which is bit j of the amount.
        logic [5:0] s0_sh;
        always_comb begin
            for (int unsigned j = 0; j < 6; j++) begin
                s0_sh[j] = |(s0_msb_oh & op_shsel_q[j]);
            end
        end

        // The prepared funnel source, one flat AND-OR over the PRE classes.
        logic [WORD_W-1:0] s0_src;
        always_comb begin
            s0_src = '0;
            if (op_exp_q) begin
                s0_src = s0_src | {16'b0, s0_u16};
            end
            if (op_clz_q) begin
                s0_src = s0_src | x;
            end
            if (op_wrap_q) begin
                s0_src = s0_src | {18'b0, s0_t14};
            end
            if (op_clamp_q) begin
                s0_src = s0_src | s0_xc;
            end
        end

        // The raw address; the §2.3.3 wrap keeps only the low bits.
        logic [TBL_ADDR_W-1:0] s0_raddr;
        assign s0_raddr = x[TBL_ADDR_W-1:0] + op_rawbase_q;

        // The p0 rank: the S1 funnel's operands and the POST shift amount's ingredients.
        // no-reset: consumed during S1 only, qualified by v1_q (reset).
        logic [WORD_W-1:0]     p0_src_q;
        logic [5:0]            p0_sh_q;
        logic [TBL_ADDR_W-1:0] p0_raddr_q;
        logic                  p0_hsel_q;
        logic [4:0]            p0_e_q;
        logic [4:0]            p0_isat_q;
        always_ff @(posedge clk) begin
            if (!wb_stall_q) begin
                p0_src_q   <= s0_src;
                p0_sh_q    <= s0_sh;
                p0_raddr_q <= s0_raddr;
                p0_hsel_q  <= op_ceven_q && s0_e[0];
                p0_e_q     <= s0_e;
                p0_isat_q  <= s0_isat;
            end
        end

        // The S0 sideband, delayed to S6 where the POST arms consume it.
        // no-reset (pipe_delay): qualified by v6_q (reset) at the consumer.
        logic [SB_W-1:0] sb_in;
        logic [SB_W-1:0] sb_out;
        assign sb_in = {s0_xa, s0_neg, s0_over, s0_sat, s0_qneg};
        pipe_delay #(
            .WIDTH (SB_W),
            .DEPTH (6)
        ) u_sb (
            .clk (clk),
            .en  (!wb_stall_q),
            .d   (sb_in),
            .q   (sb_out)
        );

        logic [WORD_W-1:0] s6_xa;
        logic              s6_neg;
        logic              s6_over;
        logic              s6_sat;
        logic              s6_qneg;
        assign {s6_xa, s6_neg, s6_over, s6_sat, s6_qneg} = sb_out;

        // ---- S1 NORM (face+2+g) -------------------------------------------
        // One funnel: {src, 32'b0} >> (32 - net) is src << net in the low word; the high word
        // is dead.
        logic [63:0]       s1_fun_src;
        logic [63:0]       s1_fun_out;
        logic [WORD_W-1:0] s1_w;
        assign s1_fun_src = {p0_src_q, 32'b0};
        assign s1_fun_out = s1_fun_src >> p0_sh_q;
        assign s1_w       = s1_fun_out[WORD_W-1:0];

        logic [15:0] s1_f16;
        logic [15:0] s1_k;
        assign s1_f16 = s1_w[15:0] & op_fmask_q;
        assign s1_k   = (s1_w[31:16] & op_kmask_q)
                      | (p0_hsel_q ? op_l2h_oh_q : 16'd0);

        // The address halves, registered separately and added in S2; the addend is zero
        // for a raw op (cleared index mask).
        logic [TBL_ADDR_W-1:0] s1_base;
        assign s1_base = op_raw_q ? p0_raddr_q : op_tbase_q;

        // no-reset: consumed during S2 only, where the table RAM's read is
        // enabled by v2_q (reset).
        logic [TBL_ADDR_W-1:0] p1_base_q;
        logic [TBL_ADDR_W-1:0] p1_k_q;
        always_ff @(posedge clk) begin
            if (!wb_stall_q) begin
                p1_base_q <= s1_base;
                p1_k_q    <= s1_k[TBL_ADDR_W-1:0];
            end
        end

        // The fraction rides to S4, where the DSP operand bank consumes it.
        // no-reset (pipe_delay): qualified by v4_q (reset) at the consumer.
        logic [15:0] s4_f16;
        pipe_delay #(
            .WIDTH (16),
            .DEPTH (3)
        ) u_f16 (
            .clk (clk),
            .en  (!wb_stall_q),
            .d   (s1_f16),
            .q   (s4_f16)
        );

        // The POST shift amount, selected here off the p0 rank; nothing reads it before S6.
        logic [5:0] s1_r;
        assign s1_r = op_exp_q   ? ({1'b0, p0_isat_q} + 6'd15)
                    : op_ceven_q ? {2'b0, p0_e_q[4:1]}
                                 : {1'b0, p0_e_q};

        // The S1 sideband, delayed to S6 (one stage shallower than the S0 sideband).
        // no-reset (pipe_delay): qualified by v6_q (reset) at the consumer.
        logic [RB_W-1:0] rb_in;
        logic [RB_W-1:0] rb_out;
        assign rb_in = {s1_r, p0_e_q};
        pipe_delay #(
            .WIDTH (RB_W),
            .DEPTH (5)
        ) u_rb (
            .clk (clk),
            .en  (!wb_stall_q),
            .d   (rb_in),
            .q   (rb_out)
        );

        logic [5:0] s6_r;
        logic [4:0] s6_e;
        assign {s6_r, s6_e} = rb_out;

        // ---- S2 ADDR / S3 DATA (face+3+g, face+4+g) -----------------------
        // The table base add, in front of the RAM's own address register; the carry out of
        // the top bit is discarded (§2.3.3 wrap).
        logic [TBL_ADDR_W-1:0] s2_addr;
        assign s2_addr = p1_base_q + p1_k_q;

        // The lane's private table copy. OUTPUT_REG = 0 keeps the freeze total (invariant 3).
        logic [WORD_W-1:0] tbl_rdata;
        prim_ram_sdp #(
            .WIDTH      (WORD_W),
            .DEPTH      (TBL_WORDS),
            .OUTPUT_REG (0)
        ) u_table (
            .clk     (clk),
            .wen     (tbl_wen),
            .waddr   (tbl_waddr),
            .wdata   (ld_data_q),
            .ren     (v2_q && !wb_stall_q),
            .raddr   (s2_addr),
            .rdata_q (tbl_rdata)
        );

        // no-reset: consumed during S4 only, qualified by v4_q (reset).
        logic [WORD_W-1:0] rd_q;
        always_ff @(posedge clk) begin
            if (!wb_stall_q) begin
                rd_q <= tbl_rdata;
            end
        end

        // The raw entry rides to S7 untouched (the §2.3 bypass).
        // no-reset (pipe_delay): qualified by col_en_x_q (reset) at the
        // consuming result-rank load.
        logic [WORD_W-1:0] s7_raw;
        pipe_delay #(
            .WIDTH (WORD_W),
            .DEPTH (3)
        ) u_raw (
            .clk (clk),
            .en  (!wb_stall_q),
            .d   (rd_q),
            .q   (s7_raw)
        );

        // ---- S4 MULT-IN / S5 PROD (face+5+g, face+6+g) ---------------------
        // The §2.3.3 entry decode: the wrapper computes slope*f16 + (2*base + 1)*2^15, which
        // is the model's (base << 16) + slope*f16 + 2^15 exactly.
        logic signed [17:0] s4_slope;
        logic signed [16:0] s4_base;
        logic signed [17:0] s4_a0;
        logic signed [17:0] s4_b0;
        logic signed [17:0] s4_a1;
        logic signed [17:0] s4_b1;
        assign s4_slope = $signed({{2{rd_q[WORD_W-1]}}, rd_q[WORD_W-1:16]});
        assign s4_base  = $signed(op_bunsg_q ? {1'b0, rd_q[15:0]}
                                             : {rd_q[15], rd_q[15:0]});
        assign s4_a0 = s4_slope;
        assign s4_b0 = $signed({2'b00, s4_f16});
        assign s4_a1 = {s4_base, 1'b1};
        assign s4_b1 = 18'sd32768;

        logic signed [36:0] s5_p;
        prim_mult18x2_s_p2 u_interp (
            .clk (clk),
            .en  (!wb_stall_q),
            .a0  (s4_a0),
            .b0  (s4_b0),
            .a1  (s4_a1),
            .b1  (s4_b1),
            .p   (s5_p)
        );

        // ---- S6 SHIFT (face+7+g) ------------------------------------------
        // The interpolant is a pure arithmetic bit-slice of the accumulator.
        logic signed [17:0] s6_interp;
        logic [WORD_W-1:0]  s6_interp_x;
        assign s6_interp   = $signed(s5_p[33:16]);
        assign s6_interp_x = {{14{s6_interp[17]}}, s6_interp};

        // One arithmetic funnel yields both the shifted value and the
        // deferred rounding bit: shifting {interp, 15'b0, 1'b0} right by R
        // puts the result in bits [32:1] and the pre-shift bit R-1 in bit 0
        // (which reads zero at R == 0, the pass-through case).
        logic signed [34:0] s6_u35;
        logic signed [34:0] s6_y35;
        logic [WORD_W-1:0]  s6_shifted;
        logic               s6_rb;
        assign s6_u35     = {s6_interp[17], s6_interp, 16'b0};
        assign s6_y35     = s6_u35 >>> s6_r;
        assign s6_shifted = s6_y35[32:1];
        assign s6_rb      = s6_y35[0];

        // The POST value: the unclamped magnitude under a linear overflow,
        // the exact quarter-point one under a WRAP saturation, else the
        // interpolant.
        logic              s6_ovf;
        logic [WORD_W-1:0] s6_v;
        assign s6_ovf = op_ovf_sub_q && s6_over;
        always_comb begin
            s6_v = '0;
            if (s6_ovf) begin
                s6_v = s6_v | s6_xa;
            end
            if (!s6_ovf && s6_sat) begin
                s6_v = s6_v | WRAP_ONE;
            end
            if (!s6_ovf && !s6_sat) begin
                s6_v = s6_v | s6_interp_x;
            end
        end

        // The adder-arm one-hots.
        logic s6_a_shift;
        logic s6_a_pass;
        logic s6_a_negv;
        logic s6_a_subxa;
        logic s6_a_compl;
        logic s6_a_adde;
        assign s6_a_shift = op_shift_q;
        assign s6_a_negv  = (op_sym_odd_q && s6_neg) || (op_wrap_q && s6_qneg);
        assign s6_a_subxa = op_sym_glu_q && s6_neg;
        assign s6_a_compl = op_sym_compl_q && s6_neg;
        assign s6_a_adde  = op_adde_q;
        assign s6_a_pass  = op_clzpass_q
                         || (op_clamp_q && !(s6_neg && op_sym_any_q))
                         || (op_wrap_q && !s6_qneg);

        // The shared adder's operands, selected in S6. Every fixup is an add: a rounded shift
        // is + roundbit, a negate ~v + 1, GLU v + ~|x| + 1, COMPL 2^15 + ~v + 1, LOG2 (e << 16)
        // + interp, a pass + 0. The shift arm is added in S7. The raw and pack arms select no
        // operand, so the adder reads zero, also the answer for an out-of-range PRE code.
        logic [WORD_W-1:0] s6_a;
        logic [WORD_W-1:0] s6_b;
        logic              s6_c;
        always_comb begin
            s6_a = '0;
            s6_b = '0;
            s6_c = 1'b0;
            if (s6_a_pass) begin
                s6_a = s6_a | s6_v;
            end
            if (s6_a_negv) begin
                s6_b = s6_b | ~s6_v;
                s6_c = s6_c | 1'b1;
            end
            if (s6_a_subxa) begin
                s6_a = s6_a | s6_v;
                s6_b = s6_b | ~s6_xa;
                s6_c = s6_c | 1'b1;
            end
            if (s6_a_compl) begin
                s6_a = s6_a | COMPL_ONE;
                s6_b = s6_b | ~s6_v;
                s6_c = s6_c | 1'b1;
            end
            if (s6_a_adde) begin
                s6_a = s6_a | {11'b0, s6_e, 16'b0};
                s6_b = s6_b | s6_v;
            end
        end

        // The NORM_PACK word (an OR, not an add — the model packs rather
        // than accumulates), formed beside the adder's operands so S7 reads
        // it straight out of the rank.
        logic [WORD_W-1:0] s6_pack;
        assign s6_pack = {11'b0, s6_e, 16'b0} | s6_v;

        // The p6 rank: the adder's operands, not their sources. no-reset:
        // consumed during S7 only, qualified by col_en_x_q (reset) at the
        // result-rank load.
        logic [WORD_W-1:0] p6_a_q;
        logic [WORD_W-1:0] p6_b_q;
        logic              p6_c_q;
        logic [WORD_W-1:0] p6_pack_q;
        logic [WORD_W-1:0] p6_sh_q;
        logic              p6_rb_q;
        logic              p6_shift_q;
        always_ff @(posedge clk) begin
            if (!wb_stall_q) begin
                p6_a_q     <= s6_a;
                p6_b_q     <= s6_b;
                p6_c_q     <= s6_c;
                p6_pack_q  <= s6_pack;
                p6_sh_q    <= s6_shifted;
                p6_rb_q    <= s6_rb;
                p6_shift_q <= s6_a_shift;
            end
        end

        // ---- S7 POST/COLLECT (face+8+g) -----------------------------------
        // One shared adder over the registered operands, the shift arm folded into its input,
        // then the result select into the §4.7 rank.
        logic [WORD_W-1:0] s7_a;
        logic [WORD_W-1:0] s7_b;
        logic              s7_c;
        logic [WORD_W-1:0] s7_sum;
        assign s7_a   = (p6_shift_q ? p6_sh_q : 32'd0) | p6_a_q;
        assign s7_b   = p6_b_q;
        assign s7_c   = (p6_shift_q && p6_rb_q) || p6_c_q;
        assign s7_sum = s7_a + s7_b + {31'b0, s7_c};

        // The result select: the raw entry, the NORM_PACK word, or the
        // adder.
        assign lane_res[gl] =
              (op_raw_q ? s7_raw : 32'd0)
            | (op_npack_q ? p6_pack_q : 32'd0)
            | ((!op_raw_q && !op_npack_q) ? s7_sum : 32'd0);

        // Structurally dead bits: the funnel's high word (the shift is a
        // left shift into the low word by construction), the accumulator's
        // guard bits above the interpolant slice and its unrounded low bits,
        // the POST funnel's sign-extension head, the index bits above the
        // table address, and the domain compare's sum (only its carry-out
        // is a result).
        assign lane_unused[gl] = ^{s1_fun_out[63:32], s5_p[36:34], s5_p[15:0],
                                   s6_y35[34:33], s1_k[15:TBL_ADDR_W],
                                   s0_cmp[WORD_W-1:0]};
    end
    endgenerate

    // ==== Collect: the §4.7 FIXED_SFU result rank and its skid rank =========

    logic                 fx_valid_q;
    logic [WARP_W-1:0]    fx_warp_q;
    logic [DEST_W-1:0]    fx_dest_q;
    logic [LANES-1:0]     fx_mask_q;
    logic [OPERAND_W-1:0] fx_data_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            fx_valid_q <= 1'b0;
        end else if (!wb_stall_q) begin
            // Valid for one unfrozen cycle; a frozen cycle holds it, and the skid rank
            // carries it if the stall arrived a cycle late. An x0 op never raises valid.
            fx_valid_q <= col_last_q && cap_wb_q;
        end
    end

    // no-reset: fx data/sideband are consumed only while fx_valid_q (reset) is high. The
    // landing enters the top group position and each lower slice takes its neighbour one
    // group up. cap_*_q is read directly (invariant 5).
    always_ff @(posedge clk) begin
        if (!wb_stall_q) begin
            for (int unsigned g = 0; g < GROUPS; g++) begin
                for (int unsigned l = 0; l < NUM_LANES; l++) begin
                    if (col_en_x_q[g][l]) begin
                        if (g == GROUPS - 1) begin
                            fx_data_q[(g*NUM_LANES + l)*WORD_W +: WORD_W]
                                <= lane_res[l];
                        end else begin
                            fx_data_q[(g*NUM_LANES + l)*WORD_W +: WORD_W]
                                <= fx_data_q[((g+1)*NUM_LANES + l)*WORD_W +: WORD_W];
                        end
                    end
                end
            end
            if (col_last_q) begin
                fx_warp_q <= cap_warp_q;
                fx_dest_q <= cap_dest_q;
                fx_mask_q <= cap_mask_q;
            end
        end
    end

    // The skid rank copies the result rank on every unfrozen edge, so on a frozen cycle it
    // holds the entry the registered stall arrived too late to hold in fx_*_q. Valid copies
    // unconditionally; payload only under fx_valid_q.
    logic                 fxs_valid_q;
    logic [WARP_W-1:0]    fxs_warp_q;
    logic [DEST_W-1:0]    fxs_dest_q;
    logic [LANES-1:0]     fxs_mask_q;
    logic [OPERAND_W-1:0] fxs_data_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            fxs_valid_q <= 1'b0;
        end else if (!wb_stall_q) begin
            fxs_valid_q <= fx_valid_q;
        end
    end

    // no-reset: fxs data/sideband are only consumed while fxs_valid_q
    // (reset) is high.
    always_ff @(posedge clk) begin
        if (!wb_stall_q) begin
            if (fx_valid_q) begin
                fxs_warp_q <= fx_warp_q;
                fxs_dest_q <= fx_dest_q;
                fxs_mask_q <= fx_mask_q;
                fxs_data_q <= fx_data_q;
            end
        end
    end

    // ---- the presented face: one select between the two adjacent ranks ------
    // keep/dont_touch hold the 2:1 select beside its two ranks so one bundle leaves the
    // unit; removing them needs a fit.
    (* keep = 1, dont_touch = "yes" *) logic                               fx_valid_x;
    (* keep = 1, dont_touch = "yes" *) logic [dispatch_pkg::WARP_W-1:0]    fx_warp_x;
    (* keep = 1, dont_touch = "yes" *) logic [dispatch_pkg::DEST_W-1:0]    fx_dest_x;
    (* keep = 1, dont_touch = "yes" *) logic [dispatch_pkg::LANES-1:0]     fx_mask_x;
    (* keep = 1, dont_touch = "yes" *) logic [dispatch_pkg::OPERAND_W-1:0] fx_data_x;
    assign fx_valid_x = wb_stall_q ? fxs_valid_q : fx_valid_q;
    assign fx_warp_x  = wb_stall_q ? fxs_warp_q  : fx_warp_q;
    assign fx_dest_x  = wb_stall_q ? fxs_dest_q  : fx_dest_q;
    // The wide selects, one band per skid replica, in dispatch_pkg's shared form.
    assign fx_mask_x = dispatch_pkg::wb_skid_mask(wb_stall_skid_q, fxs_mask_q, fx_mask_q);
    assign fx_data_x = dispatch_pkg::wb_skid_data(wb_stall_skid_q, fxs_data_q, fx_data_q);
    assign fx_valid = fx_valid_x;
    assign fx_warp  = fx_warp_x;
    assign fx_dest  = fx_dest_x;
    assign fx_mask  = fx_mask_x;
    assign fx_data  = fx_data_x;

    // rs2 carries nothing (both SFU instructions are rs1 + immediate, §2.3); pc and op[9:5]
    // carry nothing (§4.5). The immediate's high bits are checked at decode and wrapped away;
    // image bit 31 is reserved (the table write takes the full word).
    /* verilator lint_off UNUSEDSIGNAL */
    logic unused_fields;
    /* verilator lint_on UNUSEDSIGNAL */
    assign unused_fields = ^{dp_bundle_q.pc, dp_bundle_q.op[9:5],
                             dp_bundle_q.rs1, dp_bundle_q.rs2,
                             dp_bundle_q.imm[31:TBL_ADDR_W], dp_rs2_q,
                             lane_unused};

endmodule
