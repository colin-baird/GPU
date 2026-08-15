// sfu_unit — the special-function unit and its local dispatch controller
// (spec §2.3/§4.5/§4.6): the NUM_LANES-lane piecewise-linear evaluator
// (raw TLOOKUP plus the descriptor-configured PWL families — CLAMP,
// EXP_SPLIT, CLZ_NORM, CLZ_NORM_EVEN, WRAP) and the §4.7 FIXED_SFU
// writeback client. One module is both the unit and its dispatch
// controller: the lane front end holds exactly one op while the warp drains
// through in GROUPS = LANES/NUM_LANES lane-groups, so the controller is the
// drain cursor plus the single-entry result buffer. Sim mirror:
// functional/sfu_eval.cpp (the bit-exact value model) and the SFU occupancy
// model in the timing model.
//
// STRUCTURE — DSEL FACE, GROUP DRAIN, EIGHT LANE STAGES (iteration latency
// GROUPS: the scheduler's §4.3 unit-busy countdown spaces SFU issues the
// full occupancy apart; there is no accept backpressure and accept is
// unconditional — an unspaced accept, impossible from the integrated
// scheduler, would clobber the drain exactly as the sim's accept() would).
//   DSEL — the face cycle is a pure per-OP decode: the 16:1 descriptor mux
//     off the descriptor flop file by fid, the field decode, and every
//     derived per-op constant (the funnel's shift base, the fraction and
//     index masks, the CLZ_NORM_EVEN half-index one-hot, the CLAMP domain
//     bound, the WRAP phase offset, the raw base, the arm-class one-hots)
//     land in the op_* rank and stand there for the whole drain. Group 0's
//     operands go straight into sel_q; the rest of the warp and the op
//     sideband go into the cap_* rank.
//   PRE-SELECT — groups 1..GROUPS-1 are steered out of cap_rs1_q by the
//     one-hot drain cursor into sel_q, one group per cycle. The steer
//     borrows the predecessor group's S0 cycle, so it costs no schedule.
//   S0 PREP — per lane: the CLAMP magnitude/clamp compare, the u16 clip and
//     the EXP_SPLIT integer part, the WRAP phase add and quarter-wave fold,
//     the 32-bit prefix leading-one index e, the funnel shift amount, the
//     POST shift amount, and the raw address.
//   S1 NORM — per lane: ONE 32-bit bidirectional funnel produces the word
//     whose low half holds the Q0.16-aligned intra-segment fraction and
//     whose high half holds the segment index (see THE UNIFYING FUNNEL),
//     the masks extract both, the table base adds, and the raw address
//     multiplexes in.
//   S2 ADDR / S3 DATA — the address register drives every lane table RAM;
//     the entry lands in the unit-owned rd_q rank a cycle later.
//   S4 MULT-IN / S5 PROD — the entry decodes into the DSP wrapper's operand
//     bank and the wrapper's sum-of-two forms the whole interpolation
//     accumulator, rounding constant included.
//   S6 SHIFT — the POST barrel shift with its rounding bit deferred, and
//     the S7 operand-select one-hots pre-decoded and registered.
//   S7 POST/COLLECT — one flat AND-OR operand select into ONE shared 32-bit
//     adder covers every symmetry fixup and every shift arm; the raw and
//     pack arms bypass it. The group's results land in the group's slice of
//     the §4.7 result rank; the last group's landing marks the buffer valid
//     and latches the warp/dest/mask sideband beside it.
//
// THE UNIFYING FUNNEL (why the RTL looks nothing like the C model). Every
// non-raw family reduces to one bidirectional funnel shift of a prepared
// source by a net amount, producing a word W with
//     W[15:0] & fmask == f16   (the fraction, left-aligned to Q0.16)
//     W[31:16] & kmask == k    (the segment index)
// so the fraction's variable left-alignment, the index extract and every
// family's own normalization are ONE shifter. The net amount is a per-op
// constant for CLAMP (16 + log2segs - (F_IN + AUX)), EXP_SPLIT
// (16 + log2segs - F_IN) and WRAP (2 + log2segs), and per lane for the
// CLZ families (16 + log2segs - e, with e the leading-one index). The unit
// registers the RIGHT-shift amount 32 - net instead, so the funnel is a
// single 64-bit right shift of {src, 32'b0} and the CLZ case becomes an ADD
// (shb + e) rather than a subtract.
//   CLZ_NORM_EVEN collapses ONTO CLZ_NORM: forcing the normalization shift
// even is equivalent to normalizing against a half-width index
// (log2segs - 1) and OR-ing the half-index one-hot into the index when the
// leading-one index is odd — the model's two-span (Q2.30 / Q1.31) split
// produces bit-identical index and fraction fields under the same funnel,
// so there is no second datapath and no odd/even correction anywhere.
//   The interpolation itself rides the DSP wrapper's sum-of-two:
// slope*f16 + (2*base + 1)*2^15 is exactly (base << 16) + slope*f16 + 2^15,
// so the model's rounding constant costs nothing and the interpolant is the
// pure arithmetic bit-slice p[33:16] (the accumulator provably fits 34
// signed bits at every legal descriptor).
//   POST folds the same way: the shifted value is always the interpolant
// pre-scaled by 2^15 and right-shifted by one amount R — R = e for SHR_E,
// e >> 1 for SHR_E_HALF (the model's e/2 fold), min(i, 18) + 15 for SHR_I —
// and round-to-nearest is deferred to the shared adder's carry-in by the
// identity (v + 2^(R-1)) >> R == (v >> R) + v[R-1]. The SHR_I clamp at 18
// is exact, not approximate: an 18-bit interpolant shifted right by 18 or
// more rounds to zero for both signs, which is what the clamped shift
// computes.
//
// SCHEDULE (§4.7 offset form: GROUPS + STAGES + 2 = 26 at the 8-stage /
// 2-lane shape this unit ships). Issue at N → the dispatch face stands
// during N+2 (opcol's dp_* rank plus gprf_file's read-data registers) = the
// DSEL cycle → group g is pre-selected during N+2+g and enters S0 during
// N+3+g → its results land in the result rank at the end of N+10+g → the
// last group (g = GROUPS-1) lands at the end of N+GROUPS+9 and fx_*
// presents during N+GROUPS+10 = N+26, where the arbiter consumes it. The
// unit's occupancy is GROUPS + STAGES = 24.
//
// DIVERGENCE LEDGER (the standing small-divergence policy).
//   D1 — the DSEL face cycle: the descriptor decode and the per-op constant
//       derivation own a cycle of their own rather than sharing the first
//       lane stage. §2.3.4's 5-stage pipe puts descriptor decode, the full
//       PRE and the group steer in one cycle; the ALU and multiply
//       campaigns measured both halves of that cone red at 150 MHz.
//   D2 — the PRE split S0/S1: the prep arithmetic (magnitude, clamp, phase
//       fold, prefix leading-one) is separated from the normalize funnel.
//   D3 — the POST split S6/S7: the barrel shift is separated from the final
//       adder and result select.
//   Together: SFU_PIPE_DEPTH 5 → 8, per-warp occupancy 21 → GROUPS + 8
//       (= 24), §4.7 issue→writeback offset 23 → GROUPS + 10 (= 26). The
//       group-drain cadence (GROUPS cycles of accept spacing) is unchanged;
//       only the completion offset and the occupancy moved.
//   D4 — out-of-range table reads WRAP to the low table-address bits. The
//       address into the segment table is always those bits, with no range
//       check, no flag and no zero mask anywhere; the model's
//       LookupTable::read returns 0 for an index at or above the table
//       depth, and spec §2.3.3 describes the same. No workload issues an
//       out-of-range lookup, and the check would cost a compare and a mask
//       on the address path's only cycle.
// Ledger state: D1-D4 OPEN — sim (sfu::SFU_PIPE_DEPTH, the occupancy and
// offset tables, LookupTable::read) and spec §2.3.3/§2.3.4/§4.3/§4.6/§4.7
// carry the 5/21/23 shape and the zero-fill read; realignment is owed at
// this unit's convergence, together with the reference traces.
//
// SELF-SELECT (§4.5 pull model). The unit acts iff dp_valid_q and
// dp_bundle_q.unit == dispatch_pkg::UNIT_SFU. No accept backpressure.
// The unit is one-source: dp_rs2_q carries nothing for either SFU
// instruction (both are rs1 + immediate, §2.3) and folds away.
//
// FREEZE (§4.7 writeback stall). wb_stall gates the cap and op ranks, the
// drain cursor, sel_q, every lane rank, the table RAMs' read enable, the
// rd_q rank, the DSP wrapper's en, the shadow/sideband pipes and the result
// rank, so a stalled cycle holds the due result for the arbiter and every
// in-flight group. The table RAMs are instantiated at OUTPUT_REG = 0
// precisely so the freeze is total: their single internal register updates
// only on an ACCEPTED read, which the gated ren controls, whereas the
// block's own output register advances unconditionally and would let a
// following group's entry overwrite a frozen consumer's data. The result
// rank's overwrite on the next non-stalled edge IS the consume: the
// arbiter's take is a pure read (§4.7 hold-until-take), so no fx_take pin
// exists here. The unit has no once-per-op side effects, so it needs no
// was_stalled_q dedup.
//
// NO COMPLETING-SIDEBAND DELAY CHAIN. multiply_unit delays the completing
// op's warp/dest/mask beside its last group because its cap rank can be
// overwritten before that group lands. Here it provably cannot: the §4.3
// countdown spaces accepts by the full occupancy GROUPS + 8, the last
// group's S7 cycle is face + GROUPS + 7, and the successor's face — the
// only writer of cap_* — is no earlier than face + GROUPS + 8. The last
// landing edge therefore reads a cap rank that is still the completing
// op's, with one full cycle of margin, and S7 reads cap_*_q directly.
//
// x0 / NO-WRITEBACK (§4.7): an op with !has_rd or rd == x0 drains normally
// (it consumed its issue slot and the lane front end) but leaves the
// result buffer invalid — it reserved no bitmap slot and must occupy no
// port cycle.
//
// PANIC-DRAIN QUERY (§4.5, timing row 3): dr_act_q || v0_q..v7_q ||
// fx_valid_q is the unit's occupancy — an op in its DSEL face cycle is
// still opcol's dp_valid_q. No dedicated busy port.
//
// PROVISIONAL LOAD FACE (tl_*; flagged until its owner lands, TB-driven at
// bring-up — the alu_unit jn_*/tm_* precedent). The §2.3.3 host image is a
// single DMA stream; the CSR/DMA RTL does not exist yet, so the image
// arrives here as a raw write port. INPUT CONTRACT: host-load before kernel
// launch only. A load concurrent with a drain is UNDEFINED — no arbitration
// hardware exists, and the read and write ports of a lane's table RAM
// collide by the wrapper's own documented rule. Image words below the table
// depth address every lane's table copy (the copies are identical by
// construction: one write lands in all of them); words at or above it route
// to the descriptor file regardless of the configured table size, which is
// the §2.3.3 image-decode rule.
//
// STORAGE. Each lane owns a PRIVATE table copy (prim_ram_sdp,
// OUTPUT_REG = 0) — the read ports are independent per lane and an M10K
// cannot serve more than 1R+1W at this width, so replication is the only
// mapping. The 16 descriptors are a flop file, not RAM: the face needs one
// of them COMBINATIONALLY and they reset to zero, which is exactly the
// model's unconfigured-descriptor state (an all-zero descriptor decodes as
// RAW, spec §2.3.3).
//
// DEGENERATE DESCRIPTORS. Field combinations the golden model itself leaves
// undefined — a fraction width wider than 16 (F_IN below LOG2SEGS, or
// F_IN + AUX below it), CLZ_NORM_EVEN with LOG2SEGS = 0 — produce a
// bounded but unspecified result here: every derived quantity is a wrapped
// fixed-width value, no logic depends on X, and no state escapes the op.
// Bit-exactness against the model is claimed over model-defined
// configurations only. A PRE code outside the defined range selects no
// result arm at all, so the shared adder reads zero — which is the model's
// own default-arm answer.
//
// OUT-OF-DOMAIN INPUTS. The CLZ-normalized families are specified over
// u32 >= 1 (§2.3.2; the model's leading-one helper documents the same
// precondition). At rs1 == 0 the model's CLZ_NORM path still agrees with
// this unit — both read segment 0 with a zero fraction — but its
// CLZ_NORM_EVEN path forms a NEGATIVE segment index (the per-octave offset
// subtracts the missing leading bit), addressing outside the table
// entirely, where this unit reads segment 0. RSQRT(0) is therefore the one
// input at which the two implementations differ by construction, and it is
// outside the architected input domain.
//
// GEOMETRY. NUM_LANES must divide LANES with GROUPS = LANES/NUM_LANES >= 2
// (the warp-wide NUM_LANES = 32 shape is deliberately out of scope — the
// unit is narrow by design, §2.3.4). WORD_W = 32 is structural here, not
// parametric: the 18-bit interpolant, the 2^15 pre-scale and the leading-one
// encode are all sized to the 32-bit word the ISA defines.
module sfu_unit #(
    parameter int unsigned NUM_LANES = dispatch_pkg::SFU_LANES  // §2.3.4
) (
    input  logic                                   clk,
    input  logic                                   rst_n,

    // Dispatch face in (REGISTERED forward: opcol's sideband rank + the
    // GPRF read-data registers, spec §4.4/§4.5; held through a stall by the
    // producers' own freeze). rs1 carries the evaluated arguments; rs2 is
    // unused (§2.3 — both SFU instructions are rs1 + immediate).
    input  logic                                   dp_valid_q,
    input  dispatch_pkg::dispatch_bundle_t         dp_bundle_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     dp_rs1_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     dp_rs2_q,

    // Table/descriptor load face in (PROVISIONAL — future CSR/DMA host
    // loader, §2.3.3/§6.2; REGISTERED forward by its producer, TB-driven at
    // bring-up; header input contract: before launch only).
    input  logic                                   tl_wen,
    input  logic [dispatch_pkg::SFU_LD_ADDR_W-1:0] tl_addr,
    input  logic [dispatch_pkg::WORD_W-1:0]        tl_data,

    // §4.7 FIXED_SFU client face out (REGISTERED forward: wb_arbiter's
    // fx_*[FIXED_SFU] slice; hold-until-take under the freeze).
    output logic                                   fx_valid_q,
    output logic [dispatch_pkg::WARP_W-1:0]        fx_warp_q,
    output logic [dispatch_pkg::DEST_W-1:0]        fx_dest_q,
    output logic [dispatch_pkg::LANES-1:0]         fx_mask_q,
    output logic [dispatch_pkg::OPERAND_W-1:0]     fx_data_q,

    // Backward control in (COMBINATIONAL: wb_arbiter's §4.7 stall;
    // asserted = blocking — gates every register and every enable).
    input  logic                                   wb_stall
);

    // Geometry aliases (no import — the frontend-intersection subset,
    // rtl_coding_standard.md § Imports).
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

    // Drain-cursor one-hot constants (GROUPS >= 2 by the header constraint).
    localparam logic [GROUPS-1:0] GRP0_OH = {{(GROUPS-1){1'b0}}, 1'b1};
    localparam logic [GROUPS-1:0] GRP1_OH = GRP0_OH << 1;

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

    // =========================================================================
    // The descriptor flop file and the PROVISIONAL load face
    // =========================================================================

    // Reset to zero: an all-zero descriptor decodes as RAW, which IS the
    // §2.3.3 unconfigured-slot behavior (legacy TLOOKUP over the table
    // region), so this power-up state is architecturally meaningful rather
    // than qualified out.
    logic [NUM_DESC-1:0][WORD_W-1:0] desc_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            desc_q <= '0;
        end else if (tl_wen && tl_addr[TBL_ADDR_W]) begin
            desc_q[tl_addr[DESC_SEL_W-1:0]] <= tl_data;
        end
    end

    logic                  tbl_wen;
    logic [TBL_ADDR_W-1:0] tbl_waddr;
    assign tbl_wen   = tl_wen && !tl_addr[TBL_ADDR_W];
    assign tbl_waddr = tl_addr[TBL_ADDR_W-1:0];

    // =========================================================================
    // DSEL — the face cycle: descriptor decode and the per-op constants
    // =========================================================================

    logic take;
    assign take = dp_valid_q && (dp_bundle_q.unit == dispatch_pkg::UNIT_SFU);

    logic face_wb;
    assign face_wb = dp_bundle_q.has_rd && (dp_bundle_q.rd != 5'd0);

    // §4.5 SFU op encoding: op[0] is the variant, op[4:1] the function id.
    logic                  face_pwl;
    logic [DESC_SEL_W-1:0] face_fid;
    logic [WORD_W-1:0]     face_desc;
    assign face_pwl  = dp_bundle_q.op[0] == dispatch_pkg::SFU_V_SFU;
    assign face_fid  = dp_bundle_q.op[4:1];
    assign face_desc = desc_q[face_fid];

    // §2.3.3 descriptor fields.
    logic [3:0] d_pre;
    logic [1:0] d_sym;
    logic [2:0] d_post;
    logic       d_ovf;
    logic [3:0] d_fin;
    logic [3:0] d_l2s;
    logic [9:0] d_tbase;
    logic       d_bunsg;
    logic [1:0] d_aux;
    assign d_pre   = face_desc[3:0];
    assign d_sym   = face_desc[5:4];
    assign d_post  = face_desc[8:6];
    assign d_ovf   = face_desc[9];
    assign d_fin   = face_desc[13:10];
    assign d_l2s   = face_desc[17:14];
    assign d_tbase = face_desc[27:18];
    assign d_bunsg = face_desc[28];
    assign d_aux   = face_desc[30:29];

    // PRE class one-hots. A TLOOKUP forces the raw path before the
    // descriptor is consulted (§2.3: funct3 0 is byte-for-byte the legacy
    // read), so every PWL class is qualified by the variant bit. A PRE code
    // above the defined range lights NO class — the header's zero answer.
    logic f_raw;
    logic f_clamp;
    logic f_exp;
    logic f_cnorm;
    logic f_ceven;
    logic f_wrap;
    logic f_clz;
    assign f_raw   = !face_pwl || (d_pre == PRE_RAW);
    assign f_clamp = face_pwl && (d_pre == PRE_CLAMP);
    assign f_exp   = face_pwl && (d_pre == PRE_EXP);
    assign f_cnorm = face_pwl && (d_pre == PRE_CNORM);
    assign f_ceven = face_pwl && (d_pre == PRE_CEVEN);
    assign f_wrap  = face_pwl && (d_pre == PRE_WRAP);
    assign f_clz   = f_cnorm || f_ceven;

    // Result-arm classes. The model dispatches POST off the PRE mode: only
    // CLZ_NORM consults the descriptor's POST field at all (EXP_SPLIT always
    // rounds-and-shifts by its integer part, CLZ_NORM_EVEN always shifts by
    // e/2, CLAMP and WRAP always run their own fixups), and CLZ_NORM's
    // unhandled POST codes pass the interpolant through.
    logic f_shift;
    logic f_adde;
    logic f_npack;
    logic f_clzpass;
    assign f_shift   = f_exp || f_ceven || (f_cnorm && (d_post == POST_SHR_E));
    assign f_adde    = f_cnorm && (d_post == POST_ADD_E);
    assign f_npack   = f_cnorm && (d_post == POST_NPACK);
    assign f_clzpass = f_cnorm && !f_shift && !f_adde && !f_npack;

    // SYM folds apply to the CLAMP family alone (the model's WRAP path
    // carries its own half-wave sign and ignores SYM entirely), and the
    // linear-overflow substitution applies only under GLU.
    logic f_sym_odd;
    logic f_sym_glu;
    logic f_sym_compl;
    logic f_sym_any;
    logic f_ovf_sub;
    assign f_sym_odd   = f_clamp && (d_sym == SYM_ODD);
    assign f_sym_glu   = f_clamp && (d_sym == SYM_GLU);
    assign f_sym_compl = f_clamp && (d_sym == SYM_COMPL);
    assign f_sym_any   = f_sym_odd || f_sym_glu || f_sym_compl;
    assign f_ovf_sub   = f_sym_glu && d_ovf;

    // The funnel's RIGHT-shift base, 32 - net (the CLZ families add e to it
    // per lane; every other family uses it as-is). CLZ_NORM_EVEN normalizes
    // against the half-width index, hence the extra +1.
    logic [5:0] f_shb;
    always_comb begin
        f_shb = 6'd0;
        if (f_clamp) begin
            f_shb = 6'd16 - {2'b0, d_l2s} + {2'b0, d_fin} + {4'b0, d_aux};
        end
        if (f_exp) begin
            f_shb = 6'd16 - {2'b0, d_l2s} + {2'b0, d_fin};
        end
        if (f_wrap) begin
            f_shb = 6'd30 - {2'b0, d_l2s};
        end
        if (f_cnorm) begin
            f_shb = 6'd16 - {2'b0, d_l2s};
        end
        if (f_ceven) begin
            f_shb = 6'd17 - {2'b0, d_l2s};
        end
    end

    // The intra-segment fraction width, and from it the mask that selects
    // the left-aligned fraction out of the funnel's low half (the top fw
    // bits of the low half).
    logic [4:0]  f_fw;
    logic [15:0] f_fmask;
    always_comb begin
        f_fw = 5'd0;
        if (f_clamp) begin
            f_fw = {1'b0, d_fin} + {3'b0, d_aux} - {1'b0, d_l2s};
        end
        if (f_exp) begin
            f_fw = {1'b0, d_fin} - {1'b0, d_l2s};
        end
        if (f_wrap) begin
            f_fw = 5'd14 - {1'b0, d_l2s};
        end
        if (f_clz) begin
            f_fw = CLZ_FW;
        end
    end
    assign f_fmask = ~(16'hFFFF >> f_fw);

    // The index mask (the half-width index for CLZ_NORM_EVEN) and the
    // half-index one-hot that the odd-exponent case ORs in.
    logic [3:0]  f_l2eff;
    logic [15:0] f_kmask;
    logic [15:0] f_l2h_oh;
    assign f_l2eff  = f_ceven ? (d_l2s - 4'd1) : d_l2s;
    assign f_kmask  = 16'hFFFF >> (5'd16 - {1'b0, f_l2eff});
    assign f_l2h_oh = f_ceven ? (16'd1 << f_l2eff) : 16'd0;

    // The CLAMP domain bound, held as its largest in-range value so the
    // compare and the clamp share one constant.
    logic [4:0]  f_bshift;
    logic [18:0] f_boundm1;
    assign f_bshift  = {1'b0, d_fin} + {3'b0, d_aux};
    assign f_boundm1 = 19'h7FFFF >> (5'd19 - f_bshift);

    // The raw base: the sign-extended immediate for a TLOOKUP, the
    // descriptor's table base for a RAW descriptor. Only the bits the table
    // address keeps survive — the low bits of a sum are the sum of the low
    // bits, so the D4 wrap makes the full 32-bit add unnecessary.
    logic [TBL_ADDR_W-1:0] f_rawbase;
    assign f_rawbase = face_pwl ? d_tbase : dp_bundle_q.imm[TBL_ADDR_W-1:0];

    // =========================================================================
    // The op_* rank: the whole drain's per-op constants, loaded at the face
    // =========================================================================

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
    logic [5:0]            op_shb_q;
    logic [15:0]           op_fmask_q;
    logic [15:0]           op_kmask_q;
    logic [15:0]           op_l2h_oh_q;
    logic [18:0]           op_boundm1_q;
    logic [15:0]           op_phase_q;
    logic [TBL_ADDR_W-1:0] op_tbase_q;
    logic [TBL_ADDR_W-1:0] op_rawbase_q;

    always_ff @(posedge clk) begin
        if (!wb_stall && take) begin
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
            op_bunsg_q     <= d_bunsg;
            op_fin_q       <= d_fin;
            op_shb_q       <= f_shb;
            op_fmask_q     <= f_fmask;
            op_kmask_q     <= f_kmask;
            op_l2h_oh_q    <= f_l2h_oh;
            op_boundm1_q   <= f_boundm1;
            op_phase_q     <= {d_aux, 14'b0};
            op_tbase_q     <= d_tbase;
            op_rawbase_q   <= f_rawbase;
        end
    end

    // =========================================================================
    // Capture rank + drain cursor
    // =========================================================================

    logic              dr_act_q;
    logic [GROUPS-1:0] dr_oh_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            dr_act_q <= 1'b0;
            dr_oh_q  <= '0;
        end else if (!wb_stall) begin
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

    // no-reset: the cap rank is only consumed while dr_act_q (reset) selects
    // it, and its sideband only at the last group's S7, qualified by the
    // shadow valid pipe (reset). Group 0's operand slice is never read from
    // here (the face feeds group 0 directly) and trims away.
    logic [OPERAND_W-1:0] cap_rs1_q;
    logic [WARP_W-1:0]    cap_warp_q;
    logic [DEST_W-1:0]    cap_dest_q;
    logic [LANES-1:0]     cap_mask_q;
    logic                 cap_wb_q;
    always_ff @(posedge clk) begin
        if (!wb_stall && take) begin
            cap_rs1_q  <= dp_rs1_q;
            cap_warp_q <= dp_bundle_q.warp;
            cap_dest_q <= dp_bundle_q.rd;
            cap_mask_q <= dp_bundle_q.active_mask;
            cap_wb_q   <= face_wb;
        end
    end

    // =========================================================================
    // PRE-SELECT — the group's operands into sel_q (the S0 launch register)
    // =========================================================================

    logic                  feed_v;
    logic                  feed_last;
    logic [GROUPS-1:0]     feed_grp_oh;
    logic [GRP_DATA_W-1:0] feed_sel;

    // The drain read is a flat AND-OR under the one-hot cursor (group 0's
    // arm intentionally absent — the face feeds it).
    logic [GRP_DATA_W-1:0] drain_sel;
    always_comb begin
        drain_sel = '0;
        for (int unsigned g = 1; g < GROUPS; g++) begin
            if (dr_oh_q[g]) begin
                drain_sel = drain_sel | cap_rs1_q[g*GRP_DATA_W +: GRP_DATA_W];
            end
        end
    end

    always_comb begin
        feed_v      = take || dr_act_q;
        feed_last   = !take && dr_act_q && dr_oh_q[GROUPS-1];
        feed_grp_oh = take ? GRP0_OH : dr_oh_q;
        feed_sel    = take ? dp_rs1_q[0 +: GRP_DATA_W] : drain_sel;
    end

    // no-reset: consumed during S0 only, qualified by v0_q (reset).
    logic [GRP_DATA_W-1:0] sel_q;
    always_ff @(posedge clk) begin
        if (!wb_stall && feed_v) begin
            sel_q <= feed_sel;
        end
    end

    // =========================================================================
    // The shadow valid pipe (one register per lane stage)
    // =========================================================================

    logic v0_q;
    logic v1_q;
    logic v2_q;
    logic v3_q;
    logic v4_q;
    logic v5_q;
    logic v6_q;
    logic v7_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            v0_q <= 1'b0;
            v1_q <= 1'b0;
            v2_q <= 1'b0;
            v3_q <= 1'b0;
            v4_q <= 1'b0;
            v5_q <= 1'b0;
            v6_q <= 1'b0;
            v7_q <= 1'b0;
        end else if (!wb_stall) begin
            v0_q <= feed_v;
            v1_q <= v0_q;
            v2_q <= v1_q;
            v3_q <= v2_q;
            v4_q <= v3_q;
            v5_q <= v4_q;
            v6_q <= v5_q;
            v7_q <= v6_q;
        end
    end

    // The landing group's one-hot and the completing flag, delayed beside
    // the lane pipe so they arrive with the group's results at S7.
    // no-reset (pipe_delay): qualified by v7_q (reset) at the only consumer.
    logic [GROUPS:0] s7_tag;
    pipe_delay #(
        .WIDTH (GROUPS + 1),
        .DEPTH (8)
    ) u_grp_tag (
        .clk (clk),
        .en  (!wb_stall),
        .d   ({feed_last, feed_grp_oh}),
        .q   (s7_tag)
    );

    logic              s7_last;
    logic [GROUPS-1:0] s7_grp_oh;
    assign s7_last   = s7_tag[GROUPS];
    assign s7_grp_oh = s7_tag[GROUPS-1:0];

    // =========================================================================
    // The lane datapath
    // =========================================================================

    // Per-lane S0 sideband width: the POST shift amount, the leading-one
    // index, the unclamped magnitude and the four fixup flags.
    localparam int unsigned SB_W = 6 + 5 + WORD_W + 4;

    logic [NUM_LANES-1:0][WORD_W-1:0] lane_res;
    logic [NUM_LANES-1:0]             lane_unused;

    // genvar declarations outside the generate region entirely (the Quartus
    // frontend gap the coding standard pins).
    genvar gl;
    genvar gb;
    generate
    for (gl = 0; gl < NUM_LANES; gl++) begin : g_lane

        // ---- S0 PREP -------------------------------------------------------
        logic [WORD_W-1:0] x;
        assign x = sel_q[gl*WORD_W +: WORD_W];

        // CLAMP: sign/magnitude, the domain compare and the clamp. |INT_MIN|
        // is its own two's complement, which IS the correct magnitude as an
        // unsigned word, so no special case exists.
        logic              s0_neg;
        logic [WORD_W-1:0] s0_xa;
        logic              s0_over;
        logic [WORD_W-1:0] s0_xc;
        assign s0_neg  = x[WORD_W-1];
        assign s0_xa   = s0_neg ? (32'd0 - x) : x;
        assign s0_over = s0_xa > {13'b0, op_boundm1_q};
        assign s0_xc   = s0_over ? {13'b0, op_boundm1_q} : s0_xa;

        // EXP_SPLIT: the u16 magnitude clip and the integer part that drives
        // the POST shift. The clamp at 18 is the header's exactness note.
        logic [15:0] s0_u16;
        logic [15:0] s0_ifull;
        logic        s0_ibig;
        logic [4:0]  s0_isat;
        assign s0_u16   = (|x[WORD_W-1:16]) ? 16'hFFFF : x[15:0];
        assign s0_ifull = s0_u16 >> op_fin_q;
        assign s0_ibig  = (|s0_ifull[15:5]) || (s0_ifull[4:0] > 5'd18);
        assign s0_isat  = s0_ibig ? 5'd18 : s0_ifull[4:0];

        // WRAP: the phase offset add, the turn mask (free — a 16-bit add),
        // the quarter-wave fold and the exact quarter-point saturation. The
        // saturation flag is qualified by the mode here, because every lane
        // computes this fold whatever the descriptor says.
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

        // The leading-one index e (the model's floor(log2 u), 0 for u == 0):
        // a per-bit prefix NOR one-hot, then a wired encode (bit j of the
        // index is the OR of the one-hot positions whose index has bit j).
        logic [WORD_W-1:0] s0_msb_oh;
        for (gb = 0; gb < WORD_W; gb++) begin : g_msb
            if (gb == WORD_W - 1) begin : g_top
                assign s0_msb_oh[gb] = x[gb];
            end else begin : g_mid
                assign s0_msb_oh[gb] = x[gb] && (x[WORD_W-1:gb+1] == '0);
            end
        end
        logic [4:0] s0_e;
        assign s0_e = {|(s0_msb_oh & 32'hFFFF0000),
                       |(s0_msb_oh & 32'hFF00FF00),
                       |(s0_msb_oh & 32'hF0F0F0F0),
                       |(s0_msb_oh & 32'hCCCCCCCC),
                       |(s0_msb_oh & 32'hAAAAAAAA)};

        // The funnel's right-shift amount and the POST shift amount.
        logic [4:0] s0_eadd;
        logic [5:0] s0_sh;
        logic [5:0] s0_r;
        assign s0_eadd = op_clz_q ? s0_e : 5'd0;
        assign s0_sh   = op_shb_q + {1'b0, s0_eadd};
        assign s0_r    = op_exp_q   ? ({1'b0, s0_isat} + 6'd15)
                       : op_ceven_q ? {2'b0, s0_e[4:1]}
                                    : {1'b0, s0_e};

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

        // The raw address: the D4 wrap makes the low table-address bits of
        // the sum the whole answer.
        logic [TBL_ADDR_W-1:0] s0_raddr;
        assign s0_raddr = x[TBL_ADDR_W-1:0] + op_rawbase_q;

        // The p0 rank — the S1 funnel's launch registers.
        // no-reset: consumed during S1 only, qualified by v1_q (reset).
        logic [WORD_W-1:0]     p0_src_q;
        logic [5:0]            p0_sh_q;
        logic [TBL_ADDR_W-1:0] p0_raddr_q;
        logic                  p0_hsel_q;
        always_ff @(posedge clk) begin
            if (!wb_stall) begin
                p0_src_q   <= s0_src;
                p0_sh_q    <= s0_sh;
                p0_raddr_q <= s0_raddr;
                p0_hsel_q  <= op_ceven_q && s0_e[0];
            end
        end

        // The S0 sideband, delayed to S6 where the POST arms consume it.
        // no-reset (pipe_delay): qualified by v6_q (reset) at the consumer.
        logic [SB_W-1:0] sb_in;
        logic [SB_W-1:0] sb_out;
        assign sb_in = {s0_r, s0_e, s0_xa, s0_neg, s0_over, s0_sat, s0_qneg};
        pipe_delay #(
            .WIDTH (SB_W),
            .DEPTH (6)
        ) u_sb (
            .clk (clk),
            .en  (!wb_stall),
            .d   (sb_in),
            .q   (sb_out)
        );

        logic [5:0]        s6_r;
        logic [4:0]        s6_e;
        logic [WORD_W-1:0] s6_xa;
        logic              s6_neg;
        logic              s6_over;
        logic              s6_sat;
        logic              s6_qneg;
        assign {s6_r, s6_e, s6_xa, s6_neg, s6_over, s6_sat, s6_qneg} = sb_out;

        // ---- S1 NORM -------------------------------------------------------
        // ONE bidirectional funnel: {src, 32'b0} right-shifted by 32 - net
        // reproduces a left shift by net in its low word. The high word is
        // structurally dead (folded below).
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

        logic [TBL_ADDR_W-1:0] s1_sum;
        logic [TBL_ADDR_W-1:0] s1_addr;
        assign s1_sum  = op_tbase_q + s1_k[TBL_ADDR_W-1:0];
        assign s1_addr = op_raw_q ? p0_raddr_q : s1_sum;

        // no-reset: drives the table RAM's address, whose read is enabled by
        // v2_q (reset).
        logic [TBL_ADDR_W-1:0] p1_addr_q;
        always_ff @(posedge clk) begin
            if (!wb_stall) begin
                p1_addr_q <= s1_addr;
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
            .en  (!wb_stall),
            .d   (s1_f16),
            .q   (s4_f16)
        );

        // ---- S2 ADDR / S3 DATA ---------------------------------------------
        // The lane's private table copy. OUTPUT_REG = 0 is load-bearing (see
        // FREEZE in the header): the block's own output register advances
        // unconditionally, this one updates only on an accepted read.
        logic [WORD_W-1:0] tbl_rdata;
        prim_ram_sdp #(
            .WIDTH      (WORD_W),
            .DEPTH      (TBL_WORDS),
            .OUTPUT_REG (0)
        ) u_table (
            .clk     (clk),
            .wen     (tbl_wen),
            .waddr   (tbl_waddr),
            .wdata   (tl_data),
            .ren     (v2_q && !wb_stall),
            .raddr   (p1_addr_q),
            .rdata_q (tbl_rdata)
        );

        // no-reset: consumed during S4 only, qualified by v4_q (reset).
        logic [WORD_W-1:0] rd_q;
        always_ff @(posedge clk) begin
            if (!wb_stall) begin
                rd_q <= tbl_rdata;
            end
        end

        // The raw entry rides to S7 untouched (the §2.3 bypass).
        // no-reset (pipe_delay): qualified by v7_q (reset) at the consumer.
        logic [WORD_W-1:0] s7_raw;
        pipe_delay #(
            .WIDTH (WORD_W),
            .DEPTH (3)
        ) u_raw (
            .clk (clk),
            .en  (!wb_stall),
            .d   (rd_q),
            .q   (s7_raw)
        );

        // ---- S4 MULT-IN / S5 PROD ------------------------------------------
        // The §2.3.3 entry decode and the sum-of-two operand map: the
        // wrapper computes slope*f16 + (2*base + 1)*2^15, which is the
        // model's (base << 16) + slope*f16 + 2^15 exactly.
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
            .en  (!wb_stall),
            .a0  (s4_a0),
            .b0  (s4_b0),
            .a1  (s4_a1),
            .b1  (s4_b1),
            .p   (s5_p)
        );

        // ---- S6 SHIFT ------------------------------------------------------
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

        // The S7 adder-arm one-hot, pre-decoded here so S7 is a flat select
        // into the adder.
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

        // The p6 rank. no-reset: consumed during S7 only, qualified by v7_q
        // (reset).
        logic [WORD_W-1:0] p6_v_q;
        logic [WORD_W-1:0] p6_xa_q;
        logic [WORD_W-1:0] p6_sh_q;
        logic              p6_rb_q;
        logic [4:0]        p6_e_q;
        logic              p6_shift_q;
        logic              p6_pass_q;
        logic              p6_negv_q;
        logic              p6_subxa_q;
        logic              p6_compl_q;
        logic              p6_adde_q;
        always_ff @(posedge clk) begin
            if (!wb_stall) begin
                p6_v_q     <= s6_v;
                p6_xa_q    <= s6_xa;
                p6_sh_q    <= s6_shifted;
                p6_rb_q    <= s6_rb;
                p6_e_q     <= s6_e;
                p6_shift_q <= s6_a_shift;
                p6_pass_q  <= s6_a_pass;
                p6_negv_q  <= s6_a_negv;
                p6_subxa_q <= s6_a_subxa;
                p6_compl_q <= s6_a_compl;
                p6_adde_q  <= s6_a_adde;
            end
        end

        // ---- S7 POST/COLLECT -----------------------------------------------
        // One flat AND-OR operand select under the registered one-hots into
        // ONE shared 32-bit adder. Every fixup is an add: a deferred-round
        // shift is + roundbit, an ODD or half-wave negate is ~v + 1, a GLU
        // fold is v + ~|x| + 1, a COMPL fold is 2^15 + ~v + 1, LOG2's
        // exponent add is (e << 16) + interp, and a pass is + 0. The raw and
        // pack arms select no operand, so the adder reads zero under them —
        // which is also the answer an out-of-range PRE code needs.
        logic [WORD_W-1:0] s7_a;
        logic [WORD_W-1:0] s7_b;
        logic              s7_c;
        always_comb begin
            s7_a = '0;
            s7_b = '0;
            s7_c = 1'b0;
            if (p6_shift_q) begin
                s7_a = s7_a | p6_sh_q;
                s7_c = s7_c | p6_rb_q;
            end
            if (p6_pass_q) begin
                s7_a = s7_a | p6_v_q;
            end
            if (p6_negv_q) begin
                s7_b = s7_b | ~p6_v_q;
                s7_c = s7_c | 1'b1;
            end
            if (p6_subxa_q) begin
                s7_a = s7_a | p6_v_q;
                s7_b = s7_b | ~p6_xa_q;
                s7_c = s7_c | 1'b1;
            end
            if (p6_compl_q) begin
                s7_a = s7_a | COMPL_ONE;
                s7_b = s7_b | ~p6_v_q;
                s7_c = s7_c | 1'b1;
            end
            if (p6_adde_q) begin
                s7_a = s7_a | {11'b0, p6_e_q, 16'b0};
                s7_b = s7_b | p6_v_q;
            end
        end

        logic [WORD_W-1:0] s7_sum;
        assign s7_sum = s7_a + s7_b + {31'b0, s7_c};

        // The result select: the raw entry, the NORM_PACK exponent OR (an
        // OR, not an add — the model packs rather than accumulates), or the
        // adder.
        logic [WORD_W-1:0] s7_pack;
        assign s7_pack = {11'b0, p6_e_q, 16'b0} | p6_v_q;

        assign lane_res[gl] =
              (op_raw_q ? s7_raw : 32'd0)
            | (op_npack_q ? s7_pack : 32'd0)
            | ((!op_raw_q && !op_npack_q) ? s7_sum : 32'd0);

        // Structurally dead bits: the funnel's high word (the shift is a
        // left shift into the low word by construction), the accumulator's
        // guard bits above the interpolant slice and its unrounded low bits,
        // the POST funnel's sign-extension head, and the index bits above
        // the table address.
        assign lane_unused[gl] = ^{s1_fun_out[63:32], s5_p[36:34], s5_p[15:0],
                                   s6_y35[34:33], s1_k[15:TBL_ADDR_W]};
    end
    endgenerate

    // =========================================================================
    // COLLECT — the §4.7 FIXED_SFU single-entry result buffer
    // =========================================================================

    logic [GRP_DATA_W-1:0] col_data;
    always_comb begin
        col_data = '0;
        for (int unsigned l = 0; l < NUM_LANES; l++) begin
            col_data[l*WORD_W +: WORD_W] = lane_res[l];
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            fx_valid_q <= 1'b0;
        end else if (!wb_stall) begin
            // Valid for exactly one non-stalled cycle (the bitmap-scheduled
            // arbiter take); a stall holds it (§4.7 hold-until-take). An
            // x0-destined op lands its data but never raises valid.
            fx_valid_q <= v7_q && s7_last && cap_wb_q;
        end
    end

    // no-reset: fx data/sideband are only consumed while fx_valid_q (reset)
    // is high; group slices land as they drain and are complete before valid
    // rises. cap_*_q is read directly here — see the header's
    // no-completing-sideband-chain note.
    always_ff @(posedge clk) begin
        if (!wb_stall) begin
            if (v7_q) begin
                for (int unsigned g = 0; g < GROUPS; g++) begin
                    if (s7_grp_oh[g]) begin
                        fx_data_q[g*GRP_DATA_W +: GRP_DATA_W] <= col_data;
                    end
                end
            end
            if (v7_q && s7_last) begin
                fx_warp_q <= cap_warp_q;
                fx_dest_q <= cap_dest_q;
                fx_mask_q <= cap_mask_q;
            end
        end
    end

    // The bundle's rs1/rs2 read ADDRESSES served opcol's GPRF drive; the SFU
    // is one-source, so the whole rs2 operand vector carries nothing (§2.3),
    // and pc / op[9:5] carry nothing either (§4.5). The immediate's high bits
    // are consumed by decode's reserved-zero check and by the D4 wrap, and
    // the descriptor's reserved bit 31 is unread.
    /* verilator lint_off UNUSEDSIGNAL */
    logic unused_fields;
    /* verilator lint_on UNUSEDSIGNAL */
    assign unused_fields = ^{dp_bundle_q.pc, dp_bundle_q.op[9:5],
                             dp_bundle_q.rs1, dp_bundle_q.rs2,
                             dp_bundle_q.imm[31:TBL_ADDR_W], dp_rs2_q,
                             face_desc[31], lane_unused};

endmodule
