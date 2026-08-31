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
//   DSEL — the face cycle is a per-OP SELECT: one 16:1 mux by fid over the
//     descriptor file, whose slots are held PRE-DECODED (see WRITE-TIME
//     DESCRIPTOR DECODE), qualified by the instruction's own variant bit,
//     straight into the op_* rank where it stands for the whole drain. No
//     field split, no width subtract and no mask decode happens here — the
//     face is a mux and an AND, plus the one term per shift-delta mask bit
//     that THE SHIFT-AMOUNT SELECT moves off the lane cone. Group 0's
//     operands go straight into sel_q; the rest of the warp goes
//     GROUP-MAJOR into the sh_q SHIFT RANK (position k holds group k+1)
//     and the op sideband into the cap_* rank.
//   PRE-SELECT — the shift rank moves one group toward position 0 every
//     cycle, so groups 1..GROUPS-1 stand at position 0 one per cycle, in
//     order, and enter sel_q from there: no steer network between the
//     captured operands and the lanes, no cursor fan-out into the rank,
//     every rank flop fed by its group-neighbour or the face. The drain
//     cursor marks only the last group. The move borrows the predecessor
//     group's S0 cycle, so it costs no schedule.
//   S0 PREP — per lane: the CLAMP conditional-complement magnitude with its
//     domain compare running BESIDE the magnitude's increment rather than
//     after it (see THE CLAMP MAGNITUDE), the u16 clip and the EXP_SPLIT
//     integer part, the WRAP phase add and quarter-wave fold, the 32-bit
//     prefix leading-one one-hot and the index e it encodes, the funnel
//     shift amount SELECTED off that one-hot with no encode and no add in
//     between (see THE SHIFT-AMOUNT SELECT), the POST shift amount's
//     saturating integer part, and the raw address.
//   S1 NORM — per lane: ONE 32-bit bidirectional funnel produces the word
//     whose low half holds the Q0.16-aligned intra-segment fraction and
//     whose high half holds the segment index (see THE UNIFYING FUNNEL),
//     and the masks extract both. The index and the table base cross into
//     S2 as SEPARATE registers — the add that joins them stands a cycle
//     later (see THE ADDRESS ADD AT S2). The POST shift amount's arm select
//     stands here too, off the S0 rank (see THE POST SHIFT AMOUNT AT S1).
//   S2 ADDR / S3 DATA — the table base add drives every lane table RAM's
//     own address register; the entry lands in the unit-owned rd_q rank a
//     cycle later.
//   S4 MULT-IN / S5 PROD — the entry decodes into the DSP wrapper's operand
//     bank and the wrapper's sum-of-two forms the whole interpolation
//     accumulator, rounding constant included.
//   S6 SHIFT — the POST barrel shift with its rounding bit deferred, and
//     the shared adder's own operands selected and registered (see THE ARM
//     SELECT AT S6), the NORM_PACK word beside them.
//   S7 POST/COLLECT — ONE shared 32-bit adder over that registered operand
//     triple covers every symmetry fixup, with the shift arm folded into the
//     adder's input LUT; the raw and pack arms bypass it. The group's
//     results enter the TOP group position of the §4.7 result SHIFT RANK
//     while the rank shifts one group down, under REGISTERED per-slot
//     enables (see THE COLLECT ENABLES), so after the GROUPS consecutive
//     landings group g stands at lane-major position g; the last group's
//     landing marks the buffer valid and latches the warp/dest/mask
//     sideband beside it.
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
// single 64-bit right shift of {src, 32'b0} and the CLZ case becomes
// shb + e rather than a subtract — a sum the lane then evaluates without an
// adder at all (see THE SHIFT-AMOUNT SELECT).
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
// WRITE-TIME DESCRIPTOR DECODE. Every per-op constant the drain needs — the
// PRE/SYM/POST class and arm one-hots, the funnel's shift base, the fraction
// and index masks, the CLZ_NORM_EVEN half-index one-hot, the CLAMP domain
// bound, the WRAP phase offset, the two widest planes of the shift-amount
// select's delta masks and the table base — is a function of the
// DESCRIPTOR WORD ALONE. It is therefore derived ONCE, combinationally, on
// the incoming §2.3.3 image word at the load face, and the descriptor file
// stores that PRE-DECODED record rather than the raw word. The load face is
// quasi-static (host image before launch), so the decode's depth is nearly
// free there, and DSEL is left with a mux over settled register data.
//   Nearly free is not free, though: the decode still has to close, and it
// is the widest-fanout cone in the unit. Two things bound it. Its three
// masks are all THERMOMETERS of a derived width, and each is written as one
// CONSTANT COMPARE PER BIT rather than as a shift of an all-ones constant —
// mask bit i is a compare of the width against the literal i — so the cone
// is the width arithmetic and one LUT, never a barrel shifter behind it. The
// equivalences are exact over each width's whole input range, degenerate
// wraps included, and are stated where the masks are built; the half-index
// one-hot is the same statement for equality. Its two delta-mask planes are
// per-bit compares of the same shape against the shift base's low four and
// five bits, and what the record holds is their CARRY VECTOR alone — the
// constant k[j] pattern the mask XORs against is a literal the face folds
// back in, which is what keeps a zero record field the decode of the all-zero
// word (see ZERO EQUIVALENCE). And the decode does not also
// pay the store's fan-out: a rank of its own stands between the decode and
// the file (see THE LOAD FACE'S OWN CYCLE), so the decode drives that rank
// and the following cycle drives the 16 slots.
//   The instruction-dependent part stays at DSEL and stays trivial: the
// variant bit qualifies the class and arm one-hots (a TLOOKUP forces the raw
// path whatever the addressed descriptor says), and the raw base picks
// between the descriptor's table base and the instruction's immediate.
//   ZERO EQUIVALENCE. The file powers up all-zero (the prim_ram_mlab
// artifact-4 contract; there is deliberately no reset — see STORAGE), and
// the all-zero slot is exactly the record the decoder produces for the
// all-zero (unconfigured) descriptor word, so the §2.3.3 unconfigured-slot
// RAW behavior is preserved bit for bit: PRE
// field 0 IS PRE_RAW so the "not raw" bit is 0 and every class one-hot is 0;
// with no class lit every arm one-hot, every SYM flag and the shift base are
// 0; the fraction width is 0 so no bit of its mask meets fw >= 16 - i (the
// smallest bound being 1); the effective index width is 0 so no bit of its
// mask meets l2eff > i; the half-index one-hot is 0 (not CLZ_NORM_EVEN);
// the domain bound's shift total is 0 so no bit of it meets bshift > i;
// both stored delta-mask planes are 0 because a zero shift base carries into
// no bit position at all (each carry is a compare of the base's low bits
// against a POSITIVE constant), which is the whole reason the record holds
// the carry rather than the mask — the mask itself at base 0 is the constant
// k[j] pattern the face XORs back in, 0xFFFF0000 for plane 4 and 0 for plane
// 5 (no position below 32 has bit 5 set), and that is exactly what a zero
// field yields there; and the raw descriptor fields (base, fraction width,
// aux, base-unsigned) are 0 in the word itself.
//   Under a TLOOKUP the record's derived constants reach the op_* rank
// unqualified, where they are architecturally DEAD: the raw flag steers the
// table address to the immediate-based one and the result select to the raw
// entry, and every consumer of a mask, bound or phase sits behind a class or
// arm one-hot that the variant bit has cleared. The shift base is the one
// that is consumed unconditionally — the amount plane carries it whatever the
// class — and the whole funnel it drives is dead all the same: the cleared
// index mask zeroes the address addend and the raw select discards the
// arithmetic result.
//
// THE CLAMP MAGNITUDE. |x| and the domain compare are computed from ONE
// conditional complement rather than in series. xm = x ^ {32{x[31]}} is the
// complement when x is negative, so |x| == xm + x[31] with no wraparound
// (a negative x has xm[31] == 0). The compare then folds the same carry in:
// |x| > B is the carry-out of xm + ~B + x[31], which runs BESIDE the
// magnitude's own increment instead of after it, so the prep cone carries
// one carry chain of depth, not two.
//
// THE SHIFT-AMOUNT SELECT. The funnel amount is shb + e with e the
// leading-one index, but the lane neither ENCODES e nor adds it, and it does
// not correct a base bit either. The prefix network's one-hot is made
// EXACTLY one-hot — the u == 0 case is folded into bit 0, which is the index
// the model reports for it anyway, so bit 0 drops its own operand AND and the
// vector has a set bit for every input — and bit j of the amount is then ONE
// flat AND-OR of that one-hot against a 32-bit per-op PLANE whose bit k is
// bit j of shb + k itself. Exactly one one-hot bit is ever set, so the
// OR-reduce returns the selected position's plane bit, which is bit j of
// shb + e for a normalizing family; a non-CLZ op's plane is the constant
// {32{shb[j]}}, so the reduce returns shb[j] whatever the operand. The
// equivalence is exact for every family and every input, the six-bit wrap
// included — bits at or above 6 never reach bit j of the sum — and is
// machine-checked over the whole space: 64 shift bases x 2 class states x 32
// positions x 6 amount bits = 24,576 bit cases, 4,096 six-bit amounts.
//   The plane is a function of the DESCRIPTOR AND THE VARIANT BIT alone, so
// it is REGISTERED beside the rest of the op rank: the amount's cone through
// a lane is the prefix network, the one-hot AND and the plane AND-OR, with no
// arithmetic, no XOR and no class gate left in series with it. Folding the
// base bit and the class gate INTO the registered plane —
// plane[j] = clz ? (delta[j] ^ {32{shb[j]}}) : {32{shb[j]}}, with bit k of
// delta[j] "bit j of shb + k differs from shb[j]" — is exact by the same
// one-hotness, a constant XOR of the plane being a constant XOR of the
// reduce's result. It costs the lane nothing, saves it a level on all SIX
// amount bits, and retires the op rank's separate shift-base register, whose
// only consumer the fold was.
//   At the face each delta bit is a term over at most the low FIVE bits of
// the shift base — the carry into bit j cannot see the base's higher bits —
// so what stands beside the descriptor mux is one narrow term per plane bit,
// not the 32 six-bit sums the lane cone used to carry. Planes 1..3 absorb the
// base bit and the class gate into that same term, a four- to six-input
// function of record bits either way. The two widest planes do not even
// compute their delta there: reading four and five base bits puts those terms
// a level or two behind the mux, so they are derived at the load face instead
// and the record carries them (see WRITE-TIME DESCRIPTOR DECODE), leaving the
// face the fold alone. Plane 0's delta is the CONSTANT odd-position pattern —
// bit 0 of shb + k is shb[0] ^ k[0] — so its whole plane is two distinct nets
// over the 32 positions, shb[0] and shb[0] ^ clz.
//   The encode survives only where it is not on this cone — e itself still
// feeds the POST shift amount and the LOG2 exponent arm, both of which enter
// registers with a stage of slack.
//
// THE ADDRESS ADD AT S2. The table address is tbase + k, and the table RAM
// registers its OWN read address (prim_ram_sdp at OUTPUT_REG = 0 is a
// registered address feeding a read register), so the S2 cycle already
// holds a register boundary the unit need not spend a flop on. S1 therefore
// registers the ADDEND and the base separately — the funnel, the index mask
// and the half-index OR on one side; a mux of two op-rank registers on the
// other — and the add itself stands during S2, in front of the RAM's own
// address register. The address reaches that register on exactly the edge
// it always did, so the read latency and the freeze behavior are unchanged;
// the funnel and the carry chain simply stop sharing a cycle. The raw path
// rides the base mux instead of a late select: the index mask is held
// CLEARED for a raw op (at the op rank, where the variant bit is already
// known) and the half-index one-hot is dead there too — no raw op can be
// CLZ_NORM_EVEN — so the addend is provably zero and the base IS the raw
// address.
//
// THE EXP_SPLIT INTEGER PART. The integer part is min(u16 >> F_IN, 18) with
// u16 the operand's clip to 16 bits. The CLIP does not belong in front of
// the shift: when it fires the shifted integer is 2^(16 - F_IN) - 1 whatever
// the operand was, so the clipped case's saturated answer is a PER-OP
// constant (18 for every F_IN <= 11, then 15, 7, 3, 1). The lane therefore
// shifts the operand's low half directly and selects that constant at the
// SAME multiplexer that applies the clamp at 18, which takes the 16-bit
// high-half OR-reduce and the clip mux off the shifter's input cone and runs
// them beside it instead. The clip itself survives only where it is
// arithmetic — as the EXP_SPLIT funnel source.
//   Nor does the CLAMP DECISION belong behind the shift. Whether the integer
// part exceeds 18 is a statement about the operand, not about the shifted
// value: u16 >> F_IN > 18 holds exactly when u16 >= 19 << F_IN, so the lane
// compares the operand's low half against a per-op 17-bit constant — one
// carry chain launched straight off the operand — instead of OR-reducing the
// shifter's output and comparing that. Only the surviving VALUE arm keeps the
// shift, so the shifter and the clamp decision run beside each other and the
// mux that joins them is the first thing either reaches. Nothing is
// approximated: the equivalence is exact for every F_IN and every 16-bit
// operand, the F_IN >= 12 range included, where 19 << F_IN exceeds any 16-bit
// operand and the clamp provably never fires (the shifted integer cannot
// exceed 15 there).
//
// THE POST SHIFT AMOUNT AT S1. The amount R the S6 funnel shifts by is a
// three-way select — the EXP_SPLIT integer part plus 15, the halved
// leading-one index, or that index — and NOTHING consumes it before S6. Its
// two data sources are the deepest cones S0 has (the saturating integer part
// behind the low-half shifter, the index behind the prefix network and its
// encode), so putting the select behind them makes S0's last level a mux over
// two things that only just arrived. The lane therefore registers the
// INGREDIENTS at the S0 rank and selects during S1, off settled registers:
// S0's cone for this family ends at the encode and at the saturate mux, and
// the select — which reads op-rank class flags that stand for the whole drain
// — costs S1 a select and a five-bit increment, in a cycle whose own work is
// the funnel.
//   The amount then rides a delay line one stage SHALLOWER than the S0
// sideband, so it reaches S6 on exactly the edge it always did: a value
// registered at the end of S0 and delayed five more times has crossed the
// same six register boundaries as one registered at the end of S0 by the
// six-deep line. The leading-one index moves onto the shallow line beside it
// for the same reason. The schedule and every cycle count are unchanged, and
// the split costs nothing: the two lines together hold one flop per lane
// FEWER than the single line did.
//
// THE ARM SELECT AT S6. Every §2.3.1 symmetry fixup and every POST arm is an
// add, so S7 is ONE shared 32-bit adder; but the SELECT that feeds it need
// not sit in S7. Every non-shift arm's operands are functions of S6 data
// alone, so they are selected in S6 and the rank carries the adder's
// operands — one (a, b, carry) triple plus the NORM_PACK word — rather than
// the interpolant, magnitude, exponent and arm one-hots that select used to
// read. S7 is then the adder, the raw/pack/sum select and the scatter, with
// the shift arm's two remaining nets folding into the adder's own input LUT.
// The re-association is exact for ANY arm combination and not just the
// one-hot one: S7's select was a flat OR over arms, and moving a subset of
// that OR across the register boundary leaves the same OR.
//
// THE COLLECT ENABLES. The result rank is OPERAND_W wide and shifts by one
// GRP_DATA_W group on every landing (the landing group enters at the top,
// every lower slice takes its neighbour one group up — no group identity,
// no per-group decode, no landing-data fan-out beyond the top slice), so
// the one landing valid is one net into a rank-wide set of loads. The
// valid pipe therefore ends one stage EARLY and the enables are registered
// from it, one dont_merge copy per (group, lane) slot: each 32-bit slice
// takes its shift enable from a local flop at zero combinational depth, and
// the rank places freely. The pipe is one stage shallower and the copies
// one stage deeper, so the landing edge is unmoved. An op's GROUPS groups
// land on GROUPS consecutive unfrozen edges (the feed is consecutive and
// the lane pipe advances under the same enable), which is what puts group
// g at position g when the last one lands.
//
// SCHEDULE (§4.7 offset form: GROUPS + STAGES + 4 = 28 at the 8-stage /
// 2-lane shape this unit ships). Evaluate at N (the issue stage's ELIG
// rank) → the dispatch face stands during N+4 (opcol's dp_* rank plus
// gprf_file's read-data registers) = the DSEL cycle → group g is
// pre-selected during N+4+g and enters S0 during N+4+g → its results land
// in the result rank at the end of N+11+g → the last group
// (g = GROUPS-1) lands at the end of N+GROUPS+10 and fx_* presents during
// N+GROUPS+12 = N+28, where the arbiter consumes it. The unit's occupancy
// is GROUPS + STAGES = 24.
//
// DIVERGENCE LEDGER (the standing small-divergence policy).
//   D1 — the DSEL face cycle: the descriptor decode and the per-op constant
//       derivation own a cycle of their own rather than sharing the first
//       lane stage. §2.3.4's 5-stage pipe puts descriptor decode, the full
//       PRE and the group select in one cycle; the ALU and multiply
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
// FREEZE (§4.7 writeback stall). wb_stall_q is the arbiter's REGISTERED
// stall: high means this cycle's edge is frozen. It gates the cap and op
// ranks, the drain cursor, sel_q, every lane rank, the table RAMs' read
// enable, the rd_q rank, the DSP wrapper's en, the shadow/sideband pipes and
// both writeback ranks, so a frozen cycle holds every in-flight group where
// it stands. The table RAMs are instantiated at OUTPUT_REG = 0 precisely so
// the freeze is total: their single internal register updates only on an
// ACCEPTED read, which the gated ren controls, whereas the block's own
// output register advances unconditionally and would let a following
// group's entry overwrite a frozen consumer's data. The unit has no
// once-per-op side effects, so it needs no previous-edge-frozen dedup.
//
// WRITEBACK FACE — one presented face over two ranks, no take pin (§4.7).
// The result rank fx_*_q holds the completion: group slices shift in under
// col_en_x_q, fx_valid_q rises from col_last_q && cap_wb_q, and the rank is
// overwritten on every unfrozen edge. The skid rank fxs_*_q copies the whole
// result rank on every unfrozen edge, so it stands one cycle behind. Because
// the stall is registered, a due result can be preempted by the LDST port on
// the cycle before the freeze takes effect and the freeze then arrives too
// late to hold fx_*_q against a successor; the skid rank is what carries
// that preempted entry. THE UNIT SELECTS between the two and presents one
// face, fx_*: the skid rank on a frozen cycle, the result rank otherwise —
// one LUT level between two adjacent local flops, keyed by the unit's own
// registered stall pin. The arbiter needs no skid knowledge, and there is
// still no fx_take pin and no per-unit drain rule. The issue→writeback
// offset is unchanged: the arbiter still consumes a completion at the same
// offset from its own bitmap slot.
//
// CADENCE EXPECTATION (checked by the TB, not a contract invariant). At the
// GROUPS + 8 accept spacing this unit's countdown enforces, a second
// completion cannot mature while a preempted one is still held, so
// fxs_valid_q && fx_valid_q is expected never to hold here. It is a
// property of the occupancy, not of the writeback contract — the select is
// well defined with a stale skid copy standing beside a fresh result — so
// the TB warns on it and no in-module assertion is fatal on it.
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
// PANIC-DRAIN QUERY (§4.5, timing row 3): dr_act_q || v0_q..v6_q ||
// col_last_q || fx_valid_q || fxs_valid_q is the unit's occupancy — an op in
// its DSEL face cycle is still opcol's dp_valid_q, and a result held in the
// skid rank has not reached the port yet. The shadow pipe stops at S6 and that
// still covers S7: groups drain contiguously, so a NON-final group standing
// at S7 always has its successor at S6, and the final group at S7 is exactly
// col_last_q. No dedicated busy port.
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
//   LANDING LATENCY: a word presented with tl_wen during cycle N is visible
// in storage — table copy or descriptor slot alike — from cycle N+3 on, one
// cycle later than the port's own capture edge, because the face keeps a
// rank of its own (see THE LOAD FACE'S OWN CYCLE). Words may be presented
// back to back at one per cycle; the rank pipelines them. This is a
// property of the load face alone: the unit has no architectural load
// timing contract (the image is quasi-static, the sim does not cycle-model
// the load, and load-during-drain is undefined above), so the instruction
// schedule is untouched. A loader must simply leave one idle cycle between
// the last image word and the launch that reads it.
//
// STORAGE. Each lane owns a PRIVATE table copy (prim_ram_sdp,
// OUTPUT_REG = 0) — the read ports are independent per lane and an M10K
// cannot serve more than 1R+1W at this width, so replication is the only
// mapping. The 16 descriptors are a prim_ram_mlab, whose ASYNCHRONOUS read
// serves the face's combinational need and whose LACK OF A RESET PORT is
// itself load-bearing: the §2.3.3 image is host state, not machine state,
// and §6.6 requires the whole of it — table copies AND descriptor tail — to
// survive a reset so the host reloads only when the tables change. The
// unconfigured-descriptor state rides the wrapper's power-up contract
// instead of a reset: contents all-zero, and the all-zero record is the
// decode of the all-zero word (see ZERO EQUIVALENCE), so an unloaded slot
// decodes as RAW from power-up exactly as the model defines. The file is
// PD_W bits per slot, not the raw 32: it holds the decoded record, and
// nothing reads the raw word after the load face (see WRITE-TIME DESCRIPTOR
// DECODE).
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

    // §4.7 FIXED_SFU client face out, the SELECTED face (wb_arbiter's
    // fx_*[FIXED_SFU] slice). COMBINATIONAL forward: a registered pair
    // behind one select — the skid rank while this cycle is frozen (it holds
    // exactly the entry the arbiter did not take last cycle), the result
    // rank otherwise; one LUT level from flops, no other logic.
    output logic                                   fx_valid,
    output logic [dispatch_pkg::WARP_W-1:0]        fx_warp,
    output logic [dispatch_pkg::DEST_W-1:0]        fx_dest,
    output logic [dispatch_pkg::LANES-1:0]         fx_mask,
    output logic [dispatch_pkg::OPERAND_W-1:0]     fx_data,

    // Backward control in (REGISTERED backward: wb_arbiter's §4.7 stall,
    // registered at its source and consumed here the cycle after the
    // equation was true; asserted = this cycle's edge is frozen, gating
    // every register and every enable).
    input  logic                                   wb_stall_q,
    // The freeze's skid-select replicas (REGISTERED backward: WB_SKID_REPL
    // more copies of the same one-rank stall, one per eight-lane band of the
    // presented face). The data and mask selects read their band's copy so
    // that no replica steers more than a band of the 1,024-bit face; the
    // control fields read `wb_stall_q`. Same value on every cycle — invisible
    // to the contract.
    input  logic [dispatch_pkg::WB_SKID_REPL-1:0]  wb_stall_skid_q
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

    // Drain-cursor one-hot constant (GROUPS >= 2 by the header constraint):
    // the cursor starts at group 1, group 0 being the face itself.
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

    // =========================================================================
    // The PROVISIONAL load face and the write-time descriptor decode
    // =========================================================================

    // genvar declarations outside the generate region entirely (the Quartus
    // frontend gap the coding standard pins).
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

    // PRE class one-hots, held UNQUALIFIED by the instruction's variant bit
    // (DSEL owns that qualification — a TLOOKUP forces the raw path before
    // the descriptor is consulted, §2.3: funct3 0 is byte-for-byte the
    // legacy read). A PRE code above the defined range lights NO class — the
    // header's zero answer.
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

    // Result-arm classes. The model dispatches POST off the PRE mode: only
    // CLZ_NORM consults the descriptor's POST field at all (EXP_SPLIT always
    // rounds-and-shifts by its integer part, CLZ_NORM_EVEN always shifts by
    // e/2, CLAMP and WRAP always run their own fixups), and CLZ_NORM's
    // unhandled POST codes pass the interpolant through.
    logic w_shift;
    logic w_adde;
    logic w_npack;
    logic w_clzpass;
    assign w_shift   = w_exp || w_ceven || (w_cnorm && (w_post == POST_SHR_E));
    assign w_adde    = w_cnorm && (w_post == POST_ADD_E);
    assign w_npack   = w_cnorm && (w_post == POST_NPACK);
    assign w_clzpass = w_cnorm && !w_shift && !w_adde && !w_npack;

    // SYM folds apply to the CLAMP family alone (the model's WRAP path
    // carries its own half-wave sign and ignores SYM entirely), and the
    // linear-overflow substitution applies only under GLU.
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

    // The funnel's RIGHT-shift base, 32 - net (the CLZ families add e to it
    // per lane; every other family uses it as-is). CLZ_NORM_EVEN normalizes
    // against the half-width index, hence the extra +1.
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

    // The intra-segment fraction width, and from it the mask that selects
    // the left-aligned fraction out of the funnel's low half (the top fw
    // bits of the low half).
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
    // The fraction mask is a THERMOMETER, so it is one constant compare per
    // bit and not a barrel shift: bit i of 16'hFFFF >> fw is set exactly
    // when i + fw <= 15, so the complement's bit i is (fw >= 16 - i). The
    // two forms agree over ALL 32 values the 5-bit width can take, the
    // saturating ones included — at fw = 0 the shift form gives ~16'hFFFF
    // = 0 and no bit meets fw >= 16 - i (the smallest bound is 1); at any
    // fw >= 16 the shift form gives ~16'd0 = 16'hFFFF and every bit meets
    // it (the largest bound is 16).
    logic [15:0] w_fmask;
    generate
    for (gd = 0; gd < 16; gd++) begin : g_fmask
        assign w_fmask[gd] = (w_fw >= 5'(16 - gd));
    end
    endgenerate

    // The index mask (the half-width index for CLZ_NORM_EVEN) and the
    // half-index one-hot that the odd-exponent case ORs in — both by the
    // same per-bit constant compare. Bit i of 16'hFFFF >> (16 - l2eff) is
    // set exactly when i + 16 - l2eff <= 15, i.e. when l2eff > i, and the
    // two forms agree over ALL 16 values of the 4-bit effective width: at
    // l2eff = 0 the shift is by 16 and both give 0; at l2eff = 15 (the
    // wrap the degenerate CLZ_NORM_EVEN-with-LOG2SEGS-0 descriptor
    // produces) the shift is by 1 and both give 16'h7FFF. The one-hot is
    // the same statement for equality: 16'd1 << l2eff sets bit l2eff and
    // nothing else.
    logic [3:0]  w_l2eff;
    logic [15:0] w_kmask;
    logic [15:0] w_l2h_oh;
    assign w_l2eff = w_ceven ? (w_l2s - 4'd1) : w_l2s;
    generate
    for (gd = 0; gd < 16; gd++) begin : g_kmask
        assign w_l2h_oh[gd] = w_ceven && (w_l2eff == 4'(gd));
        if (gd == 15) begin : g_ktop
            // A 4-bit width never exceeds 15, so the top mask bit is never
            // set — which is what the shift form says too: its shift is by
            // at least one, so bit 15 always shifts out.
            assign w_kmask[gd] = 1'b0;
        end else begin : g_kbit
            assign w_kmask[gd] = (w_l2eff > 4'(gd));
        end
    end
    endgenerate

    // The CLAMP domain bound, held as its largest in-range value so the
    // compare and the clamp share one constant — a thermometer again, and
    // again one constant compare per bit. Bit i of 19'h7FFFF >> (19 -
    // bshift) is set exactly when i + 19 - bshift <= 18, i.e. when
    // bshift > i. The shift total is a 4-bit field plus a 2-bit one, so it
    // spans 0..18 and the subtract 19 - bshift never wraps; the two forms
    // agree over that whole span, at bshift = 0 (shift by 19, no bit meets
    // bshift > i) and at bshift = 18 (shift by 1, bits 17..0) alike.
    logic [4:0]  w_bshift;
    logic [18:0] w_boundm1;
    assign w_bshift = {1'b0, w_fin} + {3'b0, w_aux};
    generate
    for (gd = 0; gd < 19; gd++) begin : g_boundm1
        assign w_boundm1[gd] = (w_bshift > 5'(gd));
    end
    endgenerate

    // The two WIDEST planes of the shift-amount select's DELTA masks (see THE
    // SHIFT-AMOUNT SELECT), derived here rather than at DSEL because their
    // per-bit compares read the shift base's low FOUR and FIVE bits and so
    // stand a level or two behind the descriptor mux; the narrower planes
    // (1..3) are a one- to three-bit term each and stay at the face.
    //   What the record holds is the plane's CARRY VECTOR, not the mask: bit k
    // of plane j is k[j] XOR the carry the low j bits of shb + k produce, and
    // the constant k[j] pattern is XORed back at the face, where it folds into
    // the descriptor mux's own output LUT. Storing the carry alone is what
    // keeps the record's ZERO value the decode of the all-zero word: no
    // position carries at shift base 0 (the carry is a compare of the base's
    // low j bits against a positive constant), while the mask itself is the
    // k[j] pattern there — nonzero for plane 4. The carry form is exact by
    // construction: it is the same per-bit compare the face's own planes use,
    // over the same shift base, with the constant factored out.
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

    // The decoded record, one per descriptor slot. Its zero value is the
    // decode of the all-zero word — see ZERO EQUIVALENCE in the header.
    localparam int unsigned PD_FLAGS_W = 16;
    localparam int unsigned PD_W = PD_FLAGS_W + 4 + 6 + 2 + 16 + 16 + 16
                                   + 19 + TBL_ADDR_W + 2*WORD_W;

    logic [PD_W-1:0] w_pd;
    assign w_pd = {w_shcar, w_tbase, w_boundm1, w_l2h_oh, w_kmask, w_fmask,
                   w_aux, w_shb, w_fin,
                   w_bunsg, w_ovf_sub, w_sym_any, w_sym_compl, w_sym_glu,
                   w_sym_odd, w_clzpass, w_npack, w_adde, w_shift, w_clz,
                   w_wrap, w_ceven, w_exp, w_clamp, w_nraw};

    // THE LOAD FACE'S OWN CYCLE. The decode above and the STORE it feeds are
    // separated by a rank of their own, so a load word presented during cycle
    // N is decoded during N and lands in storage at the end of N+1 (see
    // PROVISIONAL LOAD FACE for the face contract this states). The split is
    // what keeps the decode's cone off the write's fan-out: the decode now
    // drives 169 flops standing beside it instead of the descriptor file's 16
    // slots, and the second cycle is the fan-out and the slot enable with no
    // arithmetic behind them. Words stream back to back at one per cycle
    // through the rank exactly as they did into the file. The rank stands
    // OUTSIDE the writeback freeze, as the stores it feeds always have: the
    // face is quasi-static and a load concurrent with a drain is undefined
    // (see PROVISIONAL LOAD FACE), so wb_stall_q has nothing to hold here.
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

    // =========================================================================
    // DSEL — the face cycle: the record select and the per-op constants
    // =========================================================================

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

    // The descriptor file (see STORAGE in the header: asynchronous read for
    // the face, no reset port so the loaded image survives `rst_n` per §6.6,
    // power-up all-zero carrying the unconfigured-slot RAW decode). The
    // wrapper's read-during-write input contract — never a CAPTURED read of
    // the slot being written — is discharged structurally: descriptor writes
    // come only from the §6.2 load face, which is machine-idle by contract,
    // so no dispatch presents an SFU op whose `face_pd` is captured while
    // `wen` is high (a stale `face_fid` may alias the written slot, and
    // nothing looks at `rdata` on such a cycle).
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

    // The instruction's own qualification, and the whole of DSEL's logic: a
    // TLOOKUP forces the raw path whatever the addressed descriptor holds.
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

    // The raw base: the sign-extended immediate for a TLOOKUP, the
    // descriptor's table base for a RAW descriptor. Only the bits the table
    // address keeps survive — the low bits of a sum are the sum of the low
    // bits, so the D4 wrap makes the full 32-bit add unnecessary.
    logic [TBL_ADDR_W-1:0] f_rawbase;
    assign f_rawbase = face_pwl ? d_tbase : dp_bundle_q.imm[TBL_ADDR_W-1:0];

    // The funnel amount's per-op DELTA masks — the ingredient the plane below
    // is folded out of (see THE SHIFT-AMOUNT SELECT). Bit k of plane j is
    // "bit j of shb + k differs from shb[j]", which is k[j] XOR the carry
    // the low j bits of that sum produce: the base's bits at or above j
    // cannot reach that carry, so each mask bit reads at most FIVE base bits.
    // Dropping the base's high bits is not an approximation but the definition
    // of the carry into bit j, and the amount's own six-bit wrap is preserved
    // because a wrap discards bits above 5 alone.
    //   Planes 0..3 stand HERE, as one zero- to three-bit term each beside the
    // descriptor mux. Planes 4 and 5 — the two whose compares would stand a
    // level or two behind that mux — are held pre-computed in the record as
    // their carry vectors, and the face only XORs the constant k[j] pattern
    // back in, which folds into the mux's own output LUT (see WRITE-TIME
    // DESCRIPTOR DECODE).
    logic [5:0][WORD_W-1:0] f_shdlt;
    assign f_shdlt[4] = d_shcar[4] ^ SHDLT_KPAT4;
    assign f_shdlt[5] = d_shcar[5] ^ SHDLT_KPAT5;

    // genvar declarations outside the generate region entirely (the Quartus
    // frontend gap the coding standard pins).
    genvar gj;
    genvar gk;
    generate
    for (gj = 0; gj < 4; gj++) begin : g_shdlt
        for (gk = 0; gk < WORD_W; gk++) begin : g_shdlt_pos
            // Written as the carry it is: bit j of shb + k differs from
            // shb[j] by k[j] XOR the carry out of the low j bits, and that
            // carry is one CONSTANT COMPARE of the base's low j bits — the
            // same per-bit-compare form the decode's thermometers take. A
            // position whose low j bits are zero carries nothing at all, so
            // its mask bit is the literal k[j] and no logic stands behind it —
            // which is the whole of plane 0, where the low ZERO bits of every
            // position carry nothing and the mask is the constant k[0].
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

    // The registered form the lane actually reads: bit k of plane j is bit j
    // of the amount this op would take at leading-one position k, so the lane
    // reduce alone produces the amount and NO base XOR or class gate follows
    // it (see THE SHIFT-AMOUNT SELECT). The fold is one term per plane bit
    // over the delta above, the base's own bit and the class flag — the same
    // level the delta term already occupied for planes 0..3, one level behind
    // the descriptor mux for the two the record pre-computes.
    logic [5:0][WORD_W-1:0] f_shsel;
    generate
    for (gj = 0; gj < 6; gj++) begin : g_shsel
        assign f_shsel[gj] = {WORD_W{d_shb[gj]}}
                           ^ ({WORD_W{f_clz}} & f_shdlt[gj]);
    end
    endgenerate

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
    logic [15:0]           op_fmask_q;
    logic [15:0]           op_kmask_q;
    logic [15:0]           op_l2h_oh_q;
    logic [18:0]           op_boundm1_q;
    logic [15:0]           op_phase_q;
    logic [TBL_ADDR_W-1:0] op_tbase_q;
    logic [TBL_ADDR_W-1:0] op_rawbase_q;

    // The shift-amount select's planes, one per amount bit (the widest member
    // of the rank, hence its own declaration). Plane 0 holds two distinct
    // values across its 32 positions and the shift base itself has no other
    // consumer, so the rank carries no separate shift-base register.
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
            // The record's derived constants ride in unqualified (the index
            // mask below excepted): under a TLOOKUP they are architecturally
            // dead (see WRITE-TIME DESCRIPTOR DECODE), and every PWL
            // consumer of them sits behind one of the qualified class or arm
            // flags above.
            op_bunsg_q     <= d_bunsg;
            op_fin_q       <= d_fin;
            op_shsel_q     <= f_shsel;
            op_fmask_q     <= d_fmask;
            // The index mask is the ONE derived constant that is qualified:
            // a cleared mask makes the S2 addend provably zero under a raw
            // op, which is what lets the raw address ride the base mux
            // instead of a late select (see THE ADDRESS ADD AT S2).
            op_kmask_q     <= f_raw ? 16'd0 : d_kmask;
            op_l2h_oh_q    <= d_l2h_oh;
            op_boundm1_q   <= d_boundm1;
            op_phase_q     <= {d_aux, 14'b0};
            op_tbase_q     <= d_tbase;
            op_rawbase_q   <= f_rawbase;
        end
    end

    // The EXP_SPLIT integer part that the u16 clip produces, which is a
    // per-op constant (see THE EXP_SPLIT INTEGER PART): a clipped magnitude
    // shifts to 2^(16 - F_IN) - 1 whatever the operand was, and the §2.3.1
    // clamp at 18 leaves 18 for every F_IN <= 11, then 15, 7, 3 and 1. It is
    // derived here rather than held in the descriptor record so the record's
    // zero value stays the decode of the all-zero word (see RESET
    // EQUIVALENCE), and it is lane-invariant so one copy serves the drain.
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

    // The u16 magnitude at which that integer part reaches the §2.3.1 clamp,
    // which takes the CLAMP DECISION OFF THE VARIABLE SHIFT (see THE
    // EXP_SPLIT INTEGER PART): u16 >> F_IN > 18 is exactly u16 >= 19 << F_IN,
    // so the lane compares the operand's low half against a per-op constant
    // instead of reducing the shifter's output. The constant is 17 bits
    // because it must be UNREACHABLE for every F_IN >= 12, where the shifted
    // integer cannot exceed 15 and the clamp can never fire: 19 << 12 already
    // exceeds any 16-bit operand, so those bases hold 2^16 and the compare is
    // constantly false. It is derived from op_fin_q for the same reason
    // isat_hi is — the record's zero value stays the decode of the all-zero
    // word (see ZERO EQUIVALENCE) — and it is lane-invariant, so one copy
    // serves the drain. The equivalence is machine-checked over all 16 F_IN
    // by all 65536 low halves.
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

    // =========================================================================
    // Capture rank + drain cursor
    // =========================================================================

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

    // The operand SHIFT RANK, group-major: position k holds the group that
    // feeds k+1 cycles after the face. The face loads groups 1..GROUPS-1
    // (group 0 feeds straight off the face and is never stored); every
    // other unfrozen edge shifts one group toward position 0, whether or
    // not a drain is running — position 0 is only consumed while dr_act_q
    // (reset) is high, and by then it holds exactly the cursor's group
    // (group g stands at position 0 during the g-th cycle after the face).
    // The top position takes nothing on a shift (a group-neighbour it does
    // not have); it holds. Each flop's data input is therefore its
    // neighbour one group up or the face slice — no select network, no
    // cursor fan-out into the rank.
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

    // =========================================================================
    // PRE-SELECT — the group's operands into sel_q (the S0 launch register)
    // =========================================================================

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

    // =========================================================================
    // The shadow valid pipe (one register per lane stage)
    // =========================================================================

    // Seven registers for eight lane stages: S7's per-slot valid IS the
    // registered result-rank enable rank below, so an eighth shadow stage
    // would only duplicate it.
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

    // The completing flag, delayed beside the lane pipe so it stands during
    // S6 — one stage AHEAD of the group's results, because the S7
    // result-rank enables are registered off the S6 valid (see THE COLLECT
    // ENABLES).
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

    // The §4.7 result-rank shift enables, standing during S7: one dont_merge
    // copy of the landing valid per (group, lane) slot, all copies sharing
    // the D-input that an unmarked rank would merge back to one net. Each
    // 32-bit slice of the OPERAND_W rank then takes its enable from a local
    // flop with zero combinational depth. The completing flag needs no
    // replication — it gates fx_valid_q and the narrow warp/dest/mask latch.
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

    // =========================================================================
    // The lane datapath
    // =========================================================================

    // Per-lane S0 sideband width: the unclamped magnitude and the four fixup
    // flags. Per-lane S1 sideband width: the POST shift amount and the
    // leading-one index, which ride one stage shallower because the amount
    // forms a cycle later (see THE POST SHIFT AMOUNT AT S1).
    localparam int unsigned SB_W = WORD_W + 4;
    localparam int unsigned RB_W = 6 + 5;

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
        // unsigned word, so no special case exists. The conditional
        // complement and the carry-in split (see THE CLAMP MAGNITUDE) put
        // the compare BESIDE the magnitude rather than after it: both carry
        // chains launch off s0_xm, which is one XOR off the operand.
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

        // EXP_SPLIT: the u16 magnitude clip and the saturating integer part
        // the POST shift amount is formed from a cycle later. Neither the
        // clip nor the clamp decision sits behind the shifter (see THE
        // EXP_SPLIT INTEGER PART): the shift runs on the low half straight
        // off the operand, the clipped case's answer is the per-op constant
        // isat_hi, and whether the clamp fires is a compare of that same low
        // half against the per-op threshold — all three arriving together at
        // the one mux that joins them.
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

        // The leading-one position, as a per-bit prefix NOR one-hot. Bit 0
        // carries the u == 0 fallback: dropping its operand AND makes the
        // vector EXACTLY one-hot over the whole input range (an all-zero
        // operand selects position 0), which is what the shift-amount select
        // below relies on and what the encode already reported for u == 0.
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

        // The leading-one index e (the model's floor(log2 u), 0 for u == 0):
        // a wired encode of that one-hot (bit j of the index is the OR of the
        // positions whose index has bit j). Only the POST arms read it — the
        // funnel amount comes off the one-hot directly.
        logic [4:0] s0_e;
        assign s0_e = {|(s0_msb_oh & 32'hFFFF0000),
                       |(s0_msb_oh & 32'hFF00FF00),
                       |(s0_msb_oh & 32'hF0F0F0F0),
                       |(s0_msb_oh & 32'hCCCCCCCC),
                       |(s0_msb_oh & 32'hAAAAAAAA)};

        // The funnel's right-shift amount: ONE flat AND-OR per bit against
        // the REGISTERED per-op plane, with no encode, no carry chain, no
        // base XOR and no class gate left anywhere on the cone (see THE
        // SHIFT-AMOUNT SELECT). Exactly one one-hot bit is set, so each
        // reduce returns that position's plane bit, and the face already
        // folded that into bit j of the amount this op takes at that leading
        // one — the base's own bit for a family that does not normalize.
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

        // The raw address: the D4 wrap makes the low table-address bits of
        // the sum the whole answer.
        logic [TBL_ADDR_W-1:0] s0_raddr;
        assign s0_raddr = x[TBL_ADDR_W-1:0] + op_rawbase_q;

        // The p0 rank — the S1 funnel's launch registers, plus the two
        // ingredients the POST shift amount is selected from a cycle later
        // (see THE POST SHIFT AMOUNT AT S1).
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

        // The address's two halves, registered SEPARATELY and joined in S2
        // (see THE ADDRESS ADD AT S2). The base is a mux of two register
        // outputs; the addend is the funnel's index field, which the cleared
        // raw mask drives to zero for a raw op.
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

        // The POST shift amount, selected HERE off the p0 rank rather than in
        // S0 (see THE POST SHIFT AMOUNT AT S1). The op-rank class flags stand
        // for the whole drain, so the arm select reads them at any stage.
        logic [5:0] s1_r;
        assign s1_r = op_exp_q   ? ({1'b0, p0_isat_q} + 6'd15)
                    : op_ceven_q ? {2'b0, p0_e_q[4:1]}
                                 : {1'b0, p0_e_q};

        // The S1 sideband, delayed to S6 beside the S0 one — one stage
        // shallower, because its contents were registered a stage later.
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

        // ---- S2 ADDR / S3 DATA ---------------------------------------------
        // The table base add, standing in front of the RAM's own address
        // register rather than behind a register of its own. The low
        // table-address bits of the sum are the whole answer (the D4 wrap),
        // so the carry out of the top bit is discarded here exactly as it
        // was when the two halves were added a cycle earlier.
        logic [TBL_ADDR_W-1:0] s2_addr;
        assign s2_addr = p1_base_q + p1_k_q;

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
            .en  (!wb_stall_q),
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

        // The shared adder's own operands, selected HERE (see THE ARM SELECT
        // AT S6) rather than in S7. Every fixup is an add: a deferred-round
        // shift is + roundbit, an ODD or half-wave negate is ~v + 1, a GLU
        // fold is v + ~|x| + 1, a COMPL fold is 2^15 + ~v + 1, LOG2's
        // exponent add is (e << 16) + interp, and a pass is + 0. The shift
        // arm is the one left for S7, where it folds into the adder's input
        // LUT. The raw and pack arms select no operand, so the adder reads
        // zero under them — which is also the answer an out-of-range PRE
        // code needs.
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

        // ---- S7 POST/COLLECT -----------------------------------------------
        // ONE shared 32-bit adder over the registered operand triple, the
        // shift arm's two nets folded into its input LUT, then the result
        // select and the scatter into the §4.7 rank.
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

    // =========================================================================
    // COLLECT — the §4.7 FIXED_SFU result rank and its skid rank
    // =========================================================================

    logic                 fx_valid_q;
    logic [WARP_W-1:0]    fx_warp_q;
    logic [DEST_W-1:0]    fx_dest_q;
    logic [LANES-1:0]     fx_mask_q;
    logic [OPERAND_W-1:0] fx_data_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            fx_valid_q <= 1'b0;
        end else if (!wb_stall_q) begin
            // Valid for exactly one unfrozen cycle (the bitmap-scheduled
            // arbiter read); a frozen cycle holds it, and the skid rank
            // below carries it on if the arbiter's stall arrived a cycle
            // after the port was taken. An x0-destined op lands its data but
            // never raises valid.
            fx_valid_q <= col_last_q && cap_wb_q;
        end
    end

    // no-reset: fx data/sideband are only consumed while fx_valid_q (reset)
    // is high; group slices land as they drain and are complete before valid
    // rises. THE RESULT SHIFT RANK (header, THE COLLECT ENABLES): the
    // landing enters at the top group position, every lower slice takes its
    // neighbour one group up, each slot under its own enable copy.
    // cap_*_q is read directly here — see the header's
    // no-completing-sideband-chain note.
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

    // The skid rank: a whole-rank copy of fx_*_q taken at every unfrozen
    // edge, so it carries the pre-edge result rank. The select below presents
    // it in place of fx_*_q while wb_stall_q is high — the registered stall
    // lands one edge after the preemption that raised it, by which time
    // fx_*_q may already have advanced past the preempted entry (header,
    // WRITEBACK FACE). Valid is copied unconditionally (a cleared fx_valid_q
    // must clear the skid too); payload is copied only under fx_valid_q,
    // matching the result rank's own no-reset treatment.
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
    // The select is a KEPT node: without `keep` the synthesizer folds it into
    // the arbiter's winner-mux arms downstream, which puts BOTH ranks' data
    // wires on the path into the arbiter and moves the select out of this
    // unit; kept, exactly one bundle leaves here and the 2:1 sits beside the
    // two registers it selects between.
    (* keep = 1, dont_touch = "yes" *) logic                               fx_valid_x;
    (* keep = 1, dont_touch = "yes" *) logic [dispatch_pkg::WARP_W-1:0]    fx_warp_x;
    (* keep = 1, dont_touch = "yes" *) logic [dispatch_pkg::DEST_W-1:0]    fx_dest_x;
    (* keep = 1, dont_touch = "yes" *) logic [dispatch_pkg::LANES-1:0]     fx_mask_x;
    (* keep = 1, dont_touch = "yes" *) logic [dispatch_pkg::OPERAND_W-1:0] fx_data_x;
    assign fx_valid_x = wb_stall_q ? fxs_valid_q : fx_valid_q;
    assign fx_warp_x  = wb_stall_q ? fxs_warp_q  : fx_warp_q;
    assign fx_dest_x  = wb_stall_q ? fxs_dest_q  : fx_dest_q;
    // The wide selects, one band per skid replica (the port's note), in the
    // package's one shared form.
    assign fx_mask_x = dispatch_pkg::wb_skid_mask(wb_stall_skid_q, fxs_mask_q, fx_mask_q);
    assign fx_data_x = dispatch_pkg::wb_skid_data(wb_stall_skid_q, fxs_data_q, fx_data_q);
    assign fx_valid = fx_valid_x;
    assign fx_warp  = fx_warp_x;
    assign fx_dest  = fx_dest_x;
    assign fx_mask  = fx_mask_x;
    assign fx_data  = fx_data_x;

    // The bundle's rs1/rs2 read ADDRESSES served opcol's GPRF drive; the SFU
    // is one-source, so the whole rs2 operand vector carries nothing (§2.3),
    // and pc / op[9:5] carry nothing either (§4.5). The immediate's high bits
    // are consumed by decode's reserved-zero check and by the D4 wrap, and
    // the image word's reserved bit 31 is not a descriptor field (the table
    // write port consumes the full word).
    /* verilator lint_off UNUSEDSIGNAL */
    logic unused_fields;
    /* verilator lint_on UNUSEDSIGNAL */
    assign unused_fields = ^{dp_bundle_q.pc, dp_bundle_q.op[9:5],
                             dp_bundle_q.rs1, dp_bundle_q.rs2,
                             dp_bundle_q.imm[31:TBL_ADDR_W], dp_rs2_q,
                             lane_unused};

endmodule
