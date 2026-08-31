// decode_unit — the §4.2 decode stage: the instruction-word decode map split
// across TWO cycles by the `dq` rank, the pending-entry slot, and the
// backpressure bit that stalls fetch. Sim mirror: `DecodeStage`
// (sim/include/gpu_sim/timing/decode_stage.h), whose reference decode map is
// `Decoder::decode` (sim/src/decoder.cpp) and whose authority is spec §2
// (ISA), §4.2 (frontend) and §4.5 (the unit-local `op` encodings).
//
// Faces, each with its timing_discipline.md classification:
//
//   FETCH REGISTER IN (REGISTERED forward, §4.2). `fd_valid_q` / `fd_warp_q` /
//   `fd_oh_q` / `fd_pc_q` / `fd_instr_q` are the fetch stage's output flops —
//   the sim's `FetchStage::current_output`. `fd_instr_q` is the instruction
//   image's own read register, which is what makes cycle 1's depth budget the
//   tightest in the unit (see THE RANK below). `fd_live` rides beside them
//   COMBINATIONAL, one level off `fd_valid_q`: it is the producer's own
//   doom mask, low for a word the redirect or a squashed prefetch has
//   invalidated, so a doomed word never enters this unit at all.
//
//   PUSH FACE OUT (the write port of `instr_buffer`, §4.2). `push_oh` /
//   `push_entry` / `push_pend_bits` are COMBINATIONAL off the `dq` rank and
//   the pending slot, because the buffer's flops ARE this stage's output
//   register: a word standing on `fd_instr_q` during cycle N is an
//   `ib_entry_t` in the buffer at cycle N+1's edge. TWO registered edges —
//   the rank and the buffer.
//
//   THE ACCEPT IS A ONE-HOT, not a valid plus a warp index, and that is a
//   timing decision rather than a taste one — see THE PUSH ONE-HOT below.
//
//   FETCH-SCAN EXPORTS OUT. `busy_q` is the pending slot's valid bit read
//   straight off the flop (REGISTERED backward). `dq_oh_q` / `pend_oh_q` are
//   REGISTERED one-hots-or-zero: the warp each staging slot holds THIS cycle,
//   all-zero when the slot is empty, which is what the §4.2 fetch scan counts
//   against a warp's remaining room. `fd_take` says this cycle's fetch word
//   enters the rank, and is the enable of `instr_buffer`'s §8 pre-read rank.
//
//   §8 PRE-READ IN (REGISTERED forward, from `instr_buffer`). The pending
//   bits of the word's three register fields, read out of the plane a cycle
//   AHEAD of the push — see THE §8 PENDING BITS below.
//
//   BACKWARD CONTROL IN. `full_q` is the buffer's committed per-warp
//   fullness (§4.2 decode backpressure), COMBINATIONAL backward. `rdr_oh_q`
//   is the §4.2 branch redirect as a REGISTERED one-hot-or-zero: it drops the
//   `dq` and the pending entry of its warp and flushes that warp's buffer,
//   all in the cycle it stands.
//
// ---------------------------------------------------------------------
// THE RANK, AND WHY THE SPLIT FALLS WHERE IT DOES
//
// `fd_instr_q` is an M10K read register: its clock-to-out is ~2.66 ns and its
// clock arrives ~1.24 ns later than a LAB flop's, so a path launched by it has
// roughly 2.7 ns of logic at 150 MHz — TWO LUT levels and no more. Everything
// this unit computes from the raw word is therefore either captured after two
// levels or not computed in cycle 1 at all.
//
//   CYCLE 1, off `fd_instr_q`: the decode KEY (opcode one-hots, funct3
//   predicates, funct7 class compares, reserved-field zero tests) and the 32
//   legality-qualified FORM TERMS `t_*` that read it. Key and term collapse
//   into two levels of adaptive LUTs — no term reads more than the word — so
//   the rank captures the terms, not the key. Nothing deeper is captured:
//   `legal` is a 32-input OR (two more levels), every immediate select is an
//   OR of terms, and every field is a masked OR on top of that.
//
//   THE RANK `dq`: the 32 terms, the raw word bits the fields still need
//   (`dq_word_q`, the instruction's own bit numbering, opcode excluded because
//   the terms consume it whole), the PC, the warp as binary and as a one-hot,
//   and the valid bit.
//
//   CYCLE 2, off flops: the immediate selects and the seven-way masked OR of
//   immediates, `alu_fn`, the unit/op masked ORs, the sources, the class
//   flags, `legal`/`dec_invalid`, then the pend/fresh push mux and (in
//   `instr_buffer`) the write select. FOUR levels from `dq_*` to `entry_q`:
//   two for the masked OR, one for the push mux, one for the buffer's write
//   select.
//
// THE `dec_invalid` FOLD. `dec_invalid` is `!legal`, a 32-input OR, so it
// stands two levels after the rank — one level LATER than a masked field. The
// four entry bits that take it as a term of their own would therefore be five
// levels from the rank (OR at 2, masked OR at 3, push mux at 4, buffer write
// at 5). They are held at four by folding the field's LAST OR into the push
// mux, which is one adaptive LUT of at most six inputs:
//
//     push_bit = pend_valid_q ? pend_bit : (partial_or | (dec_invalid & K))
//
// The bits that need the fold are exactly the ones a positive INVALID value
// sets: the two set bits of `unit`'s UNIT_SYSTEM code (3'b101, bits 0 and 2)
// and the two of `op`'s SYS_OP_INVALID code (3'b110, bits 1 and 2). The
// entry's own `is_invalid` needs no fold — it IS `dec_invalid`, so the push
// mux is its third level. `dec_entry` below keeps the unfolded form, because
// its consumer is the pending slot's flop input, where a fifth level costs
// nothing.
//
// ---------------------------------------------------------------------
// FLOW: `dq`, THE PENDING SLOT AND `busy_q` (§4.2 "Decode backpressure")
//
// Two staging slots stand between the fetch register and the buffer. `dq`
// holds the word being decoded; `pend` holds a decoded entry the buffer
// refused. `busy_q` is `pend`'s valid bit read straight off the flop — the
// sim's `current_busy()` — and fetch consumes it as a full stall.
//
// THE STALL, THE PULL AND THE HOLD ARE THE SAME BIT. `dq` loads from the
// fetch register exactly when `fd_take = fd_valid_q && fd_live && !busy_q`,
// and while `busy_q` stands `dq` HOLDS. The producer's obligation is the
// mirror image: hold the word on `fd_instr_q` while `busy_q` stands. Because
// producer and consumer read the same flop, a word can be neither lost nor
// enrolled twice, whatever else happens inside the stalled cycle.
//
// THE STATE TABLE of `dq`, per cycle, and what leaves it:
//
//   busy_q  dq_valid_q  doomed  full   | this cycle          dq_valid_d
//   ------  ----------  ------  -----  | ------------------  ----------
//     0         0         -      -     | (empty)             fd_take
//     0         1         0      0     | PUSHES              fd_take
//     0         1         0      1     | REFUSED -> pend     fd_take
//     0         1         1      -     | DROPPED             fd_take
//     1         x         -      -     | HELD (pend pushes)  dq_live
//
// NOTHING IS LOST AND NOTHING IS DUPLICATED. The rank's occupant DRAINS in
// every cycle `busy_q` is clear — pushed, moved into `pend`, or dropped by
// the redirect — which is the same set of cycles in which it can be loaded,
// so the load and the drain never collide. In every cycle `busy_q` stands,
// BOTH are frozen: `fd_take` is low, so nothing arrives, and `dq_valid_d` is
// `dq_live`, so what is there stays there. `pend` takes an entry only from a
// refusal (`pend_load` requires `!pend_valid_q`), holds it while the buffer
// keeps refusing, and clears the cycle it pushes or is dropped.
//
// THE DOOM MASK IS PER SLOT AND IT MUST BE, because `rdr_oh_q` stands for one
// cycle. A doomed `dq` entry is dropped in that cycle whether or not the rank
// is frozen: under `busy_q` the hold term is `dq_live`, not `dq_valid_q`, so a
// redirect that arrives while the rank is held kills the entry then and there
// rather than letting it push after the one-hot has fallen.
//
// ---------------------------------------------------------------------
// THE PUSH ONE-HOT
//
// `push_oh[w]` is "this cycle's push lands in warp w's buffer", and it is ONE
// adaptive LUT of five REGISTERED inputs:
//
//     push_oh[w] = (pend_oh_q[w] | (dq_oh_q[w] & ~busy_q))
//                  & ~full_q[w] & ~rdr_oh_q[w]
//
// It is EXACT against the scalar form it replaces, term for term, because
// both staging one-hots carry their own emptiness (THE IN-FLIGHT EXPORTS
// below): `pend_oh_q[w]` asserts only when the slot is occupied AND its warp
// is w, so under it `full_q[w]` IS `pend_full`, `rdr_oh_q[w]` IS the doom bit
// `pend_live` tests, and the product is `push_pend` restricted to w. The `dq`
// arm is the same statement under `!busy_q` (= `!pend_valid_q`), and the two
// arms are DISJOINT because the first needs `pend_valid_q` set and the second
// needs it clear, so `push_oh` is one-hot-or-zero by construction.
//
// WHY THE ONE-HOT IS THE POINT. The scalar form put a chain in front of every
// entry flop in the buffer: an eight-wide AND-OR for the doom test, a scalar
// accept, then a warp DECODE of that accept inside the buffer, then the write
// select — four lookups and two wide fan-out hops on a path launched by the
// registered redirect. The per-warp product answers the same question with no
// reduction and no decode, because the question was already per warp: the
// buffer's write select becomes `push_oh[w] & wr_oh[w][i]` directly, so the
// redirect reaches an entry flop through TWO lookups. The eight-wide AND-OR
// forms survive only where the bookkeeping genuinely needs a scalar —
// `pend_valid_d` and `pend_load`, whose consumers are single flops.
//
// There is no `push_valid` and no `push_warp`. Nothing needs either: the
// buffer's only reads of them were the decode this replaces, and the binary
// warp index the §8 compares use is each slot's OWN `dq_warp_q` /
// `pend_warp_q`, never the pushed one.
//
// ---------------------------------------------------------------------
// THE IN-FLIGHT EXPORTS (§4.2 fetch eligibility)
//
// A held entry is one instruction already taken out of the stream and owed a
// buffer slot in its warp, so the fetch scan has to count it against that
// warp's remaining room — and to count it, it has to know which warp. Both
// staging slots therefore export their warp as a ONE-HOT, read per warp at
// the head of the path that ends at the instruction image's address, where a
// bit read is one lookup level cheaper than a decode.
//
// THE EXPORTS ARE THE REGISTERS THEMSELVES, with ZERO logic between flop and
// pin, and that is the whole point of the encoding. An empty slot exports
// all-zero rather than a stale one-hot qualified at the port, so the consumer
// needs no valid companion and no AND of its own: emptiness is IN the vector.
// The zero is maintained at the flop's D input, where it is free — the same
// adaptive LUT that chooses between loading and holding writes the zero — so
// the alternative, `dq_oh_reg_q & {NW{dq_valid_q}}`, would buy nothing and
// cost the consumer a level it cannot afford. Per bit:
//
//   dq_oh_q[w]   <= fd_take ? fd_oh_q[w]
//                           : (busy_q & dq_oh_q[w] & ~rdr_oh_q[w])
//   pend_oh_q[w] <= pend_load ? dq_oh_q[w]
//                             : (pend_oh_q[w] & ~rdr_oh_q[w] & full_q[w])
//
// Five inputs each: one adaptive LUT per bit.
//
// THE INVARIANT `|dq_oh_q == dq_valid_q` (and `|pend_oh_q == busy_q`) is what
// makes the zero encoding sound, and it holds term for term against the flow
// above. The rank drains in every cycle `busy_q` is clear, so the hold arm is
// gated on `busy_q`; while frozen it keeps its bit unless the redirect names
// that warp, which is `dq_live`. The pending slot's hold arm is
// `pend_live & pend_full`, which is `pend_oh_q[w] & ~rdr_oh_q[w] & full_q[w]`
// exactly, and its load arm is `pend_load`, on which `pend_oh_q` is already
// zero so the two arms cannot both contribute.
//
// The substitution that collapses each of these to one LUT is that both
// vectors are ONE-HOT while non-zero: bit w is set only for the slot's own
// warp, so `full_q[w]` under it IS that slot's fullness answer and
// `rdr_oh_q[w]` IS its doom bit. The same substitution serves the fullness
// and doom reads in the body. The producer's contract that `fd_oh_q` is the
// one-hot of `fd_warp_q` is what makes the rank's load arm exact in the same
// way — the unit uses the one-hot for every per-warp answer and the binary
// index only for the §8 warp compares, so the two cannot drift inside this
// unit, and a producer that broke the pairing would under-count this rank in
// its own scan.
//
// ---------------------------------------------------------------------
// THE §8 PENDING BITS THAT RIDE WITH THE PUSHED ENTRY
//
// `instr_buffer` keeps three §8 pending bits beside every entry it holds —
// one per register field the §4.3 RAW/WAW conjunction reads — and the value
// a slot must carry during cycle t is `(pending(t-1) & ~clr(t-1))` at that
// field (`instr_buffer`'s header states the contract and its induction). The
// bits of a NEWLY PUSHED entry are NOT read out of the plane at push time. A
// push-time read does not close: the entry's register fields are themselves
// two levels of masked OR off `dq`, and an indexed read of the plane behind
// them is a 256:1 mux plus the clear compare plus the buffer's write select —
// six levels, on a path that ends at every pending flop of the warp.
//
// So the read moves a cycle EARLIER, to the cycle the word stands on the
// fetch register, and the bits are then MAINTAINED through the staging slots:
//
//   PRE-READ (cycle c, in `instr_buffer` because the plane lives there). The
//   warp select `pending_q[fd_warp_q]` and the clear mask are pure flop logic
//   and resolve early; the only M10K-launched work is the register select off
//   the RAW field bits of `fd_instr_q`, done as one 16:1 per half of the
//   register file (16 data + 4 select = two adaptive LUT levels) with the
//   fifth field bit deferred. Six bits come back registered — two halves for
//   each of the three RAW fields rs1/rs2/rd — carrying
//   `(pending(c) & ~clr(c))` at each.
//
//   THE FORM PICK IS DEFERRED WITH THEM. The three raw fields are read
//   unconditionally because cycle 1 does not yet know the form. Cycle 2
//   applies the §4.5 field rules to the READ instead of to the address:
//   `rs1` reads x0 unless `use_rs1`, and TMMA's second source is the rd-FIELD
//   register (§4.4), so the rs2 slot takes the rd read. A field that decodes
//   to x0 must present a ZERO bit, which it does by construction: register 0
//   of every pending word is a constant zero and both scoreboard faces
//   discard a register-0 name (§7), so masking the read to zero and naming
//   register 0 agree.
//
//   MAINTENANCE. Write V(t) for `(pending(t) & ~clr(t))` at a given warp and
//   register. A staging slot holding an entry during cycle t carries V(t-1),
//   the same contract the buffer's own slots carry, and §8's clear-then-set
//   order gives `pending(t) = V(t-1) | set(t-1)` — where `set(t-1)` is
//   exactly what the `set_prev_*_q` port presents during t. So
//
//       upd(t) = (V(t-1) | set_match(t)) & ~clr_match(t) = V(t)
//
//   is BOTH the value the slot takes for cycle t+1 and the value it must
//   write into the buffer if it pushes at t. One expression serves both.
//
//   THE THREE CASES, all of which must land on V(p) at the push cycle p:
//     - pushed in its first `dq` cycle t: the pre-read gives V(t-1) directly,
//       `upd(t)` gives V(t). The pre-read applies clr(c) itself, at the plane
//       word, which is why no delayed copy of the clear port is needed here.
//     - held under `busy_q`: `dq_pb_q` takes `upd` at every held edge, so it
//       carries V(t-1) on every cycle t it is read, by induction.
//     - refused into `pend` at t and pushed at p > t: `pend` loads `upd(t)` =
//       V(t), which is the V(t'-1) its first cycle t' = t+1 owes, and takes
//       `upd` at every held edge after that.
//   `dq_fresh_q` — a plain flop of `fd_take`, so it means "the rank was loaded
//   at the last edge" and nothing else — picks the pre-read on the first
//   cycle and the maintained bit on every later one.
//
//   `pend` stores its three bits and its three register ids in DECODED form
//   (the entry's own `rs1`/`rs2`/`rd`, x0 included), so its maintenance is
//   three plain compares; `dq` keeps the RAW fields, because its form is not
//   known when it loads.
//
// ---------------------------------------------------------------------
// REDIRECT (§4.2 "Branch handling" point 3)
//
// `rdr_oh_q` is a REGISTERED one-hot-or-zero produced at the front-end
// boundary. In the cycle it stands it drops the `dq` entry and the pending
// entry of its warp, and the same vector flushes that warp's buffer at
// `instr_buffer` — one cycle, one vector, no compare anywhere on the path.
// A doomed FETCH word never reaches this unit: `fd_live` is already masked.
//
// DECODE HAS NO FAULT ROLE (§4.2, §4.8.4 point 2). `EBREAK` and the
// no-legal-decode `INVALID` are enrolled into the instruction buffer like
// every other instruction and register their panic at ISSUE, behind the
// scheduler's branch-shadow gate — which is exactly what makes a
// speculatively fetched `EBREAK` in a branch shadow harmless. There is no
// panic, no halt and no special deferral anywhere in this unit.
//
// ---------------------------------------------------------------------
// SOURCE-REGISTER ZEROING IS LOAD-BEARING (§7, §8)
//
// `ib_entry_t` carries no source-count field: the scoreboard reads `rs1` and
// `rs2` unconditionally and excludes only x0. Every instruction form whose
// `rs1`/`rs2` bit positions are really immediate bits — LUI, AUIPC, JAL, the
// issue-consumed control ops, every illegal word — must therefore leave those
// fields at x0, or it would manufacture a RAW dependency on a register no
// instruction writes and hold its warp forever. BOTH fields are therefore
// masked: `use_rs1` / `use_rs2` are the OR of the forms that really read a
// source register, and a form that does not appear in them reads x0. That
// opt-in is what the sim expresses as a per-form source count.
//
// TMMA is the one form whose sources are not the encoded source fields: the
// §4.4 field mux is decode-side, so `rs2` carries the rd-FIELD register (the
// weight scratchpad base) and `has_rd` is 0. No third GPRF read port exists
// and the operand collector has no TMMA case.
//
// ---------------------------------------------------------------------
// THE MAP IS FLAT (§4.5): ONE-HOT FORM TERMS AND MASKED ORs
//
// The map is pure combinational width with no mux chain and no post-decode
// override anywhere on a field's path:
//
//   1. THE KEY. Opcode one-hots, funct3 predicates, funct7 class compares and
//      the reserved-field zero tests. Each is a function of instruction-word
//      bits alone.
//
//   2. THE FORM TERMS, `t_*`. One signal per decoded form, and each is
//      LEGALITY-QUALIFIED: a form term is asserted only for encodings §4.8.3
//      accepts, so `t_branch` is low for the reserved BRANCH funct3 values and
//      `t_sfu` is low when the SFU reserved field is nonzero. The whole
//      legality question is answered here, once, in parallel with the fields
//      rather than in series ahead of them. `legal` is the OR of the terms and
//      `is_invalid` its complement — the terms are the single source of truth
//      about what decodes, so a form that is added or restricted is changed in
//      exactly one place. These are the signals the rank captures.
//
//   3. THE FIELDS, each a MASKED OR over the form terms. Because every term is
//      already legality-qualified, an illegal word asserts none of them and
//      every masked OR reads all-zero by construction: the x0 sources, the
//      zero immediate and the cleared class flags of the §4.8.3 INVALID entry
//      fall out of the structure with no override to apply them. Only the four
//      bits that must carry a POSITIVE value for INVALID — the two set bits of
//      `unit`'s UNIT_SYSTEM code and the two of `op`'s SYS_OP_INVALID code —
//      take `is_invalid` as a term of their own, and those four are the ones
//      folded into the push mux above.
//
// The structure is chosen for depth, not taste. A case chain over opcode and
// funct3 puts a mux tree in series with the decode key and then a legality
// override in series with the tree; the masked OR puts one level of
// conjunction and one of disjunction after the terms, and the widest field —
// the immediate — collapses further, because the seven RV32 immediate forms
// share instruction bits so densely that no output bit has more than three
// distinct sources.
module decode_unit #(
    parameter int unsigned NUM_WARPS = issue_pkg::NUM_WARPS,
    parameter int unsigned WARP_W    = issue_pkg::WARP_W
) (
    input  logic                 clk,
    input  logic                 rst_n,

    // ---- fetch->decode register in (REGISTERED forward, §4.2) -------------
    // `fd_live` is the producer's doom mask, one combinational level off
    // `fd_valid_q`; a word it clears is never taken (header).
    input  logic                 fd_valid_q,
    input  logic                 fd_live,
    input  logic [NUM_WARPS-1:0] fd_oh_q,
    input  logic [WARP_W-1:0]    fd_warp_q,
    input  logic [31:0]          fd_pc_q,
    input  logic [31:0]          fd_instr_q,

    // ---- rank load out (COMBINATIONAL) ------------------------------------
    // This cycle's fetch word enters the rank. It is the enable of
    // `instr_buffer`'s §8 pre-read rank, which captures the plane bits of the
    // same word (header).
    output logic                 fd_take,

    // ---- §8 pre-read in (REGISTERED forward, from `instr_buffer`) ---------
    // Per RAW register field of the word now standing in the rank, the plane
    // bit for both halves of the register file: index [k] is the bit of
    // register {k, field[3:0]}, carrying `(pending & ~clr)` as of the cycle
    // the word stood on the fetch register. Meaningful while
    // `dq_valid_q && dq_fresh_q`.
    input  logic [1:0]           pre_rs1_h_q,
    input  logic [1:0]           pre_rs2_h_q,
    input  logic [1:0]           pre_rd_h_q,

    // ---- §8 maintenance ports in (REGISTERED forward) ---------------------
    // The scoreboard's clear port exactly as `instr_buffer` and `scoreboard`
    // see it, and the issue stage's set face delayed one cycle — the same two
    // ports the buffer maintains its own slots from, applied here to the
    // staging slots (header).
    input  logic                             cmt_valid_q,
    input  logic [WARP_W-1:0]                cmt_warp_q,
    input  logic [issue_pkg::DEST_W-1:0]     cmt_dest_q,
    input  logic                             set_prev_valid_q,
    input  logic [WARP_W-1:0]                set_prev_warp_q,
    input  logic [issue_pkg::DEST_W-1:0]     set_prev_reg_q,

    // ---- instruction-buffer push face out (the buffer's write port) -------
    // Combinational off the rank and the pending slot; the buffer's flops are
    // this stage's output register (header).
    output logic [NUM_WARPS-1:0]             push_oh,
    output issue_pkg::ib_entry_t             push_entry,
    output logic [issue_pkg::IB_PEND_W-1:0]  push_pend_bits,

    // ---- decode backpressure out (REGISTERED backward, §4.2) --------------
    // The pending slot's valid bit, read by fetch as a full stall.
    output logic                 busy_q,

    // ---- in-flight one-hots out (REGISTERED backward, §4.2) ---------------
    // The warp each staging slot holds THIS cycle, all-zero when the slot is
    // empty, for the §4.2 fetch scan. Bare flop outputs: the zero is
    // maintained at the D input, so no valid companion and no port-side AND
    // stands between the register and the consumer (header).
    output logic [NUM_WARPS-1:0] dq_oh_q,
    output logic [NUM_WARPS-1:0] pend_oh_q,

    // ---- backward control in ----------------------------------------------
    // `full_q` is `instr_buffer`'s committed per-warp fullness (REGISTERED
    // backward, a bare flop read start-of-cycle); `rdr_oh_q` is the §4.2 branch redirect as a REGISTERED
    // one-hot-or-zero, which drops the staged entries of the named warp in the
    // cycle it is asserted.
    input  logic [NUM_WARPS-1:0] full_q,
    input  logic [NUM_WARPS-1:0] rdr_oh_q
);

    // Body aliases: qualify once (rtl_coding_standard.md § Imports).
    localparam int unsigned OP_W   = issue_pkg::OP_W;
    localparam int unsigned DEST_W = issue_pkg::DEST_W;
    localparam int unsigned UNIT_W = issue_pkg::UNIT_W;
    localparam int unsigned PEND_W = issue_pkg::IB_PEND_W;
    localparam int unsigned P_RS1  = issue_pkg::IB_PEND_RS1;
    localparam int unsigned P_RS2  = issue_pkg::IB_PEND_RS2;
    localparam int unsigned P_RD   = issue_pkg::IB_PEND_RD;

    // ---- RV32 opcodes (§2.1, §2.2-§2.7) -----------------------------------
    localparam logic [6:0] OPC_LUI     = 7'b0110111;
    localparam logic [6:0] OPC_AUIPC   = 7'b0010111;
    localparam logic [6:0] OPC_JAL     = 7'b1101111;
    localparam logic [6:0] OPC_JALR    = 7'b1100111;
    localparam logic [6:0] OPC_BRANCH  = 7'b1100011;
    localparam logic [6:0] OPC_LOAD    = 7'b0000011;
    localparam logic [6:0] OPC_STORE   = 7'b0100011;
    localparam logic [6:0] OPC_OP_IMM  = 7'b0010011;
    localparam logic [6:0] OPC_OP      = 7'b0110011;
    localparam logic [6:0] OPC_FENCE   = 7'b0001111;
    localparam logic [6:0] OPC_SYSTEM  = 7'b1110011;
    localparam logic [6:0] OPC_TENSOR  = 7'b0001011;   // custom-0 (§2.2, §2.6)
    localparam logic [6:0] OPC_SFU     = 7'b0101011;   // custom-1 (§2.3)
    localparam logic [6:0] OPC_SHLD    = 7'b1011011;   // custom-2 (§2.4-§2.7)
    localparam logic [6:0] OPC_SHST    = 7'b1111011;   // custom-3 (§2.4)

    // ---- funct7 (§2.1) -----------------------------------------------------
    localparam logic [6:0] F7_BASE   = 7'h00;
    localparam logic [6:0] F7_ALT    = 7'h20;   // SUB, SRA
    localparam logic [6:0] F7_MULDIV = 7'h01;   // the M extension

    // ---- funct3, RV32I integer ops (§2.1) ---------------------------------
    localparam logic [2:0] F3_ADD_SUB = 3'h0;
    localparam logic [2:0] F3_SLL     = 3'h1;
    localparam logic [2:0] F3_SLT     = 3'h2;
    localparam logic [2:0] F3_SLTU    = 3'h3;
    localparam logic [2:0] F3_XOR     = 3'h4;
    localparam logic [2:0] F3_SRL_SRA = 3'h5;
    localparam logic [2:0] F3_OR      = 3'h6;
    localparam logic [2:0] F3_AND     = 3'h7;

    // ---- funct3, SYSTEM (§4.8.3, §6.4) ------------------------------------
    localparam logic [2:0] F3_PRIV  = 3'h0;   // ECALL / EBREAK
    localparam logic [2:0] F3_CSRRS = 3'h2;   // the one accepted CSR form

    // The five §6.4 identity CSRs, 0xC00..0xC04: the high nine address
    // bits are common and the low three are the `ALU_CSR_*` id (§4.5).
    localparam logic [8:0] CSR_ID_HI = 9'h180;

    // ---- funct3, custom-0 (§2.2, §2.6) ------------------------------------
    localparam logic [2:0] F3_TMMA_LO = 3'h0;
    localparam logic [2:0] F3_TMMA_HI = 3'h1;
    localparam logic [2:0] F3_TMEMRD  = 3'h2;
    localparam logic [2:0] F3_TMEMZ   = 3'h3;
    localparam logic [2:0] F3_TWAIT   = 3'h4;
    localparam logic [2:0] F3_SETRPC  = 3'h5;
    localparam logic [2:0] F3_JOIN    = 3'h6;

    // ---- funct3, custom-1 (§2.3) ------------------------------------------
    localparam logic [2:0] F3_TLOOKUP = 3'h0;
    localparam logic [2:0] F3_SFU     = 3'h1;

    // ---- funct3, custom-2 / custom-3 (§2.4, §2.5, §2.7) -------------------
    localparam logic [2:0] F3_BARRIER  = 3'h0;
    localparam logic [2:0] F3_TMEMBASE = 3'h1;
    localparam logic [2:0] F3_SHW      = 3'h2;   // SHLD / SHST, word-only
    localparam logic [2:0] F3_TMEMLD   = 3'h3;
    localparam logic [2:0] F3_CPASYNC  = 3'h4;
    localparam logic [2:0] F3_CPSHAPE  = 3'h5;
    localparam logic [2:0] F3_CPWAIT   = 3'h6;
    localparam logic [2:0] F3_GBARRIER = 3'h7;

    // =====================================================================
    // CYCLE 1 — the decode key and the legality-qualified form terms
    // =====================================================================
    // Everything below reads `fd_instr_q` and nothing else, and lands two
    // adaptive-LUT levels after it: that is the whole budget an M10K read
    // register affords at 150 MHz (header).

    logic [6:0]  opcode;
    logic [2:0]  f3;
    logic [6:0]  f7;
    logic [11:0] imm12;

    assign opcode = fd_instr_q[6:0];
    assign f3     = fd_instr_q[14:12];
    assign f7     = fd_instr_q[31:25];
    assign imm12  = fd_instr_q[31:20];

    // Opcode one-hots, funct3 predicates, funct7 class compares and the
    // reserved-field zero tests. Every one reads instruction-word bits alone.
    logic o_lui, o_auipc, o_jal, o_jalr, o_branch, o_load, o_store, o_opimm;
    logic o_op, o_fence, o_system, o_tensor, o_sfu, o_shld, o_shst;

    assign o_lui    = (opcode == OPC_LUI);
    assign o_auipc  = (opcode == OPC_AUIPC);
    assign o_jal    = (opcode == OPC_JAL);
    assign o_jalr   = (opcode == OPC_JALR);
    assign o_branch = (opcode == OPC_BRANCH);
    assign o_load   = (opcode == OPC_LOAD);
    assign o_store  = (opcode == OPC_STORE);
    assign o_opimm  = (opcode == OPC_OP_IMM);
    assign o_op     = (opcode == OPC_OP);
    assign o_fence  = (opcode == OPC_FENCE);
    assign o_system = (opcode == OPC_SYSTEM);
    assign o_tensor = (opcode == OPC_TENSOR);
    assign o_sfu    = (opcode == OPC_SFU);
    assign o_shld   = (opcode == OPC_SHLD);
    assign o_shst   = (opcode == OPC_SHST);

    logic f7_base, f7_alt, f7_muldiv;

    assign f7_base   = (f7 == F7_BASE);
    assign f7_alt    = (f7 == F7_ALT);
    assign f7_muldiv = (f7 == F7_MULDIV);

    // funct3 predicates. Each reads the three funct3 bits and nothing else.
    logic f3_shift;    // the I-type shifts, whose immediate is a shamt
    logic f3_alt_ok;   // the two R-type funct3 values funct7 0x20 is legal on
    logic f3_br_ok;    // BRANCH reserves funct3 0x2 and 0x3 (§2.1)
    logic f3_ld_ok;    // LOAD reserves funct3 0x3, 0x6 and 0x7 (§2.1)
    logic f3_st_ok;    // STORE has no sign-extending or doubleword form

    assign f3_shift  = (f3 == F3_SLL) || (f3 == F3_SRL_SRA);
    assign f3_alt_ok = (f3 == F3_ADD_SUB) || (f3 == F3_SRL_SRA);
    assign f3_br_ok  = (f3 != 3'h2) && (f3 != 3'h3);
    assign f3_ld_ok  = (f3 != 3'h3) && (f3 != 3'h6) && (f3 != 3'h7);
    assign f3_st_ok  = (f3 <= 3'h2);

    // Reserved-field and address tests. The SFU reserved field is written as
    // two four-bit halves deliberately: each half resolves alongside the
    // opcode one-hots, so `t_sfu` below reads six one-level signals and lands
    // in the same rank as every other form term instead of one behind them.
    logic sfu_rsv_hi, sfu_rsv_lo;
    logic sys_imm_z, sys_imm_one, csr_hi_ok, csr_lo_ok, rs1_x0;

    assign sfu_rsv_hi  = ~|fd_instr_q[31:28];
    assign sfu_rsv_lo  = ~|fd_instr_q[27:24];
    assign sys_imm_z   = (imm12 == 12'd0);
    assign sys_imm_one = (imm12 == 12'd1);
    assign csr_hi_ok   = (imm12[11:3] == CSR_ID_HI);
    assign csr_lo_ok   = (imm12[2:0] <= 3'd4);
    assign rs1_x0      = (fd_instr_q[19:15] == {DEST_W{1'b0}});

    // The legality-qualified form terms. One signal per decoded form, each
    // false for every encoding §4.8.3 rejects. The illegal set is therefore
    // "no term asserted" — including the reserved custom-0 / custom-2 funct3
    // 0x7, everything but funct3 0x2 in custom-3, and every unrecognized
    // opcode, for which no one-hot fires.
    logic t_op_alu, t_op_md, t_opimm_i, t_opimm_sh, t_lui, t_auipc, t_jal;
    logic t_jalr, t_branch, t_load, t_store, t_fence;
    logic t_ecall, t_ebreak, t_csr;
    logic t_tmma, t_tmemrd, t_tmemz, t_twait, t_setrpc, t_join;
    logic t_tlookup, t_sfu;
    logic t_barrier, t_gbarrier, t_tmembase, t_shldw, t_tmemld, t_cpasync;
    logic t_cpshape, t_cpwait, t_shst;

    // funct7 is checked on every R-type arm: a reserved value is an illegal
    // instruction, not a silently accepted ADD (§4.8.3). 0x20 is legal only on
    // ADD/SUB and SRL/SRA, and 0x01 is the M extension.
    assign t_op_alu   = o_op && (f7_base || (f7_alt && f3_alt_ok));
    assign t_op_md    = o_op && f7_muldiv;

    // A shift-immediate carries a 5-bit shamt, not a signed 12-bit immediate;
    // its upper funct7 half is reserved, and 0x20 there selects SRAI.
    assign t_opimm_i  = o_opimm && !f3_shift;
    assign t_opimm_sh = o_opimm && f3_shift &&
                        (f7_base || (f7_alt && (f3 == F3_SRL_SRA)));

    assign t_lui      = o_lui;
    assign t_auipc    = o_auipc;
    assign t_jal      = o_jal;
    assign t_jalr     = o_jalr && (f3 == 3'd0);
    assign t_branch   = o_branch && f3_br_ok;
    assign t_load     = o_load && f3_ld_ok;
    assign t_store    = o_store && f3_st_ok;
    // A single-hart machine needs no ordering action, so FENCE has no
    // reserved-field obligation of its own; it dispatches as an ALU ADD with
    // has_rd = 0 below (§2.1, §4.5).
    assign t_fence    = o_fence;

    // The accepted SYSTEM forms are ECALL, EBREAK, and CSRRS rd, csr, x0 on
    // one of the five §6.4 identity registers (§4.8.3, §6.4).
    assign t_ecall    = o_system && (f3 == F3_PRIV) && sys_imm_z;
    assign t_ebreak   = o_system && (f3 == F3_PRIV) && sys_imm_one;
    assign t_csr      = o_system && (f3 == F3_CSRRS) && rs1_x0 &&
                        csr_hi_ok && csr_lo_ok;

    assign t_tmma     = o_tensor && ((f3 == F3_TMMA_LO) || (f3 == F3_TMMA_HI));
    assign t_tmemrd   = o_tensor && (f3 == F3_TMEMRD);
    assign t_tmemz    = o_tensor && (f3 == F3_TMEMZ);
    assign t_twait    = o_tensor && (f3 == F3_TWAIT);
    assign t_setrpc   = o_tensor && (f3 == F3_SETRPC);
    assign t_join     = o_tensor && (f3 == F3_JOIN);

    // imm12[11:4] are reserved-zero on SFU: rejecting them is a decode
    // obligation, so the unit performs no check of its own (§2.3).
    assign t_tlookup  = o_sfu && (f3 == F3_TLOOKUP);
    assign t_sfu      = o_sfu && (f3 == F3_SFU) && sfu_rsv_hi && sfu_rsv_lo;

    assign t_barrier  = o_shld && (f3 == F3_BARRIER);
    assign t_tmembase = o_shld && (f3 == F3_TMEMBASE);
    assign t_shldw    = o_shld && (f3 == F3_SHW);
    assign t_tmemld   = o_shld && (f3 == F3_TMEMLD);
    assign t_cpasync  = o_shld && (f3 == F3_CPASYNC);
    assign t_cpshape  = o_shld && (f3 == F3_CPSHAPE);
    assign t_cpwait   = o_shld && (f3 == F3_CPWAIT);
    assign t_gbarrier = o_shld && (f3 == F3_GBARRIER);
    assign t_shst     = o_shst && (f3 == F3_SHW);

    // =====================================================================
    // THE RANK `dq`
    // =====================================================================
    // The terms, the word bits the fields still need, the PC and the warp.
    // `dq_word_q` keeps the INSTRUCTION'S OWN bit numbering and stops at bit
    // 7: nothing after this point reads the opcode, because the form terms
    // have consumed it, and nothing reads bits 6:0 at all.
    logic                 dq_valid_q;
    logic                 dq_fresh_q;
    logic [31:7]          dq_word_q;
    logic [31:0]          dq_pc_q;
    logic [WARP_W-1:0]    dq_warp_q;

    logic t_op_alu_q, t_op_md_q, t_opimm_i_q, t_opimm_sh_q, t_lui_q;
    logic t_auipc_q, t_jal_q, t_jalr_q, t_branch_q, t_load_q, t_store_q;
    logic t_fence_q, t_ecall_q, t_ebreak_q, t_csr_q;
    logic t_tmma_q, t_tmemrd_q, t_tmemz_q, t_twait_q, t_setrpc_q, t_join_q;
    logic t_tlookup_q, t_sfu_q;
    logic t_barrier_q, t_tmembase_q, t_shldw_q, t_tmemld_q, t_cpasync_q;
    logic t_cpshape_q, t_cpwait_q, t_shst_q, t_gbarrier_q;

    // ---- the pending slot -------------------------------------------------
    issue_pkg::ib_entry_t pend_entry_q;
    logic                 pend_valid_q;
    logic [WARP_W-1:0]    pend_warp_q;
    logic [PEND_W-1:0]    pend_pb_q;      // §8 bits, DECODED fields
    logic [DEST_W-1:0]    pend_rs1_q;
    logic [DEST_W-1:0]    pend_rs2_q;
    logic [DEST_W-1:0]    pend_rd_q;

    logic [PEND_W-1:0]    dq_pb_q;        // §8 bits, RAW fields

    // ---- flow -------------------------------------------------------------
    logic fd_new;        // a live word stands on the fetch register
    logic dq_doom;       // the redirect names the rank's warp
    logic dq_live;       // the rank's entry survives into this cycle
    logic dq_full;       // the rank's warp is full
    logic pend_doom;
    logic pend_live;
    logic pend_full;
    logic pend_load;     // the rank's entry is refused and enters the slot
    logic pend_valid_d;
    logic dq_valid_d;

    assign fd_new  = fd_valid_q && fd_live;
    assign fd_take = fd_new && !busy_q;

    // BOTH fullness answers and BOTH doom answers are AND-ORs against the
    // slots' own one-hots, so each is a function of registered state alone and
    // the redirect selects BETWEEN two ready answers rather than standing
    // ahead of them. Reading `full_q` and `rdr_oh_q` through the same one-hot
    // the exports carry is also what lets each export be one adaptive LUT
    // (header).
    assign dq_doom   = |(dq_oh_q   & rdr_oh_q);
    assign pend_doom = |(pend_oh_q & rdr_oh_q);
    assign dq_full   = |(dq_oh_q   & full_q);
    assign pend_full = |(pend_oh_q & full_q);

    assign dq_live   = dq_valid_q   && !dq_doom;
    assign pend_live = pend_valid_q && !pend_doom;

    assign pend_load  = dq_live && !pend_valid_q &&  dq_full;

    // The push face's accept, per warp and in one lookup (header). The scalar
    // `push_pend` / `push_fresh` pair this replaces is recoverable as
    // `|push_oh`, and nothing needs it.
    always_comb begin
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            push_oh[w] = (pend_oh_q[w] | (dq_oh_q[w] & ~busy_q))
                         & ~full_q[w] & ~rdr_oh_q[w];
        end
    end

    assign pend_valid_d = (pend_live && pend_full) || pend_load;
    // The rank drains in every cycle `busy_q` is clear and freezes in every
    // cycle it stands; the doom mask applies in both (header state table).
    assign dq_valid_d   = busy_q ? dq_live : fd_take;

    assign busy_q = pend_valid_q;

    // =====================================================================
    // CYCLE 2 — the fields, each a masked OR over the registered form terms
    // =====================================================================

    logic [DEST_W-1:0] rd_f;
    logic [DEST_W-1:0] rs1_f;
    logic [DEST_W-1:0] rs2_f;
    logic [2:0]        q_f3;

    assign rd_f  = dq_word_q[11:7];
    assign rs1_f = dq_word_q[19:15];
    assign rs2_f = dq_word_q[24:20];
    assign q_f3  = dq_word_q[14:12];

    // ---- immediate forms (§2.1) -------------------------------------------
    // `imm_z` is the ZERO-extended imm12: a TMEM row index (§2.2), a TMEMBASE
    // base, an SFU function-id word (§2.3) and a TWAIT/CPWAIT threshold
    // (§2.2/§2.7.3) are unsigned quantities that are never sign-extended.
    // `imm_shamt` is the 5-bit shift amount an I-type shift carries.
    logic [31:0] imm_i;
    logic [31:0] imm_s;
    logic [31:0] imm_b;
    logic [31:0] imm_u;
    logic [31:0] imm_j;
    logic [31:0] imm_z;
    logic [31:0] imm_shamt;

    assign imm_i     = {{20{dq_word_q[31]}}, dq_word_q[31:20]};
    assign imm_s     = {{20{dq_word_q[31]}}, dq_word_q[31:25], dq_word_q[11:7]};
    assign imm_b     = {{19{dq_word_q[31]}}, dq_word_q[31], dq_word_q[7],
                        dq_word_q[30:25], dq_word_q[11:8], 1'b0};
    assign imm_u     = {dq_word_q[31:12], 12'd0};
    assign imm_j     = {{11{dq_word_q[31]}}, dq_word_q[31], dq_word_q[19:12],
                        dq_word_q[20], dq_word_q[30:21], 1'b0};
    assign imm_z     = {20'd0, dq_word_q[31:20]};
    assign imm_shamt = {27'd0, dq_word_q[24:20]};

    logic legal;
    logic dec_invalid;

    // `legal` IS THE OR OF THE 31 TERMS, IN TWO LEVELS AND NO MORE. Left to
    // itself the synthesizer picks its own tree for a 31-input disjunction and
    // is free to reach for whatever sub-OR of the same terms already exists —
    // an IMMEDIATE SELECT, say, which is a two-term OR of the very same flops
    // — and building on one of those costs a level that a balanced tree does
    // not: the term arrives at a partial that was sized for a different job,
    // and the partial arrives at another. So the partials are written HERE, at
    // the width a six-input lookup holds, and KEPT, which is what stops the
    // sharing: no group below is the same function as any select in the map,
    // and the final disjunction reads six nodes. Two levels from the rank to
    // `dec_invalid`, for every one of the 31 terms.
    //
    // The groups are the term list in source order, six terms then five and a
    // second six at the tail, and their membership carries no meaning at all —
    // the function is a disjunction and any partition of it computes the same
    // thing. Six groups rather than five is what keeps EVERY group inside one
    // lookup: five would need a group of seven, and one of six with a
    // single-term partner would put a kept buffer in front of that term
    // instead of a lookup it shares.
    localparam int unsigned LEG_NGRP = 6;

    (* keep = 1, dont_touch = "yes" *) logic [LEG_NGRP-1:0] legal_part;

    assign legal_part[0] = t_op_alu_q || t_op_md_q || t_opimm_i_q ||
                           t_opimm_sh_q || t_lui_q || t_auipc_q;
    assign legal_part[1] = t_jal_q || t_jalr_q || t_branch_q || t_load_q ||
                           t_store_q;
    assign legal_part[2] = t_fence_q || t_ecall_q || t_ebreak_q || t_csr_q ||
                           t_tmma_q;
    assign legal_part[3] = t_tmemrd_q || t_tmemz_q || t_twait_q ||
                           t_setrpc_q || t_join_q;
    assign legal_part[4] = t_tlookup_q || t_sfu_q || t_barrier_q ||
                           t_tmembase_q || t_shldw_q;
    assign legal_part[5] = t_tmemld_q || t_cpasync_q || t_cpshape_q ||
                           t_cpwait_q || t_shst_q || t_gbarrier_q;

    assign legal = |legal_part;
    // The complement rides INTO the consumers rather than standing as a
    // lookup of its own: an inversion is free at a lookup's input, so
    // `dec_invalid` and `legal` are the same second level.
    assign dec_invalid = !legal;

    // The ARITH function code. funct3 selects the base function and funct7
    // 0x20 promotes ADD to SUB and SRL to SRA — both a +1 in the §4.5 code
    // assignment, so the promotion is one OR rather than a second decode.
    //
    // THE ALTERNATE BIT IS READ OFF ONE WORD BIT AND TWO TERMS, not off a
    // funct7 compare, and that is exact rather than approximate. `t_op_alu`
    // already accepted only funct7 0x00 or 0x20 (0x20 with funct3 in {0, 5}),
    // and `t_opimm_sh` only 0x00 or 0x20-with-funct3-5; within either set
    // funct7 == 0x20 IFF word bit 30 is set, because every other bit of the
    // two accepted values is zero. Deriving it from the terms instead of
    // recomputing `f7 == 0x20` keeps `alu_fn` one level off the rank: bit 0 is
    // the only bit the promotion touches (ADD and SRL are both even), and it
    // is one adaptive LUT of funct3, word bit 30 and the two terms. An
    // I-TYPE non-shift must NOT promote — ADDI with a negative immediate stays
    // ADD — and it does not, because `t_opimm_i` is absent from the term pair.
    logic [3:0] fn_base;
    logic       fn_alt;
    logic [3:0] alu_fn;

    always_comb begin
        case (q_f3)
            F3_ADD_SUB: fn_base = dispatch_pkg::ALU_FN_ADD;
            F3_SLL:     fn_base = dispatch_pkg::ALU_FN_SLL;
            F3_SLT:     fn_base = dispatch_pkg::ALU_FN_SLT;
            F3_SLTU:    fn_base = dispatch_pkg::ALU_FN_SLTU;
            F3_XOR:     fn_base = dispatch_pkg::ALU_FN_XOR;
            F3_SRL_SRA: fn_base = dispatch_pkg::ALU_FN_SRL;
            F3_OR:      fn_base = dispatch_pkg::ALU_FN_OR;
            F3_AND:     fn_base = dispatch_pkg::ALU_FN_AND;
            default:    fn_base = dispatch_pkg::ALU_FN_ADD;
        endcase
    end

    assign fn_alt = dq_word_q[30] && (t_op_alu_q || t_opimm_sh_q);
    assign alu_fn = fn_base | {3'd0, fn_alt};

    // The routed unit. UNIT_ALU is the all-zero code, so every ALU-path form
    // contributes no term and the OR reads it by default. INVALID is the one
    // non-form producer here: it routes to UNIT_SYSTEM, where it is
    // issue-consumed off `is_invalid` and reaches no unit (§4.8.3). Its term
    // is kept OUT of `unit_p` so the push mux can absorb it (header).
    localparam logic [UNIT_W-1:0] U_MULTIPLY = dispatch_pkg::UNIT_MULTIPLY;
    localparam logic [UNIT_W-1:0] U_DIVIDE   = dispatch_pkg::UNIT_DIVIDE;
    localparam logic [UNIT_W-1:0] U_LDST     = dispatch_pkg::UNIT_LDST;
    localparam logic [UNIT_W-1:0] U_SFU      = dispatch_pkg::UNIT_SFU;
    localparam logic [UNIT_W-1:0] U_SYSTEM   = dispatch_pkg::UNIT_SYSTEM;
    localparam logic [UNIT_W-1:0] U_TENSOR   = dispatch_pkg::UNIT_TENSOR;
    localparam logic [UNIT_W-1:0] U_COPY     = dispatch_pkg::UNIT_COPY;

    logic u_mul, u_div, u_ldst, u_sfu, u_system, u_tensor, u_copy;
    logic [UNIT_W-1:0] unit_p;
    logic [UNIT_W-1:0] dec_unit;

    assign u_mul    = t_op_md_q && !q_f3[2];
    assign u_div    = t_op_md_q &&  q_f3[2];
    assign u_ldst   = t_load_q || t_store_q || t_shldw_q || t_shst_q;
    assign u_sfu    = t_tlookup_q || t_sfu_q;
    assign u_system = t_barrier_q || t_gbarrier_q || t_twait_q ||
                      t_cpwait_q || t_tmembase_q || t_ecall_q || t_ebreak_q;
    assign u_tensor = t_tmma_q || t_tmemz_q || t_tmemld_q;
    assign u_copy   = t_cpasync_q;

    assign unit_p = ({UNIT_W{u_mul}}    & U_MULTIPLY)
                  | ({UNIT_W{u_div}}    & U_DIVIDE)
                  | ({UNIT_W{u_ldst}}   & U_LDST)
                  | ({UNIT_W{u_sfu}}    & U_SFU)
                  | ({UNIT_W{u_system}} & U_SYSTEM)
                  | ({UNIT_W{u_tensor}} & U_TENSOR)
                  | ({UNIT_W{u_copy}}   & U_COPY);

    assign dec_unit = unit_p | ({UNIT_W{dec_invalid}} & U_SYSTEM);

    // The unit-local op (§4.5). Six forms — FENCE, SETRPC, CPSHAPE, TLOOKUP,
    // BARRIER and CPASYNC — decode to an ALL-ZERO op, so they contribute no
    // term and the OR reads their value by default. INVALID's term is kept out
    // of `op_p` for the push-mux fold, exactly as UNIT's is.
    localparam logic [1:0] CLS_ARITH   = dispatch_pkg::ALU_CLS_ARITH;
    localparam logic [1:0] CLS_BRANCH  = dispatch_pkg::ALU_CLS_BRANCH;
    localparam logic [1:0] CLS_JUMP    = dispatch_pkg::ALU_CLS_JUMP;
    localparam logic [1:0] CLS_SPECIAL = dispatch_pkg::ALU_CLS_SPECIAL;

    localparam logic [OP_W-1:0] OP_LUI_C  = {CLS_ARITH, 1'b0, 2'd0, 1'b1,
                                             dispatch_pkg::ALU_FN_LUI};
    localparam logic [OP_W-1:0] OP_AUI_C  = {CLS_ARITH, 1'b0, 2'd0, 1'b1,
                                             dispatch_pkg::ALU_FN_AUIPC};
    localparam logic [OP_W-1:0] OP_JAL_C  = {CLS_JUMP, 1'b1, 2'd0, 1'b0, 4'd0};
    localparam logic [OP_W-1:0] OP_JALR_C = {CLS_JUMP, 1'b0, 2'd0, 1'b1, 4'd0};
    localparam logic [OP_W-1:0] OP_ECAL_C = {7'd0, dispatch_pkg::SYS_OP_ECALL};
    localparam logic [OP_W-1:0] OP_EBRK_C = {7'd0, dispatch_pkg::SYS_OP_EBREAK};
    localparam logic [OP_W-1:0] OP_TMRD_C = {CLS_SPECIAL, 1'b0,
                                             dispatch_pkg::ALU_SP_TMEMRD, 4'd0};
    localparam logic [OP_W-1:0] OP_JOIN_C = {CLS_SPECIAL, 1'b0,
                                             dispatch_pkg::ALU_SP_JOIN, 4'd0};
    localparam logic [OP_W-1:0] OP_TMZ_C  = {7'd0, 1'b0,
                                             dispatch_pkg::TN_OP_TMEMZ};
    localparam logic [OP_W-1:0] OP_TMLD_C = {7'd0, 1'b0,
                                             dispatch_pkg::TN_OP_TMEMLD};
    localparam logic [OP_W-1:0] OP_TWT_C  = {7'd0, dispatch_pkg::SYS_OP_TWAIT};
    localparam logic [OP_W-1:0] OP_CPW_C  = {7'd0, dispatch_pkg::SYS_OP_CPWAIT};
    localparam logic [OP_W-1:0] OP_TMB_C  = {7'd0,
                                             dispatch_pkg::SYS_OP_TMEMBASE};
    localparam logic [OP_W-1:0] OP_INV_C  = {7'd0,
                                             dispatch_pkg::SYS_OP_INVALID};
    localparam logic [OP_W-1:0] OP_GBAR_C = {7'd0,
                                             dispatch_pkg::SYS_OP_GBARRIER};

    logic [OP_W-1:0] op_arith_v, op_muldiv, op_branch_v;
    logic [OP_W-1:0] op_load_v, op_store_v, op_csr_v, op_tmma_v, op_sfu_v;
    logic [OP_W-1:0] op_shldw_v, op_shst_v;
    logic [OP_W-1:0] op_p;
    logic [OP_W-1:0] dec_op;
    logic            sel_opimm;
    logic            sel_arith;

    assign sel_opimm = t_opimm_i_q || t_opimm_sh_q;
    assign sel_arith = t_op_alu_q || sel_opimm;

    // op[4] = 0: the second source is rs2; op[4] = 1: the immediate (§4.5).
    // The R and I arithmetic arms share one masked term, because the only bit
    // that separates them IS op[4] and `sel_opimm` is exactly that bit under
    // `sel_arith` — which keeps the arithmetic function one level off the rank
    // instead of two.
    assign op_arith_v  = {CLS_ARITH, 1'b0, 2'd0, sel_opimm, alu_fn};
    // funct3[2] splits the products from the divisions at the unit select, and
    // funct3[1:0] IS each unit's variant field (§4.5).
    assign op_muldiv   = {8'd0, q_f3[1:0]};
    assign op_branch_v = {CLS_BRANCH, dq_word_q[31], q_f3, 4'd0};
    // op[2:0] is funct3 verbatim: size, then the unsigned-load bit. The
    // scratchpad pair reuses the same wires with op[4] set; their own funct3
    // of 0x2 lands on word/unsigned-0 (§4.5).
    assign op_load_v   = {5'd0, 1'b0, 1'b0, q_f3};
    assign op_store_v  = {5'd0, 1'b0, 1'b1, q_f3};
    assign op_shldw_v  = {5'd0, 1'b1, 1'b0, q_f3};
    assign op_shst_v   = {5'd0, 1'b1, 1'b1, q_f3};
    // Every identity CSR reads a CONSTANT vector, so the op takes a writeback
    // slot and no GPRF source; the id is the address's low three bits (§4.5).
    assign op_csr_v    = {CLS_SPECIAL, 1'b0, dispatch_pkg::ALU_SP_CSR, 1'b0,
                          dq_word_q[22:20]};
    assign op_tmma_v   = {7'd0, (q_f3 == F3_TMMA_HI),
                          dispatch_pkg::TN_OP_TMMA};
    assign op_sfu_v    = {5'd0, dq_word_q[23:20], dispatch_pkg::SFU_V_SFU};

    assign op_p = ({OP_W{sel_arith}}    & op_arith_v)
                | ({OP_W{t_op_md_q}}    & op_muldiv)
                | ({OP_W{t_lui_q}}      & OP_LUI_C)
                | ({OP_W{t_auipc_q}}    & OP_AUI_C)
                | ({OP_W{t_jal_q}}      & OP_JAL_C)
                | ({OP_W{t_jalr_q}}     & OP_JALR_C)
                | ({OP_W{t_branch_q}}   & op_branch_v)
                | ({OP_W{t_load_q}}     & op_load_v)
                | ({OP_W{t_store_q}}    & op_store_v)
                | ({OP_W{t_shldw_q}}    & op_shldw_v)
                | ({OP_W{t_shst_q}}     & op_shst_v)
                | ({OP_W{t_ecall_q}}    & OP_ECAL_C)
                | ({OP_W{t_ebreak_q}}   & OP_EBRK_C)
                | ({OP_W{t_csr_q}}      & op_csr_v)
                | ({OP_W{t_tmma_q}}     & op_tmma_v)
                | ({OP_W{t_tmemrd_q}}   & OP_TMRD_C)
                | ({OP_W{t_tmemz_q}}    & OP_TMZ_C)
                | ({OP_W{t_tmemld_q}}   & OP_TMLD_C)
                | ({OP_W{t_twait_q}}    & OP_TWT_C)
                | ({OP_W{t_cpwait_q}}   & OP_CPW_C)
                | ({OP_W{t_tmembase_q}} & OP_TMB_C)
                | ({OP_W{t_join_q}}     & OP_JOIN_C)
                | ({OP_W{t_sfu_q}}      & op_sfu_v)
                | ({OP_W{t_gbarrier_q}} & OP_GBAR_C);

    assign dec_op = op_p | ({OP_W{dec_invalid}} & OP_INV_C);

    // The source registers. `rs1`/`rs2` are x0 unless a form opts in, which is
    // what stops LUI, AUIPC, JAL, the issue-consumed control ops and every
    // illegal word from manufacturing a scoreboard dependency (header). TMMA
    // opts `rd_f` in as its second source — the §4.4 field mux is decode-side.
    logic use_rs1, use_rs2, use_rd_as_rs2;
    logic [DEST_W-1:0] dec_rs1, dec_rs2;

    assign use_rs1 = t_op_alu_q || t_op_md_q || t_opimm_i_q || t_opimm_sh_q ||
                     t_jalr_q || t_branch_q || t_load_q || t_store_q ||
                     t_tlookup_q || t_sfu_q || t_tmma_q || t_shldw_q ||
                     t_tmemld_q || t_cpasync_q || t_cpshape_q || t_shst_q;
    assign use_rs2 = t_op_alu_q || t_op_md_q || t_branch_q || t_store_q ||
                     t_cpasync_q || t_cpshape_q || t_shst_q;
    assign use_rd_as_rs2 = t_tmma_q;

    assign dec_rs1 = {DEST_W{use_rs1}} & rs1_f;
    assign dec_rs2 = ({DEST_W{use_rs2}}       & rs2_f)
                   | ({DEST_W{use_rd_as_rs2}} & rd_f);

    logic dec_has_rd;

    assign dec_has_rd = t_op_alu_q || t_op_md_q || t_opimm_i_q ||
                        t_opimm_sh_q || t_lui_q || t_auipc_q || t_jal_q ||
                        t_jalr_q || t_load_q || t_csr_q || t_tmemrd_q ||
                        t_tlookup_q || t_sfu_q || t_shldw_q;

    // The immediate. The seven §2.1 forms are selected by one-hot masks and
    // ORed. The AND-OR is far narrower than it reads: the forms share
    // instruction bits densely — every low-half source is `dq_word_q[24:20]`
    // or `dq_word_q[11:7]`, and the whole upper half of five of the seven is
    // the sign bit — so no output bit has more than three distinct sources.
    logic sel_i, sel_s, sel_b, sel_u, sel_j, sel_z, sel_sh;
    logic [31:0] dec_imm;

    assign sel_i  = t_opimm_i_q || t_jalr_q || t_load_q || t_shldw_q ||
                    t_tlookup_q;
    assign sel_s  = t_store_q || t_shst_q;
    assign sel_b  = t_branch_q || t_setrpc_q;
    assign sel_u  = t_lui_q || t_auipc_q;
    assign sel_j  = t_jal_q;
    assign sel_sh = t_opimm_sh_q;
    // The zero-extended imm12 riders: custom-0's tensor rows and TWAIT
    // threshold, the SFU function-id word, and custom-2's TMEMBASE base,
    // TMEMLD row and CPWAIT threshold. Written against the TERMS rather than
    // the opcode/funct3 groups because the terms are what the rank holds; the
    // two are the same set, since custom-0's f3 <= 4 rows and custom-2's f3 in
    // {1, 3, 6} rows are unconditionally legal and so are exactly their terms.
    assign sel_z  = t_tmma_q || t_tmemrd_q || t_tmemz_q || t_twait_q ||
                    t_sfu_q || t_tmembase_q || t_tmemld_q || t_cpwait_q;

    assign dec_imm = ({32{sel_i}}  & imm_i)
                   | ({32{sel_s}}  & imm_s)
                   | ({32{sel_b}}  & imm_b)
                   | ({32{sel_u}}  & imm_u)
                   | ({32{sel_j}}  & imm_j)
                   | ({32{sel_z}}  & imm_z)
                   | ({32{sel_sh}} & imm_shamt);

    // Decode's own §4.2 static prediction: a backward branch (a negative
    // B-immediate, whose sign IS the instruction's sign bit) is predicted
    // taken, JAL always, JALR never. The predicted TARGET is always pc + imm,
    // so this one bit reconstructs the whole prediction at resolve.
    logic dec_predicted_taken;

    assign dec_predicted_taken = (t_branch_q && dq_word_q[31]) || t_jal_q;

    // ---- the decoded entry -------------------------------------------------
    // The complete value, `dec_invalid` folded in. Its consumer is the pending
    // slot's flop input; the push face rebuilds the four INVALID-dependent
    // bits inside its own mux instead (header).
    // `rd` carries the encoded field on every form, illegal words included,
    // qualified downstream by `has_rd` (§4.7).
    issue_pkg::ib_entry_t dec_entry;

    always_comb begin
        dec_entry.pc               = dq_pc_q;
        dec_entry.unit             = dec_unit;
        dec_entry.op               = dec_op;
        dec_entry.has_rd           = dec_has_rd;
        dec_entry.rd               = rd_f;
        dec_entry.rs1              = dec_rs1;
        dec_entry.rs2              = dec_rs2;
        dec_entry.imm              = dec_imm;
        dec_entry.predicted_taken  = dec_predicted_taken;
        dec_entry.is_barrier       = t_barrier_q;
        dec_entry.is_gbarrier      = t_gbarrier_q;
        dec_entry.is_twait         = t_twait_q;
        dec_entry.is_cpwait        = t_cpwait_q;
        dec_entry.is_tmembase      = t_tmembase_q;
        dec_entry.is_ebreak        = t_ebreak_q;
        dec_entry.is_invalid       = dec_invalid;
        dec_entry.is_ecall         = t_ecall_q;
        // JOIN pops the divergence stack and may redirect on JOIN_SWITCH, so
        // it enters the branch shadow; SETRPC only arms the pending
        // reconvergence PC and never redirects, so it does not (§2.6, §4.2).
        dec_entry.shadow_setting   = t_branch_q || t_jal_q || t_jalr_q ||
                                     t_join_q;
        dec_entry.is_tensor_writer = t_tmma_q || t_tmemz_q || t_tmemld_q;
        dec_entry.is_cpasync       = t_cpasync_q;
        dec_entry.is_cpshape       = t_cpshape_q;
        dec_entry.is_setrpc        = t_setrpc_q;
        dec_entry.is_tmemrd        = t_tmemrd_q;
        dec_entry.is_load          = t_load_q || t_shldw_q;
        dec_entry.is_store         = t_store_q || t_shst_q;
        dec_entry.is_shared        = t_shldw_q || t_shst_q;
    end

    // ---- the push face -----------------------------------------------------
    // The push candidate is chosen ONCE, off registered state: `pend_valid_q`
    // decides whether this cycle pushes the pending entry or the freshly
    // decoded one, and it is a flop output, so the 110-bit payload mux and the
    // target-warp mux both stand clear of everything the cycle computes. (The
    // choice is exhaustive because the two are mutually exclusive by
    // construction: the rank is frozen while the slot is occupied, so a fresh
    // entry is only ever pushed with the slot empty. When a redirect drops
    // both nothing pushes at all, and the payload the mux presents that cycle
    // is unread.)
    //
    // The two INVALID-dependent field groups are rebuilt inside the mux rather
    // than read off `dec_entry`, which is the fold the header describes: one
    // adaptive LUT per bit, taking `pend_valid_q`, the pending bit, the masked
    // OR's partial and `dec_invalid`.
    always_comb begin
        push_entry      = pend_valid_q ? pend_entry_q : dec_entry;
        push_entry.unit = pend_valid_q
                        ? pend_entry_q.unit
                        : (unit_p | ({UNIT_W{dec_invalid}} & U_SYSTEM));
        push_entry.op   = pend_valid_q
                        ? pend_entry_q.op
                        : (op_p | ({OP_W{dec_invalid}} & OP_INV_C));
    end

    // =====================================================================
    // THE §8 PENDING BITS OF THE STAGED ENTRIES (header)
    // =====================================================================
    // The two faces' x0 discards, mirroring `scoreboard`'s own arm rules (§7)
    // pin for pin: a set or a clear naming register 0 is a no-op there, so it
    // must be a no-op here or a field reading x0 would false-block.
    logic set_arm;
    logic clr_arm;
    assign set_arm = set_prev_valid_q && (set_prev_reg_q != {DEST_W{1'b0}});
    assign clr_arm = cmt_valid_q      && (cmt_dest_q     != {DEST_W{1'b0}});

    // Warp qualification, one compare per stage per port.
    logic set_w_dq, clr_w_dq, set_w_pd, clr_w_pd;
    assign set_w_dq = set_arm && (set_prev_warp_q == dq_warp_q);
    assign clr_w_dq = clr_arm && (cmt_warp_q      == dq_warp_q);
    assign set_w_pd = set_arm && (set_prev_warp_q == pend_warp_q);
    assign clr_w_pd = clr_arm && (cmt_warp_q      == pend_warp_q);

    // The rank's three RAW fields against both ports.
    logic [PEND_W-1:0] dq_setm, dq_clrm;
    assign dq_setm[P_RS1] = set_w_dq && (set_prev_reg_q == rs1_f);
    assign dq_setm[P_RS2] = set_w_dq && (set_prev_reg_q == rs2_f);
    assign dq_setm[P_RD]  = set_w_dq && (set_prev_reg_q == rd_f);
    assign dq_clrm[P_RS1] = clr_w_dq && (cmt_dest_q     == rs1_f);
    assign dq_clrm[P_RS2] = clr_w_dq && (cmt_dest_q     == rs2_f);
    assign dq_clrm[P_RD]  = clr_w_dq && (cmt_dest_q     == rd_f);

    // The bit each RAW field carries THIS cycle: the pre-read on the rank's
    // first cycle, the maintained flop on every later one. `dq_fresh_q` is a
    // plain flop of `fd_take`, so it is exactly "loaded at the last edge".
    logic [PEND_W-1:0] dq_pb_eff;
    assign dq_pb_eff[P_RS1] = dq_fresh_q ? pre_rs1_h_q[dq_word_q[19]]
                                         : dq_pb_q[P_RS1];
    assign dq_pb_eff[P_RS2] = dq_fresh_q ? pre_rs2_h_q[dq_word_q[24]]
                                         : dq_pb_q[P_RS2];
    assign dq_pb_eff[P_RD]  = dq_fresh_q ? pre_rd_h_q[dq_word_q[11]]
                                         : dq_pb_q[P_RD];

    // The RAW-field maintenance, `upd(t) = (V(t-1) | set(t-1)) & ~clr(t)`.
    logic [PEND_W-1:0] dq_pb_upd;
    assign dq_pb_upd[P_RS1] = (dq_pb_eff[P_RS1] || dq_setm[P_RS1]) &&
                              !dq_clrm[P_RS1];
    assign dq_pb_upd[P_RS2] = (dq_pb_eff[P_RS2] || dq_setm[P_RS2]) &&
                              !dq_clrm[P_RS2];
    assign dq_pb_upd[P_RD]  = (dq_pb_eff[P_RD]  || dq_setm[P_RD])  &&
                              !dq_clrm[P_RD];

    // The rank's bits AS THE ENTRY SEES THEM: the §4.5 field rules applied to
    // the READ. `rs1` reads x0 unless `use_rs1`; the rs2 slot takes the rd
    // read for TMMA (§4.4) and reads x0 for every form that opts into
    // neither. The masks ride INSIDE each port match rather than outside the
    // whole expression, so the selected update stays one adaptive LUT deep
    // over the matches. `use_rs2` and `use_rd_as_rs2` are disjoint by
    // construction — TMMA is absent from `use_rs2` — so at most one arm of
    // the rs2 slot is live.
    logic              dq_sb_rs2;
    logic [PEND_W-1:0] dq_push_pend;

    assign dq_sb_rs2 = (use_rs2 && dq_pb_eff[P_RS2]) ||
                       (use_rd_as_rs2 && dq_pb_eff[P_RD]);

    assign dq_push_pend[P_RS1] = use_rs1 &&
                                 (dq_pb_eff[P_RS1] || dq_setm[P_RS1]) &&
                                 !dq_clrm[P_RS1];
    assign dq_push_pend[P_RS2] = (dq_sb_rs2
                                  || (dq_setm[P_RS2] && use_rs2)
                                  || (dq_setm[P_RD]  && use_rd_as_rs2))
                                 && !(dq_clrm[P_RS2] && use_rs2)
                                 && !(dq_clrm[P_RD]  && use_rd_as_rs2);
    assign dq_push_pend[P_RD]  = dq_pb_upd[P_RD];

    // The pending slot's three bits, against its DECODED field ids. A slot
    // field that decoded to x0 holds a zero bit and names register 0, which
    // both port arms discard — so the pair stays zero for as long as the entry
    // sits here, exactly as the plane's own register 0 does.
    logic [PEND_W-1:0] pend_setm, pend_clrm, pend_push_pend;
    assign pend_setm[P_RS1] = set_w_pd && (set_prev_reg_q == pend_rs1_q);
    assign pend_setm[P_RS2] = set_w_pd && (set_prev_reg_q == pend_rs2_q);
    assign pend_setm[P_RD]  = set_w_pd && (set_prev_reg_q == pend_rd_q);
    assign pend_clrm[P_RS1] = clr_w_pd && (cmt_dest_q     == pend_rs1_q);
    assign pend_clrm[P_RS2] = clr_w_pd && (cmt_dest_q     == pend_rs2_q);
    assign pend_clrm[P_RD]  = clr_w_pd && (cmt_dest_q     == pend_rd_q);

    assign pend_push_pend[P_RS1] = (pend_pb_q[P_RS1] || pend_setm[P_RS1]) &&
                                   !pend_clrm[P_RS1];
    assign pend_push_pend[P_RS2] = (pend_pb_q[P_RS2] || pend_setm[P_RS2]) &&
                                   !pend_clrm[P_RS2];
    assign pend_push_pend[P_RD]  = (pend_pb_q[P_RD]  || pend_setm[P_RD])  &&
                                   !pend_clrm[P_RD];

    assign push_pend_bits = pend_valid_q ? pend_push_pend : dq_push_pend;

    // =====================================================================
    // STATE
    // =====================================================================
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            dq_valid_q   <= 1'b0;
            dq_fresh_q   <= 1'b0;
            pend_valid_q <= 1'b0;
        end else begin
            dq_valid_q   <= dq_valid_d;
            dq_fresh_q   <= fd_take;
            pend_valid_q <= pend_valid_d;
        end
    end

    // The two exported one-hots. RESET rather than no-reset, because their
    // ZERO is the encoding of an empty slot and a consumer reads it with no
    // valid companion (header). Each bit is one adaptive LUT of five inputs,
    // and the pair tracks `dq_valid_q` / `pend_valid_q` term for term — the
    // header states that invariant and its proof.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            dq_oh_q   <= {NUM_WARPS{1'b0}};
            pend_oh_q <= {NUM_WARPS{1'b0}};
        end else begin
            for (int unsigned w = 0; w < NUM_WARPS; w++) begin
                dq_oh_q[w]   <= fd_take
                              ? fd_oh_q[w]
                              : (busy_q & dq_oh_q[w] & ~rdr_oh_q[w]);
                pend_oh_q[w] <= pend_load
                              ? dq_oh_q[w]
                              : (pend_oh_q[w] & ~rdr_oh_q[w] & full_q[w]);
            end
        end
    end

    // no-reset: the rank's payload is consumed only while dq_valid_q (reset)
    // is set, and its §8 pre-read only while dq_fresh_q (reset) is set too.
    always_ff @(posedge clk) begin
        if (fd_take) begin
            dq_word_q    <= fd_instr_q[31:7];
            dq_pc_q      <= fd_pc_q;
            dq_warp_q    <= fd_warp_q;
            t_op_alu_q   <= t_op_alu;
            t_op_md_q    <= t_op_md;
            t_opimm_i_q  <= t_opimm_i;
            t_opimm_sh_q <= t_opimm_sh;
            t_lui_q      <= t_lui;
            t_auipc_q    <= t_auipc;
            t_jal_q      <= t_jal;
            t_jalr_q     <= t_jalr;
            t_branch_q   <= t_branch;
            t_load_q     <= t_load;
            t_store_q    <= t_store;
            t_fence_q    <= t_fence;
            t_ecall_q    <= t_ecall;
            t_ebreak_q   <= t_ebreak;
            t_csr_q      <= t_csr;
            t_tmma_q     <= t_tmma;
            t_tmemrd_q   <= t_tmemrd;
            t_tmemz_q    <= t_tmemz;
            t_twait_q    <= t_twait;
            t_setrpc_q   <= t_setrpc;
            t_join_q     <= t_join;
            t_tlookup_q  <= t_tlookup;
            t_sfu_q      <= t_sfu;
            t_barrier_q  <= t_barrier;
            t_tmembase_q <= t_tmembase;
            t_shldw_q    <= t_shldw;
            t_tmemld_q   <= t_tmemld;
            t_cpasync_q  <= t_cpasync;
            t_cpshape_q  <= t_cpshape;
            t_cpwait_q   <= t_cpwait;
            t_shst_q     <= t_shst;
            t_gbarrier_q <= t_gbarrier;
        end
    end

    // The rank's §8 bits move only on cycles the rank is FROZEN: on every
    // other cycle its entry drains and the flop is re-loaded from the
    // pre-read. `busy_q` is exactly the freeze (header state table).
    always_ff @(posedge clk) begin
        if (busy_q) begin
            dq_pb_q <= dq_pb_upd;
        end
    end

    // no-reset: pend_entry_q / pend_warp_q / the §8 group are consumed only
    // while pend_valid_q (reset) is set — the push mux and the §8 warp
    // compares are both qualified by it. (`pend_oh_q` is NOT in this group:
    // it carries its own emptiness as a zero and is reset above.)
    // The slot takes a FRESH entry the buffer refused and holds what it has
    // whenever the buffer refuses that; a held entry is never rewritten with
    // itself, so the decoded entry reaches the slot directly rather than
    // through the push mux. Its §8 bits are the SELECTED, updated triple the
    // rank would have pushed, which is the value the slot's own contract owes
    // for the following cycle.
    always_ff @(posedge clk) begin
        if (pend_load) begin
            pend_entry_q <= dec_entry;
            pend_warp_q  <= dq_warp_q;
            pend_pb_q    <= dq_push_pend;
            pend_rs1_q   <= dec_rs1;
            pend_rs2_q   <= dec_rs2;
            pend_rd_q    <= rd_f;
        end else if (pend_valid_q) begin
            pend_pb_q    <= pend_push_pend;
        end
    end

endmodule
