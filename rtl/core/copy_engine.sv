// copy_engine — the asynchronous global->SMEM copy engine (the COPY unit,
// spec §2.7, §4.6.2). One command FIFO of CPASYNC descriptors drives a row
// walker that reads whole cache lines over the SHARED external-memory
// transport as an id-range client (spec §5.3.4), buffers them, and lands each
// completed row in the scratchpad through the write-network client edge under
// a port grant it wins by absolute priority (spec §5.7).
//
// Sim mirror: `CopyEngine` (sim timing/copy_engine.{h,cpp}) —
// timing_discipline.md rows 7 (the descriptor accept), 16 (the top-of-evaluate
// freeze), 24 (the transport client), 25 (the scratchpad write-port grant and
// the scheduler occupancy gate) and 26 (the completion decrement). The unit is
// OFF-ARBITER: it presents nothing at the writeback arbiter and writes no GPRF.
//
// The engine deliberately holds no line-residency check: a descriptor whose
// consecutive rows fall in the same source line re-fetches that line once per
// row (spec §4.6.2). That is a reproduced performance PROPERTY, not a defect.
//
// ---------------------------------------------------------------------
// THE INTERNAL CADENCE, PER CYCLE
//
//   (a) RESPONSE DRAIN. At most one copy-range response-metadata head is
//       popped and the owning row's outstanding-line count decremented.
//   (b) GRANT + ONE GROUP. The grant is requested when the front row is fully
//       landed, held across back-to-back ready rows, released when none is
//       ready; exactly one conflict-free bank-row group is presented per
//       port-owned cycle.
//   (c) ROW WALKER. At most one covering line read is staged, only on a cycle
//       the cache leaves the shared read slot free and a line buffer is free.
//
// The order is the sim's evaluate order and is what makes a response landing
// this cycle visible to this cycle's readiness decision.
//
// ---------------------------------------------------------------------
// THE FREEZE (spec §4.6.2, row 16) — AND ITS ONE CARVE-OUT
//
// `stall` is REGISTERED backward: the writeback arbiter's registered stall,
// computed from the previous cycle's port collision and consumed here as a
// level that is high on the frozen cycle itself (spec §4.7).
//
// It is applied at the TOP of the unit: the literal `wr_en && !stall`
// AND-gate on the FIFO push, the response pop, the read-request staging, the
// grant and the presentation alike — and with the presentation, the completion
// EVENT it carries, so no descriptor ever completes on a frozen cycle. (The
// completion's one-cycle DELIVERY register is un-gated, for the reason its port
// comment gives: its consumer commits un-gated.) The engine is the one unit
// that touches UNGATED shared state (the transport's response queue and its
// read-request slot), so a staged action on a frozen cycle would apply while
// the matching bookkeeping was discarded.
//
// THE CARVE-OUT IS THE FILL BEAT. `fill_beat_valid_q` is a single-cycle,
// guaranteed-accept presentation with no backward wire (`lsu_mem_if`'s
// contract): a frozen cycle that refused a beat would LOSE line data with no
// diagnostic. Beat capture is therefore exempt, and it is safe to be: the
// write's address and lane enables are pure functions of the beat's own id and
// index, it touches no frozen state, and the slot it writes is by construction
// not the slot the (frozen) formatter is reading.
//
// ---------------------------------------------------------------------
// STORAGE — THE LINE-BUFFER FILE
//
// COPY_MAX_INFLIGHT line buffers of LINE_BYTES, organized as BANKS per-word
// LANES of `prim_ram_sdp`, one wrapper per lane, DEPTH = 2 * COPY_MAX_INFLIGHT.
// An ENTRY is a HALF LINE — BANKS consecutive words — addressed
// {slot[SLOT_W-1:0], half}. Line word w lives at lane (w & (BANKS-1)) of
// entry half (w >> $clog2(BANKS)).
//
//   WRITE. A transport beat carries AVL_DATA_W / WORD_W = BANKS/2 words, so
//   beat b writes half b[1] and, within it, lanes 0..BANKS/2-1 on an EVEN beat
//   and the upper half on an ODD one — plain word writes, no byte enables.
//   Lane l takes beat word l & (BANKS/2 - 1).
//
//   READ. One entry read presents BANKS words = one whole bank-row group in a
//   single cycle, which is what sustains §5.7's one-group-per-port-owned-cycle
//   contract. `prim_ram_sdp` at OUTPUT_REG = 0 is a 1-cycle read and the
//   formatter's pipeline accounts for it.
//
// NO CROSS-PORT READ-DURING-WRITE, BY CONSTRUCTION — AND THE ONE CYCLE THAT
// BUYS IT. A slot is group-read only after the whole front ROW has landed, and
// a slot is not freed for reallocation until that row's last group is
// presented, so no LATER row can be filling an entry the formatter is walking.
// The formatter's read-ahead is additionally CLAMPED to the front row's own
// half-lines, so it cannot wander into a slot a later row is filling.
//
// THAT LEAVES EXACTLY ONE COLLISION, AND IT IS WITH THE ROW'S OWN LAST BEAT.
// "Has landed" is decided by the RESPONSE METADATA POP, and `lsu_mem_if`
// presents the metadata head and the read's LAST BEAT ON THE SAME CYCLE: the
// transport pushes metadata into its show-ahead `fifo_reg` on the cycle the
// wrapper presents the last beat, and forwards the beat to clients through one
// register on the same edge, so both stand at T+1. A formatter that primed off
// the pop would therefore issue its first entry read on the very cycle the last
// beat is being captured, and if that read names the entry the beat writes —
// which happens exactly when the row is covered by ONE line and starts in that
// line's UPPER half — `prim_ram_sdp`'s same-address read-during-write returns
// the PRE-WRITE entry and half the row is silently zero.
//
// So the formatter primes off the COMMITTED `row_ready`, one cycle behind the
// pop: the beat's write commits at the edge that makes `row_ready` true, and
// the first read is issued the cycle after that. The margin is one cycle and it
// is bought deliberately (divergence D6). The neighbour contract this now rests
// on is only "metadata is never pushed BEFORE the read's last beat" — a
// transport that pushed on acceptance, say, would still break this file
// silently, so that ordering remains an SVA obligation on that boundary at
// settle rather than a comment.
//
// ---------------------------------------------------------------------
// THE SOURCE EXTRACTION — ONE LOOKAHEAD ENTRY AND A WORD SELECT
//
// Group g of a row covers the row's source words [16g, 16g+16). The row starts
// at word offset `rot = (G + r*S)/4 mod BANKS` inside an entry, so a group's
// BANKS words straddle TWO consecutive entries whenever rot != 0. Entries are
// therefore read ONE PER CYCLE in ascending order with the previous one held
// (`hold_q`), and the group's k-th word stands `rot + k` words into the pair
// {this entry, held entry} — `rot` is a per-ROW constant, because 16g never
// touches the low four bits of the word index. Consecutive groups need
// consecutive entries, so the steady state is one entry read and one group
// presentation per cycle.
//
// ROW ENTRY, AND THE WHOLE OF THE ROW-TO-ROW CONTRACT. The formatter loads on
// the first cycle it is IDLE and the front row is COMMITTED-ready. `fmt_active`
// clears the cycle after a row's last group is presented, and `row_ready`
// commits the cycle after the pop that completed a row, so the load is never
// earlier than one cycle after EITHER event. Two priming entry reads follow.
// That yields exactly two cases, and only one of them pays for the margin:
//
//   BACK-TO-BACK READY ROWS INSIDE ONE GRANT WINDOW — the next row has already
//   landed when the current one's last group is presented at Q. Load at Q+1,
//   first group at Q+3: a TWO-CYCLE BUBBLE (divergence D3), and the
//   read-during-write margin costs NOTHING here, because `fmt_active` held the
//   load to Q+1 regardless.
//
//   COLD ACQUIRE, AND ANY ROW THAT BECOMES READY AFTER THE PREVIOUS ONE RETIRED
//   — the grant has been released, and the pop that completes the row is at P.
//   Load at P+1, first group at P+3, where it stood at P+2 before the margin:
//   ONE CYCLE, which is the whole of divergence D6's cost. The grant's own
//   acquire latency (acquire at P+1, owned at P+2) hides inside the priming.
//
// ---------------------------------------------------------------------
// THE WRITE FORM (spec §5.7, the ENG_WRITE_CLIENT edge)
//
// The engine drives the write network's CONTROLS AT IDENTITY
// (`eng_cl_mode = eng_cl_value = 0`) and does all permutation itself, by
// PLACING each word in the source slot equal to its DESTINATION BANK. Natural
// source order is not in the network's XOR/force family for most groups, so
// placement is mandatory rather than an optimization — and it costs nothing
// extra, because the source select above already exists.
//
// Per record: `slot` = dest bank = word address bits [3:0]; `row` = word
// address bits [12:4]; `valid` is CLEARED for a destination outside the
// scratchpad. THE OOB CLEAR IS LOAD-BEARING: the record's row field is
// BANK_ROW_W bits, so an undropped out-of-range record would truncate SILENTLY
// and alias into a live row — spec §5.7's clamp-tolerant drop is what forbids
// that. An invalid record is driven ALL-ZERO (row and data included) so the two
// `--x-assign` modes cannot disagree, and a group with only some of its words
// valid is legal and common (a LINEAR group spans up to 2 destination rows, a
// TILE group up to 4; the minimum valid count is 1 LINEAR / 4 TILE).
//
// ADDRESSES ARE COMPUTED IN WORDS, and every step is a shift or an incremental
// add — THERE IS NO MULTIPLIER ANYWHERE IN THIS UNIT (0 DSP is a hard design
// rule for it). The row base steps by S per row; LINEAR's destination steps by
// L per row and 16 words per group; TILE's steps by 4 words per row, by L*4
// words every 16 rows (the group band) and by 256 words per group, with §2.2's
// self-keyed swizzle applied as the word-address XOR `dw ^= (dw >> 4) & 0x1C`
// — the byte-address form `d ^= (d >> 4) & 0x70` divided through by four.
//
// ---------------------------------------------------------------------
// THE FORMATTER'S THREE CYCLES — COMPUTE, PLACE, PRESENT
//
// A record's {destination bank, row, valid} depends only on the descriptor and
// the (row, group) indices — NEVER on line data. All of it is therefore lifted
// OUT of the presentation cycle into a two-rank pipeline running ahead of it,
// so the presentation carries nothing but the line data's own path. The
// pipeline accepts ONE GROUP PER CYCLE, which is what the mid-window cadence
// needs: `present` is asserted every cycle there, so a group must enter the
// pipeline every cycle. Depth buys latency, never throughput.
//
//   RANK 1 — COMPUTE (two cycles before the group presents). `fmt_dstw_q` /
//   `fmt_words_q` describe the group ENTERING the pipeline; they lead the
//   PRESENTED group by two and advance on `fmt_pipe`. From them each of the
//   group's BANKS source words gets its BANK_ROW_W row and its destination bank
//   AS A VALID-ANDED ONE-HOT — `st_row_q` / `st_oh_q` — plus `st_last_q`, the
//   group's end-of-row bit.
//
//   RANK 2 — PLACE (the cycle before). "Which word lands at position p" is the
//   TRANSPOSE of `st_oh_q`, so placement is a BANKS:1 one-hot select and not a
//   search: the BANKS x BANKS destination-bank equality bank that a single-rank
//   stage needed does not exist. Out come `pl_valid_q` / `pl_row_q` /
//   `pl_src_q` and `pl_last_q`, which `row_pop` reads.
//
//   PRESENT. Line-buffer read bus + held entry -> ONE word select per position
//   at the REGISTERED index -> the record. The row and valid fields come
//   straight off rank 2 with no logic at all, and the whole presentation cone
//   is that single select plus the valid gate.
//
// THE LOAD CYCLE IS THE PIPELINE'S EXTRA BEAT. A row's first group must occupy
// rank 1 at the load cycle to stand PLACED in rank 2 by its first presentation
// two cycles later — but the formatter's own registers are written at the END of
// that cycle. So rank 1's source is a mux: the FRONT-ROW WALKER on the load
// cycle, the formatter's registers afterwards, with the registers being nothing
// more than that source stepped by one group. `fmt_pipe` is therefore the group
// advance PLUS the load cycle, while the lookahead hold — which has no entry on
// the read bus yet at load — stays on the advance alone.
//
// AND WHAT IS LEFT IS FAN-OUT, WHICH IS BANDED. With the depth gone, the
// rank-1 select's own load count is what remains: `fmt_load` picks between the
// two arms at every per-record input, and the fitter folds each 2:1 into that
// record's adder LUT rather than building a shared mux, so ONE net reaches
// LO_W x BANKS adder inputs. That is a routing family with almost no logic in
// it, and the fix is a replicated driver rather than another cut: LOAD_REPL
// bands, each with its own `keep`-held copy of the select and of the narrow
// per-group values it steers. See LOAD_REPL for the band arithmetic; the knob
// costs no flops and is invisible to every cycle of behaviour.
//
// THE RECURRENCES CARRY THEIR PREDICATES, NOT THEIR COUNTERS. Once the
// readiness predicate is registered, its own D-input cone becomes the thing to
// keep short, and that cone is nothing but comparisons of counters this unit
// owns: "are there rows left to start", "is the front entry's outstanding count
// zero", "is the window deeper than one", "is every line issued". Re-deriving
// each from its counter every cycle stacked a magnitude compare against the
// FIFO head, an adder and a LN_W-wide RWIN:1 mux in series. Each is instead
// carried as a FLAG BESIDE ITS COUNTER, updated on the same event by the same
// increment: `iw_first_q` / `iw_more_q` for the row counter, `rw_z0_q` /
// `rw_z1_q` per window entry, `rw_cnt_ge1/2/3_q` for the window depth, and
// `iw_un_z0_q` / `iw_un_z1_q` for the unissued count. The compares survive
// only where they feed flops.
//
// THE STEERING IS REGISTERED TOO, NOT JUST THE DATA. Splitting a datapath is
// wasted if the control that selects into it is still being derived when the
// data arrives. `row_ready` — the predicate `fmt_load` steers on — is a RWIN:1
// mux of the row window's outstanding counts at the head pointer plus a
// zero-compare, three levels standing in FRONT of rank 1 rather than beside it.
// It is therefore evaluated on the window's NEXT state and flopped (see
// Readiness), so rank 1's source select reads ONE FLOP. The same applies to the
// out-of-scratchpad verdicts: reduced from `stg_dstw` they are a 17-input OR
// sitting BEHIND the select, so each arm carries its own registered verdict and
// only a 1-bit mux survives. Both are look-aheads over committed state, not
// pipeline stages: the values and the cycles they appear on are unchanged.
//
// NOTHING IN THE FIELD PIPELINE READS THE COMMAND FIFO'S HEAD. The descriptor's
// mode and row length are snapshotted into the front-row walker at `fr_load`,
// beside the bases it already snapshots there. Read live, `hd_tile` would be an
// equality over the show-ahead head's mode field, launched from the queue's
// output bank and fanning out to every record's offset and swizzle mux — a
// queue-placed launch driving a wide cone, which the snapshot keeps off every
// staging path.
//
// THE SELECT IS ONE MUX, NOT TWO. The source rotate and the destination
// placement are both permutations of the same 16 words, and both of their
// controls are known ahead of the presentation, so they COMPOSE into a single
// index:
// position p takes word `rot + k(p)` of the entry pair, where k(p) is the
// source word whose destination bank is p. `pl_src_q` stages that composed
// index — one 31:1 word select per position instead of a 16-word rotate
// feeding a 16:1 placement.
//
// THE ARITHMETIC IS NARROW, WHICH IS THE OTHER HALF OF THE SPLIT. A
// destination word address matters only through 14 bits of significance —
// bank 4, row 9, out-of-range 1 — so the WIDE base is resolved ONCE per group
// into a LO_W-bit low field, a UP_W-bit upper and two zero tests of the bits
// above the scratchpad, and each of the 16 records then steps the low field by
// an ELABORATION CONSTANT below 2^LO_W. No record carries a full-width carry
// chain, and the §2.2 swizzle survives untouched because both its operands
// (word-address bits [4:2] and [8:6]) are inside the low field.
//
// THE OUT-OF-RANGE VERDICT IS THE ONE PLACE THE WIDE BASE STILL SHOWS. A
// record is out of range when the address bits ABOVE the scratchpad are
// non-zero, and those bits are the base's high field plus the low field's
// carry-out, so both zero tests are carried: `!pend_hi_zero` when the record
// does not carry, `!pend_hi_ones` when it does. Keeping the second is what
// preserves the full-width form's behaviour at the WRAP of the 30-bit word
// address, where an all-ones high field plus a carry lands back at zero.
//
// ---------------------------------------------------------------------
// INPUT CONTRACTS, UNGUARDED (each an SVA obligation on the driver)
//
//   - DESCRIPTORS ARE LEGAL. The issue-stage PANIC_COPY_DESC gate (spec
//     §2.7.2) has already rejected R < 1, L < 4, and every misalignment, so
//     this unit assumes R >= 1, L >= 4, and L, S, G, D word-aligned (D
//     256-B-aligned and L a multiple of 16 in TILE mode). The architecturally
//     zero low bits are not re-derived here; they are sunk.
//   - A ROW FITS THE LINE-BUFFER FILE. A row's covering line count
//     ceil((G + r*S mod LINE_BYTES + L) / LINE_BYTES) must not exceed
//     COPY_MAX_INFLIGHT, because a row is written only once it has landed
//     WHOLE and its buffers are held until it does. The worst word-aligned
//     offset is LINE_BYTES - 4, so the bound is L <= COPY_MAX_INFLIGHT *
//     LINE_BYTES - (LINE_BYTES - 4) = 1924 bytes at the shipped geometry
//     (ceil((124 + 1924) / 128) = 16 exactly). This is a DESCRIPTOR-LEGALITY
//     rule, spec §2.7.2: the issue-stage PANIC_COPY_DESC gate rejects a
//     violating descriptor over the worst row offset, so no such descriptor
//     reaches this unit and the bound is unguarded here for the same reason
//     the alignment rules are.
//   - `acc_valid_q` while `fifo_full_q` is illegal (the `fifo_ram` push
//     contract, carried up); the scheduler's copy-FIFO occupancy gate (spec
//     §4.3) is what makes it so, off `fifo_size_q` / `fifo_pushes_q`.
//   - `mem_resp_pop` is asserted only for a head this unit owns, and the
//     transport's read acceptance is unconditional, so a staged request is
//     never refused.
//
// ---------------------------------------------------------------------
// DIVERGENCES vs the timing model — ALL RESOLVED AT CONVERGENCE. The sim was
// realigned to this unit ONCE, and the architectural notes each divergence
// forced now live in the spec (§2.7.2's row-length legality rule, §4.6.2's
// line-buffer lifetime, row window and write cadence). What follows is the
// record of what moved and why, not a list of open items: this unit and
// `CopyEngine` now agree cycle for cycle, and any future difference is a bug
// in one of them.
//
//   D1  The engine yields the shared read slot on a COMBINATIONAL peek that
//       reports the cache's SAME-CYCLE staging decision, where the sim peeks
//       the pre-flop request slot. ZERO-CONTENT: the cluster taps the term the
//       cache registers into its request, so both forms carry the same
//       information on the same cycle relative to the deciding client
//       (`lsu_mem_if`'s AMBIGUITY 1, resolved). Nothing changed in the sim.
//   D2  A LINE BUFFER IS HELD UNTIL ITS ROW IS WRITTEN, not until its response
//       returns — COPY_MAX_INFLIGHT RESIDENT lines rather than
//       COPY_MAX_INFLIGHT outstanding READS, which is the physically necessary
//       reading of "each outstanding read holds one line buffer" once the
//       buffers hold real bytes. SIM REALIGNED: `CopyEngine` frees a slot at
//       the row write, and the lifetime is now spec text (§4.6.2, Line
//       buffers) together with the row-length legality rule it forces
//       (§2.7.2), which the functional model checks at issue.
//   D3  A row that follows an ALREADY-READY row inside one grant window costs
//       TWO BUBBLE CYCLES for the formatter's entry priming (last group at Q,
//       next row's first group at Q+3); the sim writes back-to-back ready rows
//       with no gap. UNCHANGED by D6 — see ROW ENTRY for why the margin is free
//       on this path. SIM REALIGNED: the bubble is the formatter's, modelled
//       as such, and spec §4.6.2's Write cadence carries it. The remedy, if a
//       workload ever needs it, is to start the next row's priming on the
//       current row's last presentation (the read port is already idle there).
//   D4  The presented records reach the bank ports WNET_LAT = 2 cycles later
//       (the write network's pipeline). The engine self-serializes by grant so
//       nothing here tracks the landing, and BOTH outward-facing "it is done"
//       signals are fired at the PRESENTATION — the sim's commit cadence:
//       `comp_valid_q` (the §8 counter decrement `CPWAIT` releases on) and
//       `busy_q` (the §6.5 drain predicate). Each therefore leads the bytes
//       actually being in the banks by WNET_LAT. RESOLVED AT CONVERGENCE AS
//       ZERO-CONTENT, both halves KEPT AT THE PRESENTATION: the sim fires the
//       same two events on the same cycle, so nothing diverges to realign.
//       Tracking the landing instead would be a spec change to what `CPWAIT`
//       and the §6.5 drain predicate mean, not a fidelity fix — and it would
//       be the wrong one: the write network cannot drop or reorder a presented
//       group, so the two cycles are transport, exactly as a store retiring
//       into a posted write is done when it is handed over.
//   D5  The row window is BOUNDED at COPY_MAX_INFLIGHT + 1 entries and the
//       walker stalls when it is full; the sim's row deque was unbounded. SIM
//       REALIGNED to the same bound (spec §4.6.2, Row window). It binds on
//       neither side: D2's lifetime keeps every live row holding a buffer, so
//       the free-slot gate stops the walker one entry sooner.
//   D6  ON THE ACQUIRE PATH ONLY, a row's first group stands one cycle later
//       than it otherwise would: the formatter primes off the COMMITTED
//       `row_ready` rather than the pop that makes it true, which is the
//       read-during-write margin the line-buffer file needs (see STORAGE), so
//       the pop at P presents at P+3 instead of P+2 and the first owned cycle
//       goes to priming. It costs NOTHING between back-to-back ready rows
//       inside one grant window (D3's two-cycle bubble is unchanged), because
//       the formatter could not have loaded any earlier there. SIM REALIGNED:
//       readiness is a registered look-ahead there too, so the acquire path
//       costs the same three cycles in both, and spec §4.6.2's Write cadence
//       states the transport contract the margin rests on. The path is
//       DRAM-bound in practice; the remedy, if a workload ever needs it, is a
//       lane-wise write-to-read bypass on the buffer file, not a shorter
//       margin.
//
// Package references are fully qualified in the port list and aliased via
// localparam in the body — no import statement survives the yosys default
// frontend (rtl_coding_standard.md § Imports).
module copy_engine #(
    // Command-FIFO depth (spec §4.6.2's copy_fifo_depth). >= 4 (`fifo_ram`).
    parameter int unsigned FIFO_DEPTH = 16,
    // Single-port banks (spec §5.7's shared_mem_dual_port = false): one owner
    // at a time, ordered streamer > engine > SIMT, so the engine may not
    // acquire while the tensor streamer holds its read grant. At the default
    // dual-port banks the two grants are independent and `strm_owned_q` is
    // not read.
    parameter bit SINGLE_PORT = 1'b0
) (
    input  logic                                       clk,
    input  logic                                       rst_n,

    // ---- writeback-stall freeze (row 16) ---------------------------------
    // Backward control in (REGISTERED backward: producer = the writeback
    // arbiter's registered stall, computed last cycle and consumed this one;
    // consumer = this unit; asserted = "this cycle is frozen"). Applied at
    // the top of the unit; see THE FREEZE above for the beat carve-out.
    input  logic                                       stall,

    // ---- descriptor accept (row 7) -----------------------------------------
    // REGISTERED forward from operand collect / dispatch — `copy_dispatch`
    // owns that boundary (TB-driven in standalone builds); this group is the
    // sim's accept(DispatchInput) shape as wires. The fields
    // are the FUNCTIONAL MODEL'S RESOLVED descriptor, snapshotted at issue
    // (spec §2.7.1): a later CPSHAPE cannot retro-apply to a queued entry.
    input  logic                                       acc_valid_q,
    input  logic [lsu_pkg::WARP_W-1:0]                 acc_warp_q,
    input  logic [31:0]                                acc_g_q,      // source base
    input  logic [31:0]                                acc_d_q,      // dest base
    input  logic [31:0]                                acc_s_q,      // row stride
    input  logic [15:0]                                acc_l_q,      // row bytes
    input  logic [11:0]                                acc_r_q,      // rows
    input  logic [3:0]                                 acc_mode_q,   // 0 LINEAR, 1 TILE

    // Occupancy out (REGISTERED forward): the scheduler's copy-FIFO gate
    // (row 25c). `fifo_pushes_q` is a free-running committed push count that
    // WRAPS; a producer computing in-flight = its own issued total minus this
    // must use modular arithmetic. Pushing while `fifo_full_q` is illegal.
    output logic                                       fifo_full_q,
    output logic [$clog2(FIFO_DEPTH+1)-1:0]            fifo_size_q,
    output logic [$clog2(FIFO_DEPTH+1):0]              fifo_pushes_q,

    // ---- external-memory transport client (row 24, spec §5.3.4) ----------
    // REGISTERED forward request. THE UNIT EXPORTS THE FULL TRANSPORT ID, not
    // a bare slot index: §5.3.4's id partition is one contract and this unit
    // owns both of its halves — it screens incoming ids against the same range
    // it emits into — so the cluster mux stays wires plus one select rather
    // than becoming a second place the id space is known. Read acceptance is
    // unconditional (no backward wire), so `mem_rd_req_valid_q` is a one-cycle
    // presentation per line read.
    output logic                                       mem_rd_req_valid_q,
    output logic [lsu_pkg::ADDR_W-1:0]                 mem_rd_req_addr_q,
    output logic [lsu_pkg::MEM_ID_W-1:0]               mem_rd_req_id_q,

    // Backward control in (COMBINATIONAL: producer = the cluster that muxes
    // the two read clients onto the shared slot, consumer = this unit;
    // asserted = the cache claims the slot = blocking). The cache takes the
    // slot whenever it wants it and this unit takes only what is left, so an
    // IDLE ENGINE PERTURBS NOTHING. The peek reports the cache's SAME-CYCLE
    // staging decision — one boundary earlier than the sim's pre-flop peek of
    // the request slot, per `lsu_mem_if`'s AMBIGUITY 1 (divergence D1).
    input  logic                                       mem_rd_slot_staged,

    // Response-metadata head in (REGISTERED forward, show-ahead) and its
    // COMBINATIONAL backward pop. Both clients read the same head; the cache
    // LEAVES a copy-range head un-popped and this unit pops exactly those, so
    // the two pops are mutually exclusive by the range check.
    input  logic                                       mem_resp_valid_q,
    input  logic [lsu_pkg::MEM_ID_W-1:0]               mem_resp_id_q,
    output logic                                       mem_resp_pop,

    // Fill BEATS in (REGISTERED forward, SINGLE PRESENTATION per beat,
    // guaranteed-accept, no backward wire — `lsu_mem_if`'s data channel). The
    // unit captures the beats whose id is in its range and ignores the rest.
    input  logic                                       fill_beat_valid_q,
    input  logic [lsu_pkg::MEM_ID_W-1:0]               fill_beat_id_q,
    input  logic [$clog2(lsu_pkg::LINE_BEATS)-1:0]     fill_beat_idx_q,
    input  logic [lsu_pkg::AVL_DATA_W-1:0]             fill_beat_data_q,

    // ---- scratchpad write edge (row 25, spec §5.7) -----------------------
    // The write-network CLIENT group `smem_unit` declares under
    // ENG_WRITE_CLIENT = 1. `eng_cl_rec` is in SOURCE-SLOT order, slot s at
    // [s*WREC_W +: WREC_W], each record {valid, row, data} as smem_pkg packs
    // it. The records leave this unit COMBINATIONALLY off its formatter flops
    // and are captured by the network's own input rank at the receiving edge,
    // so no pipeline depth is collapsed; a presented row LANDS on the bank
    // ports two cycles later (divergence D4). Driving the enable outside the
    // committed grant is illegal — `smem_unit` does not re-gate it.
    output logic                                       eng_cl_en,
    output logic [smem_pkg::BANKS*smem_pkg::WREC_W-1:0] eng_cl_rec,
    output logic [smem_pkg::BANK_SEL_W-1:0]            eng_cl_mode,
    output logic [smem_pkg::BANK_SEL_W-1:0]            eng_cl_value,

    // Grant out (REGISTERED forward: this unit owns the grant register, as the
    // REQUESTER does on both of the scratchpad's handshakes) plus its
    // COMBINATIONAL backward acquire wire, which closes the one-cycle
    // acquisition race two committed reads alone would leave open. The tie
    // resolves in the engine's favour — its absolute priority over SHST.
    output logic                                       eng_owned_q,
    output logic                                       eng_acquire,

    // REGISTERED backward in (producer = `smem_unit`): a store mid-drain on
    // the write ports. Read BEFORE acquiring, so an in-flight SHST bank-
    // conflict serialization always finishes — the engine never truncates one.
    input  logic                                       eng_wr_port_busy_q,

    // REGISTERED backward in (producer = the tensor streamer). Consulted ONLY
    // under SINGLE_PORT, where one shared port per bank makes the three
    // requesters exclusive and ordered streamer > engine > SIMT.
    // UNUSEDSIGNAL waiver: at the default dual-port banks the streamer owns
    // only the READ ports, the term folds to a constant, and the port survives
    // so one port list serves both parameter values.
    /* verilator lint_off UNUSEDSIGNAL */
    input  logic                                       strm_owned_q,
    /* verilator lint_on UNUSEDSIGNAL */

    // ---- completion (row 26) — PROVISIONAL -------------------------------
    // REGISTERED forward, a ONE-CYCLE pulse per retired descriptor, at most
    // one per cycle and strictly in FIFO ARRIVAL ORDER — spec §4.6.2's RTL
    // obligation, which `CPWAIT imm > 0` reads as "everything before my last N
    // descriptors has landed" and which has no functional-simulator symptom.
    // Fired when the descriptor's LAST scratchpad write is presented.
    //
    // THE DELIVERY REGISTER IS NOT GATED BY `stall` (spec §4.6.2, §8). Its
    // consumer is the scoreboard's outstanding-copy counter, and the
    // scoreboard sits OUTSIDE the writeback-stall freeze — it commits
    // un-gated, the same posture the writeback arbiter has. So a pulse loaded
    // on an unfrozen cycle stands on the next cycle whether or not that cycle
    // is stalled, is consumed there exactly once, and falls after it. What the
    // freeze does own is the pulse's SOURCE: `desc_done` rides the frozen
    // presentation, so no completion is ever GENERATED on a stalled cycle.
    output logic                                       comp_valid_q,
    output logic [lsu_pkg::WARP_W-1:0]                 comp_warp_q,

    // The drain predicate (spec §4.6.2 Drain / §6.5): a queued descriptor, a
    // started row, or a resident line. REGISTERED in the sense that matters —
    // a zero-logic function of this unit's committed state, stable for the
    // whole cycle.
    output logic                                       busy_q
);

    // ---- geometry, aliased once ------------------------------------------
    localparam int unsigned WARP_W     = lsu_pkg::WARP_W;             // 3
    localparam int unsigned ADDR_W     = lsu_pkg::ADDR_W;             // 32
    localparam int unsigned ID_W       = lsu_pkg::MEM_ID_W;           // 5
    localparam int unsigned NUM_MSHRS  = lsu_pkg::NUM_MSHRS;          // 4
    localparam int unsigned SLOTS      = lsu_pkg::COPY_MAX_INFLIGHT;  // 16
    localparam int unsigned LINE_BYTES = lsu_pkg::LINE_BYTES;         // 128
    localparam int unsigned BEATS      = lsu_pkg::LINE_BEATS;         // 4
    localparam int unsigned AVL_W      = lsu_pkg::AVL_DATA_W;         // 256

    localparam int unsigned BANKS      = smem_pkg::BANKS;             // 16
    localparam int unsigned WORD_W     = smem_pkg::WORD_W;            // 32
    localparam int unsigned WREC_W     = smem_pkg::WREC_W;            // 42
    localparam int unsigned SEL_W      = smem_pkg::BANK_SEL_W;        // 4
    localparam int unsigned ROW_W      = smem_pkg::BANK_ROW_W;        // 9
    localparam int unsigned SM_WORD_W  = smem_pkg::WORD_IN_W;         // 13

    // Word-address geometry. Every destination and source address in this unit
    // is a WORD index: the descriptor legality rules make all four bases and
    // both strides word-aligned, so the low two bits carry nothing.
    localparam int unsigned WADDR_W    = 30;                          // 32 - 2
    localparam int unsigned LINE_WORDS = LINE_BYTES / 4;              // 32
    localparam int unsigned LW_W       = $clog2(LINE_WORDS);          // 5
    localparam int unsigned LADR_W     = ADDR_W - $clog2(LINE_BYTES); // 25
    localparam int unsigned BEAT_WORDS = AVL_W / WORD_W;              // 8
    localparam int unsigned BEAT_W     = $clog2(BEATS);               // 2
    localparam int unsigned HALF_SEL_W = $clog2(BANKS);               // 4

    // Line-buffer file: one entry per HALF LINE.
    localparam int unsigned ENT_DEPTH  = SLOTS * 2;                   // 32
    localparam int unsigned ENT_AW     = $clog2(ENT_DEPTH);           // 5
    localparam int unsigned SLOT_W     = $clog2(SLOTS);               // 4
    localparam int unsigned SLOT_CNT_W = $clog2(SLOTS + 1);           // 5

    // Row window (divergence D5): COPY_MAX_INFLIGHT + 1 started-but-unwritten
    // rows. One more than the line budget, so the walker is bounded by the
    // buffers rather than by the window in every reachable state.
    localparam int unsigned RWIN       = SLOTS + 1;                   // 17
    localparam int unsigned RW_PTR_W   = $clog2(RWIN);                // 5
    localparam int unsigned RW_CNT_W   = $clog2(RWIN + 1);            // 5
    localparam int unsigned LN_W       = SLOT_CNT_W;                  // 5

    // Descriptor field widths (spec §2.7.1's packed shape).
    localparam int unsigned L_W        = 16;
    localparam int unsigned R_W        = 12;
    localparam int unsigned MODE_W     = 4;
    localparam int unsigned WORDS_W    = L_W - 2;                     // 14
    localparam int unsigned HALVES_W   = $clog2(2*SLOTS + 1);         // 6

    // The formatter's staging geometry. A destination word address matters
    // only through SM_WORD_W bits (bank + row) plus an out-of-range verdict, so
    // the per-record arithmetic runs on a LO_W-bit low field and a UP_W-bit
    // upper. LO_W must cover every per-record offset (TILE's largest is 195)
    // AND both operands of the §2.2 swizzle, whose XOR maps word-address bits
    // [8:6] onto [4:2].
    localparam int unsigned LO_W        = 9;
    localparam int unsigned UP_W        = SM_WORD_W - LO_W;           // 4
    localparam int unsigned TILE_OFF_HI = (((BANKS-1) >> 2) << 6) + 3; // 195

    // A source word index into {this entry, held entry}: rot + k, at most
    // 2*BANKS - 2, and the bit offset that selects it out of the pair.
    localparam int unsigned SRC_IDX_W = $clog2(2*BANKS);               // 5
    localparam int unsigned SRC_OFF_W = $clog2(2*BANKS*WORD_W);        // 10

    // Command-FIFO record, packed low to high.
    localparam int unsigned REC_WARP_LSB = 0;
    localparam int unsigned REC_G_LSB    = REC_WARP_LSB + WARP_W;     // 3
    localparam int unsigned REC_D_LSB    = REC_G_LSB + 32;            // 35
    localparam int unsigned REC_S_LSB    = REC_D_LSB + 32;            // 67
    localparam int unsigned REC_L_LSB    = REC_S_LSB + 32;            // 99
    localparam int unsigned REC_R_LSB    = REC_L_LSB + L_W;           // 115
    localparam int unsigned REC_MODE_LSB = REC_R_LSB + R_W;           // 127
    localparam int unsigned REC_W        = REC_MODE_LSB + MODE_W;     // 131

    // Constants in their port widths. Written through an intermediate
    // `int unsigned` localparam because a part-select of a constant
    // EXPRESSION is outside the frontend-intersection subset — only a plain
    // identifier may be sliced (rtl_coding_standard.md § The subset).
    localparam int unsigned RWIN_M1 = RWIN - 1;

    localparam logic [ID_W-1:0]       ID_BASE      = NUM_MSHRS[ID_W-1:0];
    localparam logic [RW_PTR_W-1:0]   RW_PTR_LAST  = RWIN_M1[RW_PTR_W-1:0];
    localparam logic [RW_CNT_W-1:0]   RW_CNT_MAX   = RWIN[RW_CNT_W-1:0];
    localparam logic [SLOT_CNT_W-1:0] SLOT_CNT_MAX = SLOTS[SLOT_CNT_W-1:0];
    localparam logic [WORDS_W-1:0]    GROUP_WORDS  = BANKS[WORDS_W-1:0];

    // Static assert idiom (the tree's): an instance of a module that does not
    // exist, so a violated guard fails elaboration under the assertion's NAME
    // and costs nothing when it holds.
    genvar gl;
    genvar gs;
    genvar gi;
    genvar gp;
    genvar gk;
    genvar gk2;
    genvar gb;
    genvar gj;
    genvar gr;
    generate
    if (LINE_WORDS != 2*BANKS) begin : g_line_guard
        copy_engine_line_must_be_two_bank_rows_wide u_static_assert ();
    end
    // The narrow destination arithmetic and the swizzle's bit positions are
    // written at this geometry: bank = word address [3:0], row = [12:4], and
    // the swizzle's XOR maps [8:6] onto [4:2] — all inside the low field.
    if ((SEL_W + ROW_W) != SM_WORD_W) begin : g_word_field_guard
        copy_engine_bank_and_row_must_partition_the_scratchpad_word_index
            u_static_assert ();
    end
    if ((SEL_W != 4) || (ROW_W != 9) || (LO_W != 9)) begin : g_swizzle_guard
        copy_engine_swizzle_bit_positions_are_written_at_bank_four_row_nine
            u_static_assert ();
    end
    if (TILE_OFF_HI >= (1 << LO_W)) begin : g_tile_off_guard
        copy_engine_tile_word_offsets_must_fit_the_narrow_low_field
            u_static_assert ();
    end
    if (2*BEAT_WORDS != BANKS) begin : g_beat_guard
        copy_engine_beat_must_be_half_a_bank_row u_static_assert ();
    end
    if (SLOTS != (1 << SLOT_W)) begin : g_slot_guard
        copy_engine_inflight_depth_must_be_a_power_of_two u_static_assert ();
    end
    // The whole id space must fit the transport's id field (spec §5.3.4):
    // the L1's [0, NUM_MSHRS) and this unit's [NUM_MSHRS, NUM_MSHRS + SLOTS).
    // Every id expression here is ID_W bits wide — ID_BASE is NUM_MSHRS
    // sliced to ID_W, a request id is ID_BASE + slot, a response's slot is
    // id - ID_BASE — so a budget past 2**ID_W would wrap an id onto an MSHR's
    // (or truncate ID_BASE itself) and misroute lines silently. Holding this
    // bound also makes ID_W > SLOT_W, which the range-escape check on the
    // slot difference's high bits relies on.
    if ((NUM_MSHRS < 1) || ((NUM_MSHRS + SLOTS) > (1 << ID_W))) begin : g_id_space_guard
        copy_engine_read_id_space_must_fit_the_transport_id_field
            u_static_assert ();
    end
    if (FIFO_DEPTH < 4) begin : g_fifo_guard
        copy_engine_command_fifo_needs_at_least_four_entries u_static_assert ();
    end
    endgenerate

    // =====================================================================
    // Command FIFO (spec §4.6.2)
    // =====================================================================
    // `fifo_ram` rather than `fifo_reg`: REC_W x FIFO_DEPTH is a block-RAM
    // shape on a device whose fabric is the scarce resource, and the queue's
    // whole traffic is one push and one pop per descriptor.
    logic             fifo_pop;
    logic             fifo_head_valid_q;
    logic [REC_W-1:0] fifo_head_q;

    fifo_ram #(
        .WIDTH (REC_W),
        .DEPTH (FIFO_DEPTH)
    ) u_cmd_fifo (
        .clk          (clk),
        .rst_n        (rst_n),
        .push         (acc_valid_q),
        .push_data    ({acc_mode_q, acc_r_q, acc_l_q,
                        acc_s_q, acc_d_q, acc_g_q, acc_warp_q}),
        .head_valid_q (fifo_head_valid_q),
        .head_data_q  (fifo_head_q),
        .full_q       (fifo_full_q),
        .size_q       (fifo_size_q),
        .pushes_q     (fifo_pushes_q),
        .pop          (fifo_pop),
        .stall        (stall)
    );

    // The head descriptor. The walkers below read it and nothing else: rows of
    // the head are the only rows in flight (spec §4.6.2).
    logic [WARP_W-1:0]  hd_warp;
    logic [31:0]        hd_g;
    logic [31:0]        hd_d;
    logic [31:0]        hd_s;
    logic [L_W-1:0]     hd_l;
    logic [R_W-1:0]     hd_r;
    logic [MODE_W-1:0]  hd_mode;
    logic               hd_tile;

    assign hd_warp = fifo_head_q[REC_WARP_LSB +: WARP_W];
    assign hd_g    = fifo_head_q[REC_G_LSB    +: 32];
    assign hd_d    = fifo_head_q[REC_D_LSB    +: 32];
    assign hd_s    = fifo_head_q[REC_S_LSB    +: 32];
    assign hd_l    = fifo_head_q[REC_L_LSB    +: L_W];
    assign hd_r    = fifo_head_q[REC_R_LSB    +: R_W];
    assign hd_mode = fifo_head_q[REC_MODE_LSB +: MODE_W];
    assign hd_tile = (hd_mode == 4'd1);

    // Word views of the descriptor: the legality rules make the low two bits
    // of every base and stride zero, so they are never read.
    logic [WADDR_W-1:0] hd_gw;
    logic [WADDR_W-1:0] hd_dw;
    logic [WADDR_W-1:0] hd_sw;
    logic [WORDS_W-1:0] hd_words;

    assign hd_gw    = hd_g[31:2];
    assign hd_dw    = hd_d[31:2];
    assign hd_sw    = hd_s[31:2];
    assign hd_words = hd_l[L_W-1:2];

    // =====================================================================
    // Row window — the bounded circular list of started rows (D5)
    // =====================================================================
    // Only three per-row facts survive between the walker and the formatter:
    // how many lines the row spans (which advances both the slot free pointer
    // and the formatter's first-slot as the row retires), how many of them are
    // still outstanding, and whether the row ends the descriptor. Everything
    // else is INCREMENTAL and lives in the two walkers, so the window costs
    // RWIN x (2*LN_W + 1) flops instead of a row-descriptor file.
    logic [RWIN*LN_W-1:0] rw_nlines_q;
    logic [RWIN*LN_W-1:0] rw_out_q;
    logic [RWIN-1:0]      rw_last_q;
    logic [RW_PTR_W-1:0]  rw_head_q;
    logic [RW_PTR_W-1:0]  rw_tail_q;
    logic [RW_PTR_W-1:0]  rw_back_q;   // index of the newest entry
    logic [RW_CNT_W-1:0]  rw_cnt_q;

    // The window's NEXT state, factored out as wires because the readiness
    // predicate is evaluated on it a cycle early (see Readiness). The registers
    // below assign these and nothing else, so there is ONE next-state
    // expression per element rather than a look-ahead copy of it.
    logic [RWIN*LN_W-1:0] rw_out_d;
    logic [RW_PTR_W-1:0]  rw_head_d;
    logic [RW_CNT_W-1:0]  rw_cnt_d;

    // Threshold flags carried beside the counters they describe, so the
    // readiness recurrence tests them instead of re-deriving a compare each
    // cycle. Per entry: is its outstanding count zero, or one (the decrement
    // threshold). Per window: the three depths the count predicates need.
    logic [RWIN-1:0] rw_z0_q;
    logic [RWIN-1:0] rw_z1_q;
    logic            rw_cnt_ge1_q;
    logic            rw_cnt_ge2_q;
    logic            rw_cnt_ge3_q;

    logic [LN_W-1:0] front_nlines;
    logic            front_last;

    // The explicit read mux: entry 0 is the default arm, every other entry one
    // equality against the head pointer. The outstanding count is NOT read here
    // — readiness is the only consumer it ever had, and readiness reads the
    // next-state counts instead.
    always_comb begin
        front_nlines = rw_nlines_q[0 +: LN_W];
        front_last   = rw_last_q[0];
        for (int i = 1; i < RWIN; i++) begin
            if (rw_head_q == i[RW_PTR_W-1:0]) begin
                front_nlines = rw_nlines_q[i*LN_W +: LN_W];
                front_last   = rw_last_q[i];
            end
        end
    end

    // =====================================================================
    // (a) Response drain — one copy-range head per cycle (spec §5.3.4)
    // =====================================================================
    logic              resp_mine;
    logic              resp_fire;
    logic [SLOT_W-1:0] resp_slot;

    assign resp_mine = mem_resp_valid_q && (mem_resp_id_q >= ID_BASE);
    assign resp_fire = resp_mine && !stall;
    assign mem_resp_pop = resp_fire;

    // The id is the slot with the range base added, so the slot is the
    // difference — not a low-bit slice, which would alias once NUM_MSHRS is
    // not itself a multiple of SLOTS.
    logic [ID_W-1:0] resp_slot_full;
    assign resp_slot_full = mem_resp_id_q - ID_BASE;
    assign resp_slot      = resp_slot_full[SLOT_W-1:0];

    // Slot -> row-window index, written at the issue that claimed the slot.
    logic [SLOTS*RW_PTR_W-1:0] slot_row_q;
    logic [RW_PTR_W-1:0]       resp_row_idx;

    always_comb begin
        resp_row_idx = slot_row_q[0 +: RW_PTR_W];
        for (int s = 1; s < SLOTS; s++) begin
            if (resp_slot == s[SLOT_W-1:0]) begin
                resp_row_idx = slot_row_q[s*RW_PTR_W +: RW_PTR_W];
            end
        end
    end

    // =====================================================================
    // (c) Row walker — the AGU (spec §4.6.2)
    // =====================================================================
    logic [R_W-1:0]     iw_row_q;      // next row index to start
    logic [WADDR_W-1:0] iw_srcw_q;     // its source WORD base (steps by S)
    logic [LADR_W-1:0]  iw_line_q;     // next covering line of the newest row
    logic [LN_W-1:0]    iw_unissued_q; // its covering lines not yet requested
    logic               iw_un_z0_q;    // == '0, carried beside the counter
    logic               iw_un_z1_q;    // == 1,  ditto

    // TWO FLAGS CARRIED BESIDE THE ROW COUNTER, because both of the questions
    // the walker asks about it are on the readiness recurrence and both were
    // being re-derived from the counter every cycle.
    //
    //   `iw_first_q` = `iw_row_q == '0` — no row of the current descriptor has
    //   started. A R_W-bit zero test, replaced by a bit set at `desc_done` and
    //   cleared by the push that starts a row.
    //
    //   `iw_more_q` = `iw_row_q < hd_r` — rows remain to start. This was the
    //   EXPENSIVE one: a R_W-bit MAGNITUDE COMPARE against the command FIFO's
    //   head, three levels launched from the queue's output bank, and it sat at
    //   the head of the whole readiness cone (`can_start_row` -> `line_issue`
    //   -> the window's next state -> `row_ready_d`). It is now the negation of
    //   the term the row window ALREADY computes to mark a descriptor's last
    //   row, registered at the push that consumes it — so the compare survives
    //   only where it always was, feeding flops.
    //
    // WHY THE PAIR IS EXACT. `hd_r` cannot change while `iw_row_q != 0` (the
    // head pops only at `desc_done`, which zeroes the counter), and the walker
    // never starts more rows than the descriptor has, so `iw_row_q <= hd_r`
    // throughout. For `iw_row_q > 0`, `iw_more_q` was written by the push that
    // produced the current count as `!(iw_row_q == hd_r)`, which under that
    // bound is exactly `iw_row_q < hd_r`. For `iw_row_q == 0` the predicate is
    // `hd_r != 0`, TRUE by the descriptor-legality contract (`R >= 1`, rejected
    // at issue by PANIC_COPY_DESC), which is why `iw_first_q` may short it.
    // THAT IS THE ONE PLACE THIS ROUND LEANS ON A CONTRACT RATHER THAN ON
    // STATE: an illegal `R == 0` descriptor used to wedge the walker (no row
    // ever startable) and would now start a row and wrap the count. Both are
    // undefined; neither is reachable through the issue gate.
    logic               iw_first_q;
    logic               iw_more_q;
    logic               iw_last_start;   // the push starting the LAST row
    logic [WADDR_W-1:0] row_srcw;

    assign row_srcw      = iw_first_q ? hd_gw : iw_srcw_q;
    assign iw_last_start = (iw_row_q + {{(R_W-1){1'b0}}, 1'b1}) == hd_r;

    // Covering aligned line reads for the row: ceil((offset_in_line + L) /
    // LINE_BYTES) in words, which is a 5-bit offset, a 14-bit length and a
    // shift. The result is CARRIED at LN_W bits; the bits above it are the
    // input contract's "a row fits the line-buffer file" and are sunk.
    logic [WORDS_W+LW_W:0] row_span;
    logic [WORDS_W:0]      row_nlines_full;
    logic [LN_W-1:0]       row_nlines;

    assign row_span = {{(WORDS_W){1'b0}}, row_srcw[LW_W-1:0]}
                    + {{(LW_W){1'b0}}, hd_words}
                    + {{(WORDS_W+LW_W-4){1'b0}}, 5'd31};
    assign row_nlines_full = row_span[WORDS_W+LW_W:LW_W];
    assign row_nlines      = row_nlines_full[LN_W-1:0];

    // Line-buffer occupancy. Slots are allocated in a RING rather than from a
    // free list: lines are issued in (row, line) order and consumed in the
    // same order, so a pair of pointers is the whole allocator and a row's
    // k-th line is at slot first_slot + k. The free pointer advances by a
    // row's line count when the row RETIRES, not when its responses return —
    // divergence D2, and what makes the file's no-RDW argument hold.
    logic [SLOT_W-1:0]     slot_alloc_q;
    logic [SLOT_W-1:0]     slot_free_q;
    logic [SLOT_CNT_W-1:0] slot_cnt_q;

    logic have_line;
    logic can_start_row;
    logic row_start;
    logic line_issue;
    logic rw_push;

    assign have_line     = (rw_cnt_q != '0) && (iw_unissued_q != '0);
    assign can_start_row = (iw_unissued_q == '0) && (rw_cnt_q != RW_CNT_MAX)
                           && (iw_first_q || iw_more_q);
    assign row_start     = !have_line && can_start_row;

    assign line_issue = fifo_head_valid_q && !stall && !mem_rd_slot_staged
                        && (slot_cnt_q != SLOT_CNT_MAX)
                        && (have_line || can_start_row);
    assign rw_push    = line_issue && row_start;

    logic [LADR_W-1:0]   issue_line;
    logic [RW_PTR_W-1:0] issue_row_idx;

    assign issue_line    = row_start ? row_srcw[WADDR_W-1:LW_W] : iw_line_q;
    assign issue_row_idx = row_start ? rw_tail_q : rw_back_q;

    // =====================================================================
    // Line-buffer file — BANKS lanes of prim_ram_sdp, one per word position
    // =====================================================================
    logic [ENT_AW-1:0]        ram_waddr;
    logic [BANKS-1:0]         ram_wen;
    logic [BANKS*WORD_W-1:0]  ram_wdata;
    logic                     ram_ren;
    logic [ENT_AW-1:0]        ram_raddr;
    logic [BANKS*WORD_W-1:0]  ram_rdata;

    logic              beat_mine;
    logic [ID_W-1:0]   beat_slot_full;
    logic [SLOT_W-1:0] beat_slot;

    assign beat_mine      = fill_beat_valid_q && (fill_beat_id_q >= ID_BASE);
    assign beat_slot_full = fill_beat_id_q - ID_BASE;
    assign beat_slot      = beat_slot_full[SLOT_W-1:0];
    assign ram_waddr      = {beat_slot, fill_beat_idx_q[BEAT_W-1]};

    // THE OUTPUT REGISTER IS PART OF THE FORMATTER'S FREEZE CONTRACT, not a
    // free knob. At OUTPUT_REG=0 `prim_ram_sdp` updates `rdata_q` only on an
    // accepted read, which is what lets a withheld `ren` HOLD the datum across
    // a frozen cycle for the capture that follows (see THE READ IS FROZEN WITH
    // THE REGISTER IT FEEDS). At OUTPUT_REG=1 the wrapper's second read rank is
    // clocked by the read request pipelined alongside its data — nothing this
    // unit gates — so a read accepted on the cycle before a frozen one still
    // advances `rdata_q` at the edge ending that frozen cycle, and the
    // lookahead would go on to hold the wrong half-line. The guard makes a
    // build at any other value an elaboration failure rather than a silent
    // corruption of every group that spans a freeze.
    localparam int LB_OUTPUT_REG = 0;

    generate
    if (LB_OUTPUT_REG != 0) begin : g_line_buffer_output_reg_guard
        copy_engine_line_buffers_must_bypass_the_wrapper_output_register
            u_static_assert ();
    end
    for (gl = 0; gl < BANKS; gl++) begin : g_lane
        localparam int unsigned LANE_HI = (gl >= (BANKS/2)) ? 1 : 0;
        localparam int unsigned BEAT_LANE = gl % (BANKS/2);

        // Even beats carry the low half of a bank row, odd beats the high
        // half; lane l always reads beat word l mod (BANKS/2).
        assign ram_wen[gl] = beat_mine
                             && (fill_beat_idx_q[0] == LANE_HI[0]);
        assign ram_wdata[gl*WORD_W +: WORD_W] =
            fill_beat_data_q[BEAT_LANE*WORD_W +: WORD_W];

        prim_ram_sdp #(
            .WIDTH      (WORD_W),
            .DEPTH      (ENT_DEPTH),
            .OUTPUT_REG (LB_OUTPUT_REG)
        ) u_buf (
            .clk     (clk),
            .wen     (ram_wen[gl]),
            .waddr   (ram_waddr),
            .wdata   (ram_wdata[gl*WORD_W +: WORD_W]),
            .ren     (ram_ren),
            .raddr   (ram_raddr),
            .rdata_q (ram_rdata[gl*WORD_W +: WORD_W])
        );
    end
    endgenerate

    // =====================================================================
    // Front-row walker — the incremental state the formatter loads from
    // =====================================================================
    // The front row's source and destination bases, stepped as rows RETIRE.
    // `slot_free_q` doubles as the front row's first slot: it advances by the
    // same line count on the same event, so a separate register would only be
    // a second copy of it.
    logic [WADDR_W-1:0] fr_srcw_q;
    logic [WADDR_W-1:0] fr_dstw_q;
    logic [WADDR_W-1:0] fr_grpw_q;   // TILE: the 16-row band's base
    logic [R_W-1:0]     fr_row_q;

    // THE DESCRIPTOR SNAPSHOT, and why the formatter reads it instead of the
    // FIFO head. `hd_tile` and `hd_words` are constant for a descriptor's whole
    // lifetime, so the formatter has no reason to re-derive them from the
    // show-ahead head every cycle — and every reason not to: the head is a
    // `fifo_ram` output bank placed with the queue, and a live `hd_tile` would
    // be an equality over the mode field fanning out to all BANKS records — a
    // queue-launched wide cone on every staging path. Snapshotting them HERE
    // costs nothing extra, because this walker already snapshots the
    // descriptor's bases at the same event.
    //
    // `fr_load` IS THE CORRECT EVENT, and the argument has two halves because
    // the formatter reads the snapshot both mid-row and at its load cycle.
    //   MID-ROW. `fr_load` fires on the row-window push that starts a
    //   descriptor's row 0, which needs `iw_row_q == 0`. That holds only after
    //   `desc_done`, and `desc_done` is the presentation that clears
    //   `fmt_active_q` — so a later descriptor's snapshot can never land while
    //   the formatter is walking an earlier one's row.
    //   AT THE LOAD CYCLE, where `stg_*` reads `fr_*_q` directly, the sharper
    //   question is whether `fmt_load` can fire on the SAME cycle as the next
    //   descriptor's `fr_load` — which would read the snapshot one cycle stale.
    //   It cannot. `fr_load` for descriptor N+1 is no earlier than
    //   `desc_done` + 1, and at `desc_done` the row window empties: no row past
    //   N's last can have started (`can_start_row` needs `iw_row_q < hd_r`, and
    //   starting N's last row made them equal), so `rw_cnt_q` is 1 there and 0
    //   after. `row_ready` is therefore false at `desc_done` + 1, and stays
    //   false until a row of N+1 has been issued AND its lines have returned
    //   from the transport — many cycles after N+1's snapshot committed.
    logic               fr_tile_q;
    logic [WORDS_W-1:0] fr_words_q;  // the descriptor's row length, in words

    // `fr_dstw_q`'s out-of-scratchpad verdicts, carried beside it so the
    // formatter never reduces its high field in the steering cycle.
    logic               fr_hi_zero_q;
    logic               fr_hi_ones_q;

    // The next row's destination base. LINEAR packs rows contiguously; TILE
    // steps four words per row inside a band and rebases to the next band
    // every sixteenth row (spec §2.7.2). L*4 words is the band stride, a
    // shift — the whole reason the TILE layout costs no multiplier.
    logic [WADDR_W-1:0] fr_grp_step;
    // Kept as named nodes: the two increments are computed off committed
    // state and selected by the late `fr_load` / `row_pop`; a synthesizer
    // that shares one carry chain across the select instead puts the issue
    // verdict AHEAD of the adder. (`dont_touch` is the Vivado spelling.)
    (* keep = 1, dont_touch = "yes" *) logic [WADDR_W-1:0] fr_dstw_next;
    (* keep = 1, dont_touch = "yes" *) logic [WADDR_W-1:0] fr_grpw_next;

    assign fr_grp_step = fr_grpw_q + {{(WADDR_W-L_W-2){1'b0}}, hd_l, 2'b0};

    always_comb begin
        fr_grpw_next = fr_grpw_q;
        fr_dstw_next = fr_dstw_q + {{(WADDR_W-WORDS_W){1'b0}}, hd_words};
        if (hd_tile) begin
            if (fr_row_q[3:0] == 4'hF) begin
                fr_grpw_next = fr_grp_step;
                fr_dstw_next = fr_grp_step;
            end else begin
                fr_dstw_next = fr_dstw_q + {{(WADDR_W-3){1'b0}}, 3'd4};
            end
        end
    end

    logic [LN_W-1:0] iw_unissued_next;

    always_comb begin
        iw_unissued_next = iw_unissued_q;
        if (line_issue) begin
            iw_unissued_next = row_start ? (row_nlines - {{(LN_W-1){1'b0}}, 1'b1})
                                         : (iw_unissued_q - {{(LN_W-1){1'b0}}, 1'b1});
        end
    end

    // =====================================================================
    // Readiness — the front row has landed WHOLE (spec §4.6.2)
    // =====================================================================
    // "The front row's outstanding-line count is zero, and every line it needs
    // has been issued." Only the NEWEST row can have unissued lines (the walker
    // finishes a row before starting the next), so "front fully issued" is a
    // count compare rather than a scan.
    //
    // THE PREDICATE IS REGISTERED, AND IT IS COMPUTED FROM THE WINDOW'S NEXT
    // STATE — a LOOK-AHEAD, not a pipeline stage. Derived from COMMITTED state
    // it is a RWIN:1 mux of the outstanding counts at the head pointer, a
    // zero-compare and an AND: three levels of logic standing in FRONT of every
    // consumer that steers on it, and the formatter's rank-1 source select is
    // one of those. Evaluating the same function one cycle early on `rw_*_d`
    // and flopping it makes the steering read a single flop instead.
    //
    // THE VALUE IS IDENTICAL AND NO CYCLE IS ADDED ANYWHERE. `row_ready_q` at
    // T is the predicate applied to the state that BECOMES current at T, which
    // is the state the committed form would have read at T. Under `stall` the
    // register holds and so does the window, so the two stay equal there too;
    // the induction bottoms out at reset, where an empty window makes both
    // false. What this must NOT be read as is a one-cycle-earlier readiness:
    // consumers see the same value on the same cycles, and the read-during-write
    // margin of divergence D6 is untouched.
    logic front_all_issued_d;
    logic row_ready_d;
    logic row_ready_q;
    logic front_zero_d;
    logic rw_cnt_nz_d;
    logic rw_cnt_gt1_d;
    logic iw_un_zero_d;

    // THE FRONT ENTRY'S NEXT COUNT IS TESTED, NEVER FORMED. Muxing the whole
    // next-state count at the next-state head and then comparing it to zero put
    // an adder, a LN_W-wide RWIN:1 mux and a compare in series behind
    // `line_issue`. Each entry instead carries its own zero and one flags
    // beside its counter, so the mux carries ONE BIT and the arithmetic is
    // gone. Two window invariants make the algebra exact:
    //
    //   A push implies an increment (a row's first line is what admits it) and
    //   excludes a decrement (a fresh row has nothing outstanding); and a
    //   decrement implies the entry was non-zero (a response answers an
    //   outstanding line). So an INCREMENTED entry is never zero next cycle --
    //   `out + 1 - dec` is at least one either way -- and an entry that is not
    //   incremented is zero next cycle exactly when it is at the decrement's
    //   threshold: 1 if a response is landing, 0 if not.
    //
    // THAT FACTORS THE INCREMENT AND DECREMENT SELECTS OUT OF THE MUX. Both are an
    // index equality against the entry number, so at the head they are a direct
    // compare against `rw_head_d` rather than a select over RWIN of them -- and
    // the increment term, the only one carrying `line_issue`, lands as a single
    // AND at the end of the predicate instead of at the front of a chain.
    logic front_z0_d;
    logic front_z1_d;
    logic sel_inc_head;
    logic sel_dec_head;

    always_comb begin
        front_z0_d = rw_z0_q[0];
        front_z1_d = rw_z1_q[0];
        for (int i = 1; i < RWIN; i++) begin
            if (rw_head_d == i[RW_PTR_W-1:0]) begin
                front_z0_d = rw_z0_q[i];
                front_z1_d = rw_z1_q[i];
            end
        end
    end

    assign sel_inc_head = line_issue && (issue_row_idx == rw_head_d);
    assign sel_dec_head = resp_fire  && (resp_row_idx  == rw_head_d);
    assign front_zero_d = !sel_inc_head
                          && (sel_dec_head ? front_z1_d : front_z0_d);

    // The two window-count questions, likewise carried rather than re-derived:
    // a push and a pop move the count by one, so each next-state predicate is a
    // choice among three registered thresholds.
    assign rw_cnt_nz_d  = (rw_push && !row_pop) ? 1'b1
                        : (row_pop && !rw_push) ? rw_cnt_ge2_q
                                                : rw_cnt_ge1_q;
    assign rw_cnt_gt1_d = (rw_push && !row_pop) ? rw_cnt_ge1_q
                        : (row_pop && !rw_push) ? rw_cnt_ge3_q
                                                : rw_cnt_ge2_q;

    // "Every line the front row needs has been issued." Only the NEWEST row can
    // have unissued lines, so a window deeper than one answers it outright; the
    // count itself is tested through its own carried flags, with the fresh-row
    // arm the one place a live descriptor field still reaches this predicate.
    assign iw_un_zero_d = line_issue
                          ? (row_start ? (row_nlines == {{(LN_W-1){1'b0}}, 1'b1})
                                       : iw_un_z1_q)
                          : iw_un_z0_q;

    assign front_all_issued_d = rw_cnt_gt1_d || iw_un_zero_d;
    assign row_ready_d = rw_cnt_nz_d && front_zero_d && front_all_issued_d;

    // =====================================================================
    // The formatter — entry prefetch, field staging, record presentation
    // =====================================================================
    // `fmt_dstw_q` and `fmt_words_q` describe the group ENTERING the field
    // pipeline: they lead the PRESENTED group by two, because the destination
    // computation is a two-rank pipeline. See THE FORMATTER'S THREE CYCLES.
    logic                    fmt_active_q;
    logic [1:0]              fmt_pre_q;     // 2 = primed
    logic [ENT_AW-1:0]       fmt_addr_q;    // next entry to read
    logic [HALVES_W-1:0]     fmt_halves_q;  // entries of this row still unread
    logic [SEL_W-1:0]        fmt_rot_q;     // per-ROW word rotate
    logic [WADDR_W-1:0]      fmt_dstw_q;    // the ENTERING group's dest base
    logic [WORDS_W-1:0]      fmt_words_q;   // source words left AT that group
    logic                    fmt_hi_zero_q; // its out-of-scratchpad verdicts,
    logic                    fmt_hi_ones_q; //   carried, not re-reduced
    logic [BANKS*WORD_W-1:0] hold_q;        // the lookahead's held entry

    // RANK 1 — the per-record fields, computed but NOT yet placed. The bank is
    // held DECODED (a valid-ANDed one-hot over destination banks) rather than
    // as a 4-bit index, which is what makes rank 2 a pure select: the
    // destination-bank match degenerates into a transpose of this vector, and
    // the 256-way equality bank that dominated the single-rank cone is gone.
    logic [BANKS*BANKS-1:0] st_oh_q;
    logic [BANKS*ROW_W-1:0] st_row_q;
    logic                   st_last_q;

    // RANK 2 — the same fields PLACED at their destination bank: what the group
    // presented THIS CYCLE needs and the line data does not carry.
    logic [BANKS-1:0]           pl_valid_q;
    logic [BANKS*ROW_W-1:0]     pl_row_q;
    logic [BANKS*SRC_IDX_W-1:0] pl_src_q;
    logic                       pl_last_q;

    // The priming loads off the COMMITTED readiness, not off this cycle's next
    // state: the pop that makes a row ready shares its cycle with the last
    // beat's capture, and a read issued then can name the entry that beat is
    // writing. One cycle behind the pop, the write has committed. See STORAGE's
    // read-during-write argument and divergence D6.
    logic fmt_load;
    assign fmt_load = !fmt_active_q && row_ready_q && !stall;

    // Load values, read straight off the front-row walker.
    logic [ENT_AW-1:0]   fmt_addr0;
    logic [HALVES_W-1:0] fmt_halves0;

    assign fmt_addr0   = {slot_free_q, fr_srcw_q[HALF_SEL_W]};
    assign fmt_halves0 = {front_nlines, 1'b0}
                       - {{(HALVES_W-1){1'b0}}, fr_srcw_q[HALF_SEL_W]};

    logic fmt_primed;
    logic present;
    logic fmt_step;
    logic fmt_adv;
    logic fmt_pipe;
    logic pend_last;

    assign fmt_primed = fmt_active_q && (fmt_pre_q == 2'd2);
    assign present    = fmt_primed && eng_owned_q && !stall;

    // One entry read per priming cycle and per presented group, CLAMPED to the
    // front row's own half-lines so the read never wanders into a slot a later
    // row is filling.
    //
    // THE READ IS FROZEN WITH THE REGISTER IT FEEDS. `hold_q`'s capture sits
    // inside a `!stall`-guarded process, but the buffer read that produces its
    // datum is combinational — so a read issued on the cycle before a frozen
    // one would present `rdata_q` on the frozen cycle, where the capture is
    // discarded, and the NEXT read's datum would arrive in its place. The
    // lookahead would then hold the entry AFTER the one the group needs, and a
    // whole bank-row group would take its words from the wrong half-line. The
    // `!stall` term is what keeps the read pointer and the capture in step:
    // `prim_ram_sdp` updates `rdata_q` only on an accepted read (that wrapper's
    // documented semantics), so withholding `ren` HOLDS the datum across the
    // freeze and the capture takes it unchanged when the stall clears. The
    // other two arms already carry the freeze — `fmt_load` and `present` are
    // both `!stall`-qualified — so this factors it out rather than adding a
    // new condition to them.
    assign fmt_step = !stall
                      && (fmt_load
                          || (fmt_active_q
                              && ((fmt_pre_q != 2'd2) || present)));
    assign ram_ren   = fmt_load ? 1'b1 : (fmt_step && (fmt_halves_q != '0));
    assign ram_raddr = fmt_load ? fmt_addr0 : fmt_addr_q;

    // THE GROUP ADVANCE — the last priming cycle plus every presentation. This
    // is the row's group cadence: the cycle the lookahead hold captures on, and
    // the cycle rank 2 hands the next group to the record bus. The two arms are
    // disjoint by `fmt_pre_q`. Every consumer sits inside a `!stall`-guarded
    // process, so the freeze is not repeated here.
    assign fmt_adv = fmt_active_q && ((fmt_pre_q == 2'd1) || present);

    // THE FIELD PIPELINE SHIFT — the group advance PLUS the load cycle. The one
    // extra beat is what a two-rank pipeline needs and a one-rank stage did not:
    // group 0 must occupy rank 1 at the load cycle to stand PLACED in rank 2 by
    // its first presentation two cycles later. Mid-window the two coincide, so
    // the pipeline still accepts exactly one group per cycle.
    assign fmt_pipe = fmt_load || fmt_adv;

    // The entry pair the presented group's words are selected out of.
    logic [2*BANKS*WORD_W-1:0] rot_src;
    assign rot_src = {ram_rdata, hold_q};

    // ---- rank 1's source: the group ENTERING the pipeline -------------------
    // On the load cycle rank 1 must take the row's FIRST group, whose state the
    // formatter's own registers do not hold yet — they are written at the end of
    // that very cycle. So the source is the front-row walker on the load cycle
    // and the formatter's registers afterwards, and the formatter's registers
    // are then just this source stepped by one group. Both arms of every mux are
    // LOCAL FLOPS: nothing in the field pipeline reads the command FIFO's head.
    logic [WADDR_W-1:0] stg_dstw;
    logic [WADDR_W-1:0] fmt_dstw_d;
    logic [WORDS_W-1:0] stg_words;
    logic [SEL_W-1:0]   stg_rot;

    // LOAD_REPL: the source-select fan-out knob, `fifo_reg`'s EN_REPL applied
    // to a datapath rather than an entry array, and PHYSICAL ONLY.
    //
    // The arithmetic that picks it. `fmt_load` selects between the two arms at
    // every per-record input of rank 1, and the fitter folds each 2:1 into the
    // record's own adder LUT rather than building a shared mux — so ONE net
    // reaches LO_W x BANKS = 144 adder inputs plus the shaping terms, measured
    // at fan-out 160. The family that produces is ~2.8 ns of pure INTERCONNECT
    // with almost no logic depth in it: the shape a replicated driver fixes and
    // a pipeline cut cannot. Four bands of four records cut it to ~40 loads
    // each — the same step `smem_unit`'s queue took at EN_REPL 4, and the range
    // the fitter routes locally. Sixteen bands, one per record, would reach ~10
    // at four times the replica count, which a sub-nanosecond family does not
    // ask for.
    //
    // COST IS ZERO FLOPS. The replicas are the DERIVED select, not the state
    // behind it: `row_ready_q` and `fmt_active_q` keep one copy each and drive
    // LOAD_REPL small cones instead of one wide one. `keep` is what stops
    // the synthesizer common-subexpressioning the copies back into a single
    // net. (Wording note: a comment must never place a directive-shaped word
    // immediately after "synthesis" — Quartus scans comments for `synthesis
    // <directive>` pragmas.)
    // Every band is bit-for-bit the same logic on the same cycle, so the knob
    // is invisible to the contract, to every TB and to the port trace.
    localparam int unsigned LOAD_REPL = 4;
    localparam int unsigned BAND_RECS = BANKS / LOAD_REPL;   // 4

    (* keep = 1, dont_touch = "yes" *) logic [LOAD_REPL-1:0] fmt_load_x;

    // Band 0 also serves the consumers that are not per-record — the register
    // updates and `pend_last` — exactly as `fifo_reg`'s band 0 serves its
    // occupancy counters, so at LOAD_REPL = 1 the netlist is one cone again.
    assign stg_dstw  = fmt_load_x[0] ? fr_dstw_q : fmt_dstw_q;
    // One group on: what `fmt_dstw_q` takes, and what its verdicts are read off.
    assign fmt_dstw_d = stg_dstw
                      + (fr_tile_q ? {{(WADDR_W-9){1'b0}}, 9'd256}
                                   : {{(WADDR_W-5){1'b0}}, 5'd16});
    assign stg_words = fmt_load_x[0] ? fr_words_q : fmt_words_q;
    assign stg_rot   = fmt_load_x[0] ? fr_srcw_q[SEL_W-1:0] : fmt_rot_q;

    assign pend_last = (stg_words <= GROUP_WORDS);

    // ---- rank 1: the entering group's base, resolved once PER BAND ----------
    // The wide base is read HERE and nowhere per-record: a low field the records
    // step, a UP_W-bit upper with its incremented twin, and the two zero tests
    // of the bits above the scratchpad that the out-of-range verdict needs.
    // Each band resolves its own copy off its own select.
    logic [LOAD_REPL*LO_W-1:0]    pend_lo_x;
    logic [LOAD_REPL*UP_W-1:0]    pend_up_x;
    logic [LOAD_REPL*UP_W-1:0]    pend_up_p1_x;
    logic [LOAD_REPL-1:0]         pend_up_ones_x;
    logic [LOAD_REPL-1:0]         pend_hi_zero_x;
    logic [LOAD_REPL-1:0]         pend_hi_ones_x;
    logic [LOAD_REPL*WORDS_W-1:0] pend_words_x;

    generate
    for (gb = 0; gb < LOAD_REPL; gb++) begin : g_band
        // Only the scratchpad-indexing bits are banded: the high field never
        // reaches a record, its whole contribution being the two registered
        // verdicts below.
        logic [SM_WORD_W-1:0] band_dstw;

        assign fmt_load_x[gb] = fmt_load;
        assign band_dstw      = fmt_load_x[gb] ? fr_dstw_q[SM_WORD_W-1:0]
                                               : fmt_dstw_q[SM_WORD_W-1:0];

        assign pend_lo_x[gb*LO_W +: LO_W]    = band_dstw[LO_W-1:0];
        assign pend_up_x[gb*UP_W +: UP_W]    = band_dstw[SM_WORD_W-1:LO_W];
        assign pend_up_p1_x[gb*UP_W +: UP_W] = band_dstw[SM_WORD_W-1:LO_W]
                                             + {{(UP_W-1){1'b0}}, 1'b1};
        assign pend_up_ones_x[gb]            = &band_dstw[SM_WORD_W-1:LO_W];
        // THE HIGH-FIELD ZERO TESTS ARE REGISTERED PER ARM, NOT REDUCED HERE.
        // Run on the selected base these are a 17-input reduction — two levels
        // — sitting BEHIND the source select, so the steering that picks the arm
        // and the reduction that reads it stacked into one serial
        // control-then-data chain. Both arms are registers whose next state is
        // already computed, so each carries its own verdict and only a 1-BIT
        // select survives here, which folds into the out-of-range LUT below.
        assign pend_hi_zero_x[gb] = fmt_load_x[gb] ? fr_hi_zero_q : fmt_hi_zero_q;
        assign pend_hi_ones_x[gb] = fmt_load_x[gb] ? fr_hi_ones_q : fmt_hi_ones_q;

        assign pend_words_x[gb*WORDS_W +: WORDS_W] =
            fmt_load_x[gb] ? fr_words_q : fmt_words_q;
    end
    endgenerate

    // Per-word destination bank, row and validity. `k` is the word's index
    // INSIDE the group, so every offset is an elaboration constant and the
    // arithmetic is BANKS constant adds of LO_W bits — no multiplier, no barrel
    // shift, and no full-width carry chain. The bank leaves DECODED: rank 2's
    // placement is then a select rather than a search, so the BANKS x BANKS
    // equality bank never exists.
    logic [BANKS*BANKS-1:0] st_oh_d;
    logic [BANKS*ROW_W-1:0] st_row_d;

    generate
    for (gk = 0; gk < BANKS; gk++) begin : g_word
        localparam int unsigned K       = gk;
        // LINEAR: consecutive destination words. TILE: word k sits at 16-byte
        // chunk k>>2 of the row, i.e. 64 words per chunk, and at word k&3
        // inside it (spec §2.7.2's grouped address).
        localparam int unsigned LIN_OFF  = K;
        localparam int unsigned TILE_OFF = ((K >> 2) << 6) + (K & 3);

        // The band whose select copy this record's inputs come off.
        localparam int unsigned BAND = K / BAND_RECS;

        logic [LO_W-1:0]  off;
        logic [LO_W:0]    lo_sum;
        logic [LO_W-1:0]  lo;
        logic [UP_W-1:0]  up;
        logic             up_carry;
        logic             oob;
        logic             rec_valid;
        logic             in_row;
        logic [SEL_W-1:0] rec_bank;
        logic [2:0]       swz;

        // The descriptor's mode arrives from the front-row walker's snapshot,
        // never from the command FIFO's head: an equality over the head's mode
        // field, fanning out to every record's offset and swizzle mux, launched
        // the majority of this cone's worst paths when it was read live.
        assign off      = fr_tile_q ? TILE_OFF[LO_W-1:0] : LIN_OFF[LO_W-1:0];
        assign lo_sum   = {1'b0, pend_lo_x[BAND*LO_W +: LO_W]} + {1'b0, off};
        assign lo       = lo_sum[LO_W-1:0];
        assign up       = lo_sum[LO_W] ? pend_up_p1_x[BAND*UP_W +: UP_W]
                                       : pend_up_x[BAND*UP_W +: UP_W];
        assign up_carry = lo_sum[LO_W] && pend_up_ones_x[BAND];

        // Clamp-tolerant drop (spec §5.7): a destination outside the
        // scratchpad is silently dropped. Dropping it is MANDATORY, not
        // cosmetic — the record's row field is ROW_W bits and would truncate
        // an out-of-range address into a live row. The bits above the
        // scratchpad are the base's high field plus this record's carry, so
        // the verdict is one of two zero tests of that field.
        assign oob      = up_carry ? !pend_hi_ones_x[BAND] : !pend_hi_zero_x[BAND];

        // The §2.2 self-keyed intra-tile XOR row swizzle, on the WORD address:
        // the byte-address form d ^= (d >> 4) & 0x70 divided through by four,
        // which XORs word-address bits [4:2] with bits [8:6] — both inside the
        // low field, so the narrowing leaves it untouched.
        assign swz = fr_tile_q ? lo[8:6] : 3'd0;

        assign rec_bank  = {lo[3] ^ swz[1], lo[2] ^ swz[0], lo[1:0]};
        // Is this word still inside the row? The shared BANKS-wide shift-and-
        // decrement decode is gone: word k is in the row exactly when the
        // group's remaining word count exceeds k, and k is an elaboration
        // constant, so each record's test is one compare off its own band.
        assign in_row    = pend_words_x[BAND*WORDS_W +: WORDS_W]
                           > K[WORDS_W-1:0];
        assign rec_valid = in_row && !oob;

        assign st_row_d[gk*ROW_W +: ROW_W] = {up, lo[8:5], lo[4] ^ swz[2]};

        // The valid-ANDed destination-bank one-hot. A dropped word decodes to
        // all zeroes, so validity needs no separate rank.
        for (gj = 0; gj < BANKS; gj++) begin : g_oh
            localparam int unsigned J = gj;
            assign st_oh_d[gk*BANKS + gj] =
                rec_valid && (rec_bank == J[SEL_W-1:0]);
        end
    end
    endgenerate

    // ---- rank 2: placement, a pure select --------------------------------
    // Each word's fields move to the SOURCE SLOT equal to its destination bank.
    // Because rank 1 already decoded the bank, "which word lands at position p"
    // is the TRANSPOSE of `st_oh_q` — a wire — and the placement collapses to
    // one BANKS:1 one-hot select per position. The destination banks of a group
    // are distinct by descriptor legality, so exactly one term is live per
    // position and the OR never merges.
    logic [BANKS-1:0]           pl_valid_d;
    logic [BANKS*ROW_W-1:0]     pl_row_d;
    logic [BANKS*SRC_IDX_W-1:0] pl_src_d;

    // Where the group's k-th word stands in {this entry, held entry}: `rot + k`
    // words in, which never wraps the pair. `rot` is a per-ROW constant, so this
    // is a row-invariant side input to the select rather than group state.
    logic [BANKS*SRC_IDX_W-1:0] rec_src;

    generate
    for (gk2 = 0; gk2 < BANKS; gk2++) begin : g_src
        localparam int unsigned K2 = gk2;
        assign rec_src[gk2*SRC_IDX_W +: SRC_IDX_W] =
            {1'b0, fmt_rot_q} + K2[SRC_IDX_W-1:0];
    end
    endgenerate

    generate
    for (gp = 0; gp < BANKS; gp++) begin : g_pos
        logic                     pos_valid;
        logic [ROW_W-1:0]         pos_row;
        logic [SRC_IDX_W-1:0]     pos_src;

        always_comb begin
            pos_valid = 1'b0;
            pos_row   = '0;
            pos_src   = '0;
            for (int k = 0; k < BANKS; k++) begin
                if (st_oh_q[k*BANKS + gp]) begin
                    pos_valid = 1'b1;
                    pos_row   = pos_row | st_row_q[k*ROW_W +: ROW_W];
                    pos_src   = pos_src | rec_src[k*SRC_IDX_W +: SRC_IDX_W];
                end
            end
        end

        assign pl_valid_d[gp]                      = pos_valid;
        assign pl_row_d[gp*ROW_W +: ROW_W]         = pos_row;
        assign pl_src_d[gp*SRC_IDX_W +: SRC_IDX_W] = pos_src;
    end
    endgenerate

    // ---- the presentation cycle: one word select and nothing else ----------
    // The rotate and the placement composed into a SINGLE index a cycle ago, so
    // a position's whole path is the entry pair -> one word select -> the
    // record. Row and valid leave the staging rank with no logic at all.
    generate
    for (gr = 0; gr < BANKS; gr++) begin : g_rec
        logic [SRC_OFF_W-1:0] src_off;
        logic [WORD_W-1:0]    src_word;

        assign src_off  = {pl_src_q[gr*SRC_IDX_W +: SRC_IDX_W],
                           {($clog2(WORD_W)){1'b0}}};
        assign src_word = rot_src[src_off +: WORD_W];

        // An invalid record is ALL ZERO — row and data included — so the two
        // --x-assign modes cannot disagree about what a dropped word carries.
        // The staged row is already zero at a position that took no word, so
        // only the data half needs the gate.
        assign eng_cl_rec[gr*WREC_W +: WREC_W] =
            {pl_valid_q[gr], pl_row_q[gr*ROW_W +: ROW_W],
             pl_valid_q[gr] ? src_word : {WORD_W{1'b0}}};
    end
    endgenerate

    // Identity controls — the butterfly's only setting that permutes nothing,
    // which is what lets the formatter own the whole permutation.
    assign eng_cl_mode  = '0;
    assign eng_cl_value = '0;
    assign eng_cl_en    = present;

    // =====================================================================
    // (b) Write-port grant (spec §5.7) and completion (spec §4.6.2)
    // =====================================================================
    logic strm_blocks;
    assign strm_blocks = SINGLE_PORT && strm_owned_q;

    assign eng_acquire = !eng_owned_q && row_ready_q && !eng_wr_port_busy_q
                         && !strm_blocks && !stall;

    logic row_pop;
    logic desc_done;

    assign row_pop   = present && pl_last_q;
    assign desc_done = row_pop && front_last;
    assign fifo_pop  = desc_done;

    assign busy_q = (fifo_size_q != '0) || (rw_cnt_q != '0)
                    || (slot_cnt_q != '0);

    // =====================================================================
    // Registered state
    // =====================================================================

    // ---- transport request slot -------------------------------------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            mem_rd_req_valid_q <= 1'b0;
        end else begin
            mem_rd_req_valid_q <= line_issue;
        end
    end

    // no-reset: the request payload is only consumed while
    // mem_rd_req_valid_q (reset) is set, and every issue loads it in full.
    always_ff @(posedge clk) begin
        if (line_issue) begin
            mem_rd_req_addr_q <= {issue_line, {$clog2(LINE_BYTES){1'b0}}};
            mem_rd_req_id_q   <= ID_BASE + {{(ID_W-SLOT_W){1'b0}}, slot_alloc_q};
        end
    end

    // ---- the issue walker --------------------------------------------------
    // `iw_unissued_q` is assigned unconditionally because `iw_unissued_next`
    // already defaults to it, which keeps the two zero flags beside it on the
    // same single next-state expression.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            iw_row_q      <= '0;
            iw_srcw_q     <= '0;
            iw_unissued_q <= '0;
            iw_un_z0_q    <= 1'b1;
            iw_un_z1_q    <= 1'b0;
            iw_first_q    <= 1'b1;
            iw_more_q     <= 1'b1;
        end else if (!stall) begin
            iw_unissued_q <= iw_unissued_next;
            iw_un_z0_q    <= (iw_unissued_next == '0);
            iw_un_z1_q    <= (iw_unissued_next == {{(LN_W-1){1'b0}}, 1'b1});
            if (line_issue && row_start) begin
                iw_row_q   <= iw_row_q + {{(R_W-1){1'b0}}, 1'b1};
                iw_srcw_q  <= row_srcw + hd_sw;
                iw_first_q <= 1'b0;
                iw_more_q  <= !iw_last_start;
            end
            // The descriptor retires: whichever descriptor becomes the head
            // starts at its own row 0. Its rows cannot have been started —
            // the walker only ever runs the committed FIFO front. This arm is
            // written LAST so it wins a same-cycle race with a row start.
            if (desc_done) begin
                iw_row_q   <= '0;
                iw_first_q <= 1'b1;
            end
        end
    end

    // no-reset: iw_line_q is read only while iw_unissued_q (reset) is
    // non-zero, and the row start that makes it non-zero loads it.
    always_ff @(posedge clk) begin
        if (!stall && line_issue) begin
            iw_line_q <= issue_line + {{(LADR_W-1){1'b0}}, 1'b1};
        end
    end

    // ---- row-window control and the slot ring ------------------------------
    assign rw_head_d = row_pop ? ((rw_head_q == RW_PTR_LAST)
                                  ? {RW_PTR_W{1'b0}}
                                  : (rw_head_q + {{(RW_PTR_W-1){1'b0}}, 1'b1}))
                               : rw_head_q;
    assign rw_cnt_d  = rw_cnt_q
                     + (rw_push ? {{(RW_CNT_W-1){1'b0}}, 1'b1} : '0)
                     - (row_pop ? {{(RW_CNT_W-1){1'b0}}, 1'b1} : '0);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            rw_head_q    <= '0;
            rw_tail_q    <= '0;
            rw_back_q    <= '0;
            rw_cnt_q     <= '0;
            rw_cnt_ge1_q <= 1'b0;
            rw_cnt_ge2_q <= 1'b0;
            rw_cnt_ge3_q <= 1'b0;
            slot_alloc_q <= '0;
            slot_free_q  <= '0;
            slot_cnt_q   <= '0;
        end else if (!stall) begin
            if (rw_push) begin
                rw_back_q <= rw_tail_q;
                rw_tail_q <= (rw_tail_q == RW_PTR_LAST)
                             ? {RW_PTR_W{1'b0}}
                             : (rw_tail_q + {{(RW_PTR_W-1){1'b0}}, 1'b1});
            end
            rw_head_q <= rw_head_d;
            if (row_pop) begin
                slot_free_q <= slot_free_q + front_nlines[SLOT_W-1:0];
            end
            rw_cnt_q     <= rw_cnt_d;
            rw_cnt_ge1_q <= (rw_cnt_d >= {{(RW_CNT_W-1){1'b0}}, 1'b1});
            rw_cnt_ge2_q <= (rw_cnt_d >= {{(RW_CNT_W-2){1'b0}}, 2'd2});
            rw_cnt_ge3_q <= (rw_cnt_d >= {{(RW_CNT_W-2){1'b0}}, 2'd3});
            if (line_issue) begin
                slot_alloc_q <= slot_alloc_q + {{(SLOT_W-1){1'b0}}, 1'b1};
            end
            // Both arms off committed state; the late issue verdict selects.
            slot_cnt_q <= line_issue
                ? (slot_cnt_q + {{(SLOT_CNT_W-1){1'b0}}, 1'b1}
                              - (row_pop ? front_nlines : '0))
                : (slot_cnt_q - (row_pop ? front_nlines : '0));
        end
    end

    // The look-ahead readiness flop, updated on the same edge and under the
    // same freeze as the window it summarises.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            row_ready_q <= 1'b0;
        end else if (!stall) begin
            row_ready_q <= row_ready_d;
        end
    end

    // ---- row-window entries ------------------------------------------------
    // A decoded write per entry: an entry is created by the push that issues
    // its first line, incremented by every later line of the same row, and
    // decremented by each of that row's returning responses. The push and a
    // decrement cannot name one entry (a fresh row has nothing outstanding),
    // but an increment and a decrement can, so both terms apply together.
    generate
    for (gi = 0; gi < RWIN; gi++) begin : g_rwin
        localparam int unsigned IDX = gi;
        logic sel_push;
        logic sel_dec;

        assign sel_push = rw_push    && (rw_tail_q     == IDX[RW_PTR_W-1:0]);
        assign sel_dec  = resp_fire  && (resp_row_idx  == IDX[RW_PTR_W-1:0]);

        // The entry's NEXT outstanding count, as a wire: the register below
        // assigns it, and the look-ahead readiness predicate reads it.
        //
        // COMPUTED BOTH WAYS, WITH `line_issue` THE LAST SELECT. The issue
        // verdict is the latest-arriving input this unit reads — it carries
        // the cache's same-cycle claim on the read-request slot (the yield
        // wire) through the MSHR's comparator bank — so it must not be an
        // adder input with the zero/one compares behind it. The two arms
        // below are functions of committed state and the response alone:
        // `d_issue` is the count if this cycle's line issues (a push clears
        // it, an increment names it, a decrement retires one), `d_hold` the
        // count if it does not (the decrement alone). The wire, the register
        // and both threshold flags select between them at the end; the
        // increment select (`line_issue && issue_row_idx == IDX`) is folded
        // into that final select rather than decoded on its own.
        logic [LN_W-1:0] d_issue;
        logic [LN_W-1:0] d_hold;
        logic            push_if_issue;
        logic            inc_if_issue;
        assign push_if_issue = row_start && (rw_tail_q == IDX[RW_PTR_W-1:0]);
        assign inc_if_issue  = (issue_row_idx == IDX[RW_PTR_W-1:0]);
        assign d_issue = (push_if_issue ? {LN_W{1'b0}} : rw_out_q[gi*LN_W +: LN_W])
                       + (inc_if_issue ? {{(LN_W-1){1'b0}}, 1'b1} : {LN_W{1'b0}})
                       - (sel_dec      ? {{(LN_W-1){1'b0}}, 1'b1} : {LN_W{1'b0}});
        assign d_hold  = rw_out_q[gi*LN_W +: LN_W]
                       - (sel_dec      ? {{(LN_W-1){1'b0}}, 1'b1} : {LN_W{1'b0}});
        assign rw_out_d[gi*LN_W +: LN_W] = line_issue ? d_issue : d_hold;

        always_ff @(posedge clk) begin
            if (!rst_n) begin
                rw_out_q[gi*LN_W +: LN_W] <= '0;
                rw_z0_q[gi]               <= 1'b1;
                rw_z1_q[gi]               <= 1'b0;
            end else if (!stall) begin
                rw_out_q[gi*LN_W +: LN_W] <= rw_out_d[gi*LN_W +: LN_W];
                rw_z0_q[gi] <= line_issue ? (d_issue == '0) : (d_hold == '0);
                rw_z1_q[gi] <= line_issue
                    ? (d_issue == {{(LN_W-1){1'b0}}, 1'b1})
                    : (d_hold  == {{(LN_W-1){1'b0}}, 1'b1});
            end
        end

        // no-reset: entry gi's shape is read only while it is inside the
        // window (rw_cnt_q, reset), and the push that admits it loads both.
        always_ff @(posedge clk) begin
            if (!stall && sel_push) begin
                rw_nlines_q[gi*LN_W +: LN_W] <= row_nlines;
                rw_last_q[gi] <= iw_last_start;
            end
        end
    end
    endgenerate

    // ---- slot -> row map ---------------------------------------------------
    // no-reset: slot gs's entry is read only under `resp_fire` (whose
    // `mem_resp_valid_q` term is reset at the transport), and only at the index
    // `resp_fire` names.
    //
    // WHY THAT QUALIFIER IS ENOUGH, INCLUDING ACROSS RESET. `resp_fire` alone
    // does not prove the slot was ever written — a response arriving after a
    // mid-flight reset would index `rw_out_q` at whatever this array powered up
    // holding. What rules that out is spec §6.6: reset is a WHOLE-SM event, so
    // the transport and its in-flight reads are reset with this unit and no
    // response can outlive one. The engine is otherwise the sole producer of
    // its own id range, so every response it pops answers a request it issued,
    // and that issue wrote this entry.  A reset that quiesced only this unit
    // would break the argument, which is why the clause names §6.6 rather than
    // asserting the causal chain on its own.
    generate
    for (gs = 0; gs < SLOTS; gs++) begin : g_slot_row
        localparam int unsigned SID = gs;
        always_ff @(posedge clk) begin
            if (!stall && line_issue && (slot_alloc_q == SID[SLOT_W-1:0])) begin
                slot_row_q[gs*RW_PTR_W +: RW_PTR_W] <= issue_row_idx;
            end
        end
    end
    endgenerate

    // ---- the front-row walker ----------------------------------------------
    // Loaded from the descriptor on its FIRST row's start (so a descriptor
    // costs no separate load cycle) and stepped as each row retires.
    logic fr_load;
    assign fr_load = rw_push && iw_first_q;

    // The destination base's next state, factored out so its out-of-scratchpad
    // verdicts are computed from the SAME expression the register takes rather
    // than from a second copy of it.
    logic [WADDR_W-1:0] fr_dstw_d;
    assign fr_dstw_d = fr_load ? hd_dw
                               : (row_pop ? fr_dstw_next : fr_dstw_q);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            fr_srcw_q    <= '0;
            fr_dstw_q    <= '0;
            fr_grpw_q    <= '0;
            fr_row_q     <= '0;
            fr_tile_q    <= 1'b0;
            fr_words_q   <= '0;
            fr_hi_zero_q <= 1'b1;
            fr_hi_ones_q <= 1'b0;
        end else if (!stall) begin
            fr_dstw_q    <= fr_dstw_d;
            fr_hi_zero_q <= ~(|fr_dstw_d[WADDR_W-1:SM_WORD_W]);
            fr_hi_ones_q <= &fr_dstw_d[WADDR_W-1:SM_WORD_W];
            if (fr_load) begin
                fr_srcw_q  <= hd_gw;
                fr_grpw_q  <= hd_dw;
                fr_row_q   <= '0;
                fr_tile_q  <= hd_tile;
                fr_words_q <= hd_words;
            end else if (row_pop) begin
                fr_srcw_q <= fr_srcw_q + hd_sw;
                fr_grpw_q <= fr_grpw_next;
                fr_row_q  <= fr_row_q + {{(R_W-1){1'b0}}, 1'b1};
            end
        end
    end

    // ---- the formatter -----------------------------------------------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            fmt_active_q <= 1'b0;
            fmt_pre_q    <= 2'd0;
            fmt_halves_q <= '0;
        end else if (!stall) begin
            if (fmt_load) begin
                fmt_active_q <= 1'b1;
                fmt_pre_q    <= 2'd1;
                fmt_halves_q <= fmt_halves0 - {{(HALVES_W-1){1'b0}}, 1'b1};
            end else if (fmt_active_q) begin
                if (fmt_pre_q != 2'd2) begin
                    fmt_pre_q <= fmt_pre_q + 2'd1;
                end
                if (fmt_step && (fmt_halves_q != '0)) begin
                    fmt_halves_q <= fmt_halves_q - {{(HALVES_W-1){1'b0}}, 1'b1};
                end
                if (row_pop) begin
                    fmt_active_q <= 1'b0;
                    fmt_pre_q    <= 2'd0;
                end
            end
        end
    end

    // no-reset: the formatter's datapath registers are read only while
    // fmt_active_q (reset) is set, and the load writes every one of them.
    //
    // `fmt_addr_q` tracks the ENTRY cadence (`fmt_step`); the rest track the
    // FIELD PIPELINE (`fmt_pipe`) and are simply `stg_*` stepped by one group,
    // which is why the load arm and the steady arm share one expression.
    always_ff @(posedge clk) begin
        if (!stall) begin
            if (fmt_load) begin
                fmt_addr_q <= fmt_addr0 + {{(ENT_AW-1){1'b0}}, 1'b1};
            end else if (fmt_active_q && fmt_step) begin
                fmt_addr_q <= fmt_addr_q + {{(ENT_AW-1){1'b0}}, 1'b1};
            end
            if (fmt_pipe) begin
                fmt_rot_q     <= stg_rot;
                fmt_dstw_q    <= fmt_dstw_d;
                fmt_hi_zero_q <= ~(|fmt_dstw_d[WADDR_W-1:SM_WORD_W]);
                fmt_hi_ones_q <= &fmt_dstw_d[WADDR_W-1:SM_WORD_W];
                fmt_words_q   <= pend_last ? '0 : (stg_words - GROUP_WORDS);
            end
        end
    end

    // The lookahead hold. Written on the second priming cycle (where the first
    // entry lands on the RAM's read bus) and on every presentation, so the
    // pair {read bus, hold} always names the two entries the NEXT group needs.
    // It tracks the GROUP ADVANCE and not the field pipeline: the load cycle's
    // extra pipeline beat has no entry on the read bus yet.
    // no-reset: hold_q is read only under fmt_primed, whose enabling counter
    // is reset.
    always_ff @(posedge clk) begin
        if (!stall && fmt_adv) begin
            hold_q <= ram_rdata;
        end
    end

    // RANK 1 — the entering group's per-record fields.
    // no-reset: rank 1 is read only by rank 2, which is read only under
    // `present`, whose `fmt_pre_q` / `fmt_active_q` enabling state is reset;
    // the load cycle's pipeline beat writes every bit of it before then.
    always_ff @(posedge clk) begin
        if (!stall && fmt_pipe) begin
            st_oh_q   <= st_oh_d;
            st_row_q  <= st_row_d;
            st_last_q <= pend_last;
        end
    end

    // RANK 2 — the same fields placed, one group behind rank 1 and one cycle
    // ahead of the presentation that consumes them.
    // no-reset: same argument as rank 1.
    always_ff @(posedge clk) begin
        if (!stall && fmt_pipe) begin
            pl_valid_q <= pl_valid_d;
            pl_row_q   <= pl_row_d;
            pl_src_q   <= pl_src_d;
            pl_last_q  <= st_last_q;
        end
    end

    // ---- the write-port grant ----------------------------------------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            eng_owned_q <= 1'b0;
        end else if (!stall) begin
            if (eng_acquire) begin
                eng_owned_q <= 1'b1;
            end else if (eng_owned_q && !row_ready_q) begin
                eng_owned_q <= 1'b0;
            end
        end
    end

    // ---- completion --------------------------------------------------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            comp_valid_q <= 1'b0;
        end else begin
            comp_valid_q <= desc_done;
        end
    end

    // no-reset: comp_warp_q is only consumed while comp_valid_q (reset) is
    // set, and the completion that sets it loads the warp.
    always_ff @(posedge clk) begin
        if (desc_done) begin
            comp_warp_q <= hd_warp;
        end
    end

    // =====================================================================
    // Signals the unit deliberately does not read
    // =====================================================================
    // The descriptor's low base/stride bits are architecturally ZERO (spec
    // §2.7.2's legality rules, enforced at issue), so no address arithmetic
    // here re-derives them; and the covering-line count above LN_W bits is the
    // "a row fits the line-buffer file" input contract, whose violation is
    // undefined rather than clamped. Sunk here rather than left dangling so
    // the lint gate keeps its teeth everywhere else.
    logic unused_sink;
    assign unused_sink = (|hd_g[1:0]) && (|hd_d[1:0]) && (|hd_s[1:0])
                      && (|hd_l[1:0])
                      && (|row_nlines_full[WORDS_W:LN_W])
                      && (|row_span[LW_W-1:0])
                      && (|resp_slot_full[ID_W-1:SLOT_W])
                      && (|beat_slot_full[ID_W-1:SLOT_W]);

endmodule
