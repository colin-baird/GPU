// smem_unit — the SM-facing shared-memory scratchpad (spec §5.7). It owns the
// storage (one smem_bank_array), the SIMT decoupling FIFO (one rtl/common
// fifo_mlab), the routability detector and the two butterfly networks that
// route one queued warp access to the banks, the word-serial drain that
// serializes an access the networks cannot route in one cycle, and the two
// port-grant gates that hand the banks to the tensor streamer and the copy
// engine.
//
// Sim mirror: SharedMemoryUnit (sim timing/shared_memory_unit.{h,cpp}) together
// with the cross-stage shared_mem_fifo_ it pops from —
// timing_discipline.md rows 20 (the FIFO + writeback edge), 21(a) (the
// streamer's read-port ownership handshake) and 25 (the copy engine's
// write-port mirror). The cycle schedule below is that object's, derived from
// its evaluate()/commit() rather than restated from the spec, because the spec
// fixes the OCCUPANCY and the sim fixes where in the occupancy each observable
// edge lands.
//
// ---------------------------------------------------------------------
// THE ONE UNIT IN THE TREE WITH NO `stall` PORT
//
// The scratchpad is STRUCTURALLY EXEMPT from the global writeback-stall freeze
// every other unit honors (spec §4.7's exemption bullet and §5.7's writeback
// path; timing_discipline.md rows 16 and 20). The BRAM read pipeline is
// physically independent of the GPRF write port, so a stall asserted because
// the gather buffer preempted some other unit's writeback must not freeze this
// unit's drain, its FIFO pops, or its x0-drop accounting. Every one of this
// module's registers therefore ticks on every cycle, and the module deliberately
// has no tick_en.
//
// The unit's ONLY hold is loser-holds against the global gather buffer: while
// wb_valid_q is set and wb_take is low, the result buffer re-presents and the
// occupancy is held, so the access retires on the first cycle the arbiter picks
// it. wb_take is a pure-read consume and is legal on ANY cycle, including a
// globally stalled one.
//
// Freeze safety is a PRODUCER-side obligation on all three input edges, not a
// gate here: the AGU gates fifo_push, the streamer gates strm_rd_en /
// strm_acquire, and the copy engine gates its write enable / eng_acquire, each
// on its own tick enable. A stall gate here would be a silent-entry-loss bug of
// the exact shape the sim's commit() comment names: the FIFO's commit is
// ungated, so a stall-gated consumer withdraws its own state update while the
// pop it staged still applies to the queue — the entry vanishes with no
// diagnostic. That asymmetry is the whole hazard; the exemption is not to be
// "fixed" by adding a stall port.
//
// ---------------------------------------------------------------------
// FAST AND SLOW, AND WHAT SETS THE OCCUPANCY
//
// An access is FAST when its lane->bank mapping lies in the per-bit XOR/force
// family the butterflies realize — and, for a load, when each LANE PHASE's
// active lanes lie in one bank row, because the read side drives a single
// shared row address per service cycle. smem_route_detect folds the evidence
// for that once, at the FIFO's input; the verdict is combined out of the folds
// one cycle later and waits in a small SIDECAR register bank until the head is
// popped. The detector's cone therefore never sits in the bank-access path,
// and it does not have to reach the sidecar's slots inside the push period
// either. A fast access occupies ONE bank cycle PER LANE PHASE.
//
// ---------------------------------------------------------------------
// LANE PHASES (spec §5.7)
//
// The datapath is BANKS wide and a warp is LANES wide, so a warp access is
// served in PHASES = LANES / BANKS consecutive service cycles: cycle p carries
// lanes [p*BANKS, (p+1)*BANKS) through the networks, at network position
// l & (BANKS-1), LOW PHASE FIRST. pop_phase_q — a one-hot shift register
// launched by the pop — is the whole sequencer; every phase-dependent select
// below is an AND-OR against it, so nothing on a bank port or a network input
// reads anything but flops.
//
// ORDERING COMMITMENT: LOW PHASE FIRST. Two active lanes storing to the same
// word merge, and the surviving datum must be the HIGHEST-indexed lane's (the
// functional model applies a warp's stores in ascending lane order). Within a
// phase that is the write network's merge, which prefers its HI source; ACROSS
// phases it is the phase order alone — the later phase's write lands last and
// overwrites. Any repipelining that reordered or overlapped phase landings
// would silently change the architectural result of a cross-phase duplicate
// store, so the order is a commitment, not an implementation convenience.
//
// Only PHASES == 2 (and the degenerate PHASES == 1, where every phase term
// folds away and the schedule collapses to a single service cycle) are
// validated shapes; the sequencer is written generally over PHASES so the
// degenerate configuration remains elaborable. There is no standing build
// target for it -- it is lint-checked ad hoc when the sequencer changes.
//
// A SLOW access runs the same datapath serially: smem_serial_drain elects one
// DISTINCT WORD at a time, the read butterfly runs in duplicate mode so every
// same-word lane captures the one bank word, and the write butterfly runs in
// XOR mode to route the winning lane onto the elected bank.
//
// AN ELECTION TAKES TWO CYCLES, and then TWO REGISTERED DELIVERY RANKS before
// anything touches a bank:
//
//   E1      GATHER. The leader (lowest residual lane) and its 30-bit word,
//           registered as lw_word_q / lw_oob_q. The drain cell's gather and
//           serve cones cannot share one period, so the leader word is
//           registered between them.
//   E2      SERVE. The lanes carrying the REGISTERED leader word, the residual
//           update they leave behind, and the load of delivery rank 1. E1 for
//           the next word runs the cycle AFTER E2, because it reads the updated
//           residual: elections cost exactly two cycles each and do not
//           overlap.
//   rank 1  the election, registered: the served lanes, the elected bank (index
//           and one-hot decode), its row, its range verdict, and the residual
//           the election left behind.
//   rank 2  the folds that do not fit beside the election — the duplicate-word
//           store WINNER over the served mask (as the winner ^ bank routing
//           value plus the winner's network-position and lane-phase one-hots)
//           and the last-step verdict — plus a pass-through of rank 1. Rank 2
//           IS the bank-access cycle, so rank 2 cycles fall two apart, one per
//           election.
//
// ---------------------------------------------------------------------
// LOADS AND STORES NO LONGER SHARE AN OCCUPANCY
//
// The read capture — 16 bank columns of registered read data, routed across
// the read butterfly into the result slots — does not make the period either,
// so the READ NETWORK CARRIES ONE PIPELINE CUT. Every load's captured word
// therefore lands one cycle later than the bank presented it, and every load
// costs ONE MORE CYCLE than the store that presented on the same schedule. A
// store's capture stage is its BRAM-latency cycle and nothing follows it; a
// load's is followed by the cut's alignment rank.
//
// So, on top of shared_mem_bram_latency_cycles:
//
//   fast store   n = PHASES       one presentation per phase, at t+1..t+PHASES
//   fast load    n = PHASES + 1   PHASES bank reads, then the read cut
//   slow store   n = 2*W + 2      W elections at 2 cycles each, then 2 ranks
//   slow load    n = 2*W + 3      the same, plus the read network's cut
//
// FOUR service counts, not two: fast/slow and load/store are both schedule
// forks, W is the distinct-word count the drain realizes, and at the default
// geometry PHASES is 2 — so the four counts are 2, 3, 2W+2 and 2W+3.
//
// ---------------------------------------------------------------------
// THE SCHEDULE (single in-flight)
//
// FIFO ADMISSION, ahead of everything below: an entry pushed at cycle p is
// POPPABLE AT p+2 at the earliest. The entry itself is head-visible at p+1
// (fifo_mlab's registered head), but the pop also gates on the sidecar slot
// holding its verdict, and p+1 is the ARM CYCLE on which that verdict is
// combined out of the detector's registered folds and written into the slot.
// The whole schedule below is stated relative to the POP and is untouched by
// this; the admission distance is the only observable the sidecar moves.
//
// The sim fixes WHERE in an occupancy each observable edge lands, and every
// edge below sits exactly where its accessors put it. The SERVICE COUNTS are
// where the two differ, and only partly: the sim charges PHASES for any fast
// access and W for a slow one (sim n = fast ? PHASES : W), where this unit
// takes the four counts above.
//
//   access      this unit   divergence vs the sim
//   ----------  ----------  ---------------------------------------------
//   fast store  PHASES      none — converges exactly
//   fast load   PHASES + 1  +1            the read network's cut
//   slow store  2*W + 2     +(W + 2)      two-cycle election, two ranks
//   slow load   2*W + 3     +(W + 3)      the same, plus the read cut
//
// Each divergence is a registered pipeline rank the sim's realignment folds
// back into one charge model.
//
// Let t be the cycle a pop fires and n the access's service-cycle count above.
// The spec charges an occupancy of shared_mem_bram_latency_cycles + n; the
// default of 1 is STRUCTURAL here — the capture stage below IS that cycle, so a
// different BRAM latency needs another pipeline stage, not a parameter.
//
//   t        pop fires: fifo_head_valid_q && the head's sidecar slot is ready
//            && !busy_q && the head's grant gate passes. The FIFO pop and the
//            pending latch happen at this edge;
//            residual_q <= active_mask. busy_q is still LOW during t — which is
//            what leaves the same-cycle acquisition race for the two acquire
//            wires to close (see OWNERSHIP below).
//   t+1..t+n the service window. A FAST access issues phase p's bank access in
//            t+1+p, so its last is t+PHASES and it is done serving there. A
//            SLOW access runs election k's E1 in t+2k-1 and its E2 in t+2k
//            (residual_q <= residual_q & ~serve empties in exactly W
//            elections, so the last E2 is t+2W); each election reaches
//            delivery rank 1 one cycle after its E2, in t+2k+1, and rank 2 —
//            where its bank access issues — one cycle after that, in t+2k+2,
//            ending at t+2W+2.
//   ..t+n+1  capture, one cycle behind each bank access (t+2+p for a fast
//            access's phase p, t+2k+3 for slow election k): the banks present
//            the step's words on rd_data_q and a SHLD's routed word enters the
//            read network. A SHST is DONE at that cycle — it is the store's
//            BRAM-latency cycle and its last one is t+n+1 with n = PHASES or
//            2W + 2. A SHLD needs ONE MORE: the read network's cut puts the
//            routed word at its output the following cycle, which is where the
//            retired lanes' result slots are written, so a load's last cycle is
//            t+n+1 with n = PHASES + 1 or 2W + 3.
//   t+n+1    the last capture (for a load, the last routed word). busy_q clears
//            here for a SHST or an x0-destined SHLD; for a SHLD with dest != 0
//            wb_valid_q sets here instead and busy_q is held.
//   t+n+2    first cycle wb_valid_q reads high — exactly where the sim's
//            current_has_result() first reads true, and also the earliest a
//            SHST's or x0 SHLD's successor may pop. Derivation from the sim's
//            Reg semantics: the pop is staged at t through the ungated
//            cross-stage FIFO commit, so busy_ and the countdown (armed at
//            1 + n) are committed from t+1; the countdown is decremented once
//            per evaluate from t+1 onward, so the evaluate at t+1+n is the one
//            that reaches zero, and it populates the result buffer in that
//            same evaluate. Both commit on that edge, hence both are first
//            READ at t+n+2.
//
// A SHLD with dest != 0 holds busy_q (and therefore strm_port_busy_q) until the
// cycle wb_take fires; the successor pops the cycle after that.
//
// completions_q counts EXACTLY the two edges above — the t+n+1 clear for a SHST
// or an x0 SHLD, the wb_take cycle for a writing SHLD — which is where the sim
// counts them too, and is what §4.3's SHLD reserved-writeback gate subtracts
// its own issued total against (see the port list for the wrapping contract).
//
// ---------------------------------------------------------------------
// OWNERSHIP (spec §5.7, absolute priority to the streamer and the engine)
//
// Both handshakes are the same shape with the roles swapped, and both live on
// the REQUESTER's side — this unit holds no grant register. What it exposes is
// the committed port-busy predicate the requester reads before acquiring, and
// what it consumes is the requester's committed grant ORed with its
// COMBINATIONAL acquire wire:
//
//   - A head SHLD does not pop while strm_owned_q || strm_acquire.
//   - A head SHST does not pop while eng_owned_q  || eng_acquire.
//   - strm_port_busy_q   = an in-flight LOAD, INCLUDING a drained result still
//                          held for the arbiter (busy_q outlives the drain).
//   - eng_wr_port_busy_q = an in-flight STORE mid-drain.
//
// The acquire wires exist because two committed-state reads alone leave a
// one-cycle race: on the cycle a requester observes the port free and stages
// its grant, this unit's committed read of that grant is still false and it
// could pop into the same port. ORing the acquire wire resolves the tie in the
// requester's favor. The FIFO is in-order with no bypass, so a blocked head
// holds back everything queued behind it, both ways.
//
// ---------------------------------------------------------------------
// TWO NETWORKS, ONE DIRECTION EACH
//
// Both networks are BANKS positions wide, which is one LANE PHASE's worth of
// lanes: the read network routes 16 bank words out to the phase's 16 lanes
// (32 b of payload), the write network routes the phase's 16 lane records in to
// 16 banks (a record is a store word, its bank row and a valid bit). One 2:1
// mux rank ahead of each network input selects the phase pop_phase_q names.
// They are separate instances rather than one shared bidirectional network
// because their payloads differ in width and in merge semantics — the write
// side must collapse duplicate lanes onto one bank and pick a winner, the read
// side must duplicate one bank word onto many lanes. Only one of them is ever
// live for a SIMT access: the direction is fixed for the access's whole
// occupancy by pend_is_load_q.
//
// THE INTRA-PHASE DUPLICATE-STORE WINNER IS THE NETWORK'S. Every lane merged
// onto a bank shares the elected word, so they all address one location and
// only their data differs: the functional model applies a warp's stores in
// ASCENDING lane order, so the last write standing is the highest-indexed
// merged lane's — the golden-model behavior this datapath reproduces.
// butterfly_net's merge stages pick their HI source first, and its stages run
// low position bit first, which delivers exactly that lane — no separate
// election, no wide data mux. The two conventions are one decision; see that
// module's header. A CROSS-phase duplicate is outside the network entirely: the
// two lanes are presented on different cycles and both write, so the winner is
// the phase order's (see the ORDERING COMMITMENT above).
//
// BOTH NETWORKS ARE PIPELINED. Routing 16 records of 42 bits across 16 bank
// columns and into the bank write ports is more than one 150 MHz period of
// logic and interconnect, so the write instance carries two register rows: one
// at the network INPUT (butterfly_net's INPUT_REG) and one after stage 2 of 4
// (its PIPE_MASK). That splits the path into an input segment carrying the
// phase mux and the engine select alone, a middle segment carrying stages 0-2,
// and a last segment carrying stage 3 plus the fan-out across the bank columns;
// the read side's routed hops from the 16 bank columns
// into the result slots is more than one period as well, so the read instance
// carries one (cut after stage 1 — its front segment starts at the bank output
// registers with no input logic, so the extra stage belongs on the side ending
// in the result-slot gather enables). Their controls travel with their payload,
// so back-to-back records under different controls each land routed by their
// own — which is what lets the presentation cycle stay the access's own service
// cycle, what lets consecutive phases carry different rows, and what lets the
// read side steer each captured step by the bank that step elected.
//
// Nothing about the SCHEDULE changes: the records a store PRESENTS at its bank
// access cycle LAND on the bank ports two cycles later, after the occupancy has
// ended. Successor ordering survives that by construction — the earliest
// successor bank access is strictly later than the last landing, because a
// successor cannot pop before t+n+2 and its own first access is a cycle later
// still. What does NOT survive it is the quiescence contract, which is a
// statement about the bank ports rather than about the occupancy: it carries
// the wr_pipe_q shadow declared below.
//
// The read network's cut does NOT move the capture stage the BRAM latency
// structurally is: that stage is still the cycle the banks present their words,
// and the cut adds an ALIGNMENT RANK behind it (cap2_*_q) that names the same
// lanes one cycle later, where the routed words actually arrive. The cost is
// the +1 on every load in the service counts above.
//
// The banks are simple-dual-port, so the two grants are independent: a SHST
// drains on the write ports through a stream, a SHLD drains on the read ports
// through an engine row write. Only the single-port fallback
// (shared_mem_dual_port = false) would couple them, and it is out of RTL scope
// — there is no parameter for it here.
//
// WHY THE BANK PORT MUXES NEED NO ARBITRATION. Each is a 2:1 select on the
// external requester's enable, and the two sources are exclusive BY PROTOCOL,
// not by priority logic:
//   - Read: the streamer acquires only when !strm_port_busy_q, and a load pops
//     only when the grant is neither held nor being acquired — so a streamer
//     read cycle and a SHLD service cycle cannot coexist. A SHST during a
//     stream is real and concurrent, but it touches only the write ports, which
//     is also what lets the streamer's frozen fill rely on rd_data_q holding
//     across a stall: nothing this unit does inside a stream window disturbs it.
//   - Write: symmetrically, the engine acquires only when !eng_wr_port_busy_q
//     and a store pops only outside the engine's grant window.
// Both are SVA obligations rather than hardware.
//
// The engine's write enable is NOT re-gated on eng_owned_q here. Spec §5.7 has
// the engine write only under its committed grant, and the engine's edge
// arrives already gated; re-gating would add a term to the write-enable path
// without changing any legal behavior. The requirement is an input contract for
// the driver's SVA assumption, not logic.
//
// ---------------------------------------------------------------------
// RANGE, MASKING AND THE NO-FAULT PATH (spec §5.7)
//
// SIMT lane addresses are full 32-bit byte addresses, so out-of-range is real
// on that path: an out-of-range lane still participates in the routability
// verdict and in the distinct-word count (which is what keeps n bit-exact
// against the sim, whose helpers are defined on full word indices), but its
// bank access is suppressed — a load lane's result is forced to zero, a store
// lane is dropped by clearing its record's valid bit. Low-two-bit masking is
// inherent: a lane's word index is its address bits [31:2], so a misaligned
// address maps to its containing word with no fault, exactly as the spec's
// carve-out requires.
//
// The streamer and engine address ports are ADDR_W wide, which spans the
// scratchpad exactly (2^15 bytes = SIZE_WORDS * 4). Out-of-range is therefore
// structurally impossible on those two edges and no range check exists for
// them — the width discharges the clamp rule rather than logic doing it.
//
// INPUT CONTRACTS, unguarded (each an SVA assumption on the driver):
//   - fifo_entry.active_mask is NON-ZERO (spec §2.6, which the functional model
//     guarantees for any executing instruction). A zero mask would leave the
//     residual empty, so no service cycle would ever run and the occupancy
//     would never end — the same non-termination the sim asserts against.
//   - fifo_push while fifo_full_q, and wb_take while !wb_valid_q, are illegal.
//   - strm_acquire is asserted only when !strm_port_busy_q; eng_acquire only
//     when !eng_wr_port_busy_q; strm_rd_en only under the streamer's grant and
//     the engine's write enable only under the engine's grant. The two enable
//     clauses are what makes the port-mux exclusivity argument above sound: an
//     enable outside its grant window would silently preempt an in-flight
//     service cycle.
//
// Package references are fully qualified in the port list and aliased via
// localparam in the body — no import statement survives the yosys default
// frontend (rtl_coding_standard.md § Imports).
module smem_unit #(
    // How the copy engine reaches the bank write ports (spec §5.7 / §4.6.2).
    //   1: it is a CLIENT of the write network — it presents per-source-slot
    //      records and its own network controls, which enter through a 2:1
    //      input mux, and every bank write in the unit is then a delivered
    //      record. Its rows are CONFLICT-FREE by descriptor legality (spec
    //      §2.7.2's alignment rules put a row's words one per bank in both
    //      modes), which is a different claim from being in the butterfly's
    //      XOR/force family: natural source order is NOT in that family for
    //      most groups, so the engine PLACES each word at the slot equal to
    //      its destination bank and drives the controls at identity.
    //   0: it drives the bank write ports directly through a 2:1 port mux and
    //      the write network stays SIMT-only.
    // Exclusivity with a draining SHST is the grant protocol's either way — an
    // input contract, not an arbiter.
    parameter bit ENG_WRITE_CLIENT = 1'b1
) (
    input  logic                                              clk,
    input  logic                                              rst_n,

    // ---- SIMT push edge (REGISTERED forward: the AGU's flop outputs) -------
    // fifo_push while fifo_full_q is ILLEGAL (the fifo_mlab contract, carried
    // up unguarded). fifo_size_q is the scheduler's occupancy gate.
    input  logic                                              fifo_push,
    input  smem_pkg::smem_fifo_entry_t                        fifo_entry,
    output logic                                              fifo_full_q,
    output logic [$clog2(smem_pkg::FIFO_DEPTH+1)-1:0]         fifo_size_q,

    // ---- writeback edge out (REGISTERED forward, loser-holds) --------------
    // A completed SHLD (dest != 0) presents here and HOLDS until wb_take. The
    // warp/dest/data lines are qualified by wb_valid_q.
    output logic                                              wb_valid_q,
    output logic [smem_pkg::WARP_W-1:0]                       wb_warp_q,
    output logic [smem_pkg::DEST_W-1:0]                       wb_dest_q,
    output logic [smem_pkg::LANES*smem_pkg::WORD_W-1:0]       wb_data_q,

    // Backward control in (COMBINATIONAL: producer = the writeback arbiter,
    // consumer = this unit). A pure-read consume, legal on any cycle including
    // a globally stalled one; illegal while !wb_valid_q.
    input  logic                                              wb_take,

    // ---- tensor-streamer read edge (spec §5.7, row 21(a)) -----------------
    // The exact flip of tensor_stage's scratchpad port group. rd_en/rd_addr are
    // the synchronous-RAM address-port shape (COMBINATIONAL forward, captured
    // by the banks at the end of the cycle); rd_data_q is the addressed bank
    // row one cycle later, straight off the bank array with no logic in between.
    // UNUSEDSIGNAL waiver: both external address ports name a whole bank ROW,
    // so their low ROW_LSB bits are the within-row offset the row decode
    // deliberately discards.
    input  logic                                              strm_rd_en,
    /* verilator lint_off UNUSEDSIGNAL */
    input  logic [smem_pkg::ADDR_W-1:0]                       strm_rd_addr,
    /* verilator lint_on UNUSEDSIGNAL */
    output logic [smem_pkg::BANK_ROW_BITS-1:0]                strm_rd_data_q,

    // Grant in (REGISTERED forward: the streamer's committed grant register)
    // plus its COMBINATIONAL backward acquire wire; port-busy out (REGISTERED:
    // a zero-logic function of this unit's committed state — see the note
    // above the assignment).
    input  logic                                              strm_owned_q,
    input  logic                                              strm_acquire,
    output logic                                              strm_port_busy_q,

    // ---- copy-engine write edge (spec §5.7, row 25) -----------------------
    // BOTH port groups are declared whatever ENG_WRITE_CLIENT says; the
    // parameter selects which one is wired, and the other's UNUSEDSIGNAL
    // waiver names it. Driving either outside the engine's committed grant is
    // ILLEGAL (see the header) — an input contract, not a gate.
    //
    // Client group (ENG_WRITE_CLIENT = 1): eng_cl_rec is in SOURCE-SLOT order,
    // slot s at [s*WREC_W +: WREC_W], each record {valid, row, data} as
    // smem_pkg packs it; eng_cl_mode / eng_cl_value are the write network's
    // per-stage controls, from the engine's walker state. No waiver: every
    // signal in this group is referenced in both parameter builds (the client
    // select folds to a constant when the dedicated form is built).
    // INPUT-CONTRACT REMARK: a row presented here LANDS on the bank write ports
    // two cycles later — the write network's pipeline depth. The engine
    // serializes itself by grant, so nothing here needs to know that, but a
    // reader of the bank ports does.
    input  logic                                              eng_cl_en,
    input  logic [smem_pkg::BANKS*smem_pkg::WREC_W-1:0]       eng_cl_rec,
    input  logic [smem_pkg::BANK_SEL_W-1:0]                   eng_cl_mode,
    input  logic [smem_pkg::BANK_SEL_W-1:0]                   eng_cl_value,
    // Dedicated group (ENG_WRITE_CLIENT = 0): eng_wr_addr is the byte base of
    // one bank-row group; eng_wr_mask carries the per-word valids and
    // eng_wr_data the words, bank b at [b*32 +: 32].
    // UNUSEDSIGNAL waiver, this group only: the client build leaves all four
    // unread (its generate arm is not elaborated), and the dedicated build
    // still discards eng_wr_addr's low ROW_LSB bits (the within-row offset the
    // row decode drops, as on strm_rd_addr).
    /* verilator lint_off UNUSEDSIGNAL */
    input  logic                                              eng_wr_en,
    input  logic [smem_pkg::ADDR_W-1:0]                       eng_wr_addr,
    input  logic [smem_pkg::BANKS-1:0]                        eng_wr_mask,
    input  logic [smem_pkg::BANK_ROW_BITS-1:0]                eng_wr_data,
    /* verilator lint_on UNUSEDSIGNAL */
    input  logic                                              eng_owned_q,
    input  logic                                              eng_acquire,
    output logic                                              eng_wr_port_busy_q,

    // ---- completion accounting out (REGISTERED forward) -------------------
    // `completions_q` is a free-running count of COMPLETED SIMT shared-memory
    // operations, one per operation, incremented on exactly the events that
    // free `busy_q`: a consumed SHLD writeback (`wb_valid_q && wb_take`), an
    // x0-destined SHLD's drop, and a finished SHST (the latter two are
    // `drain_done && !wb_expected`). Those are the three sites the sim's
    // `SharedMemoryUnit::completions_total_` counts, at the same points in the
    // same access. The two arms are mutually exclusive — a take is strictly
    // later than its own access's `drain_done`, and the unit holds one access
    // at a time — so the counter never owes two in a cycle.
    //
    // It WRAPS: §4.3's SHLD reserved-writeback gate, which tests
    // (its own issued total == this) for a shared path that is empty, must
    // subtract modularly. The width is one bit above the FIFO's occupancy
    // width, twice the depth-plus-one, which the in-flight population (the
    // queue plus the one access in the unit) stays well inside.
    output logic [$clog2(smem_pkg::FIFO_DEPTH+1):0]           completions_q,

    // ---- BARRIER-release visibility (spec §5.7 Synchronization) -----------
    // REGISTERED: no SIMT store is queued, draining, or still in flight inside
    // the write network's pipe on its way to the bank ports. The
    // §5.7 RTL note makes barrier release conditional on this; the AND into the
    // release belongs to the scheduler. Deliberately CONSERVATIVE — any queued
    // entry counts as not-quiescent, because the in-order FIFO can hide stores
    // behind a blocked load head.
    output logic                                              store_path_quiescent_q
);

    localparam int LANES      = smem_pkg::LANES;           // 32
    localparam int BANKS      = smem_pkg::BANKS;           // 16
    localparam int PHASES     = smem_pkg::PHASES;          // 2
    localparam int WORD_W     = smem_pkg::WORD_W;          // 32
    localparam int WIDX_W     = smem_pkg::WORD_IDX_W;      // 30
    localparam int ROW_W      = smem_pkg::BANK_ROW_W;      // 9
    localparam int SEL_W      = smem_pkg::BANK_SEL_W;      // 4
    localparam int LANE_W     = smem_pkg::LANE_W;          // 5
    localparam int ADDR_W     = smem_pkg::ADDR_W;          // 15
    localparam int WARP_W     = smem_pkg::WARP_W;          // 3
    localparam int DEST_W     = smem_pkg::DEST_W;          // 5
    localparam int ENTRY_W    = smem_pkg::FIFO_ENTRY_W;    // 2089
    localparam int FIFO_D     = smem_pkg::FIFO_DEPTH;      // 4
    localparam int STAGES     = smem_pkg::NET_STAGES;      // 4
    localparam int CTRL_W     = smem_pkg::ROUTE_CTRL_W;    // 29
    localparam int WREC_W     = smem_pkg::WREC_W;          // 42
    localparam int WREC_ROW   = smem_pkg::WREC_ROW_LSB;    // 32
    localparam int WREC_DATA  = smem_pkg::WREC_DATA_LSB;   // 0
    localparam int WREC_VALID = smem_pkg::WREC_VALID_BIT;  // 41

    // Word-index split at the scratchpad boundary (one home: smem_pkg, next
    // to OOB_BYTES).
    localparam int WORD_IN_W  = smem_pkg::WORD_IN_W;       // 13
    localparam int WORD_OOB_W = smem_pkg::WORD_OOB_W;      // 17
    // Bank-row field of a scratchpad byte address: addr[ADDR_W-1 -: ROW_W].
    localparam int ROW_LSB    = ADDR_W - ROW_W;            // 6

    // ---- the two networks' pipeline cuts ------------------------------------
    // INPUT_REG places a register row BEFORE butterfly stage 0 and bit k of the
    // mask places one AFTER stage k, so the latency each network adds is the
    // input rank plus the population count of its mask — every schedule
    // constant below DERIVES from these four, and moving a cut cannot silently
    // desynchronize the ranks that track it.
    localparam bit          WNET_INPUT_REG = 1'b1;
    localparam int unsigned WNET_PIPE_MASK = 32'b0100;
    localparam bit          RNET_INPUT_REG = 1'b0;
    localparam int unsigned RNET_PIPE_MASK = 32'b0010;

    // Population count as a constant function: $countones is rejected by the
    // Quartus synthesis frontend even in constant context, and an elaboration
    // constant must be legal on both authorities.
    function automatic int unsigned f_mask_ones(input logic [31:0] mask);
        f_mask_ones = 0;
        for (int i = 0; i < 32; i++) begin
            f_mask_ones += {31'b0, mask[i]};
        end
    endfunction

    localparam int WNET_LAT =
        int'(WNET_INPUT_REG) + int'(f_mask_ones(WNET_PIPE_MASK));  // 2
    localparam int RNET_LAT =
        int'(RNET_INPUT_REG) + int'(f_mask_ones(RNET_PIPE_MASK));  // 1

    // The sidecar's two mirror pointers wrap on their own width, so the queue
    // depth must be a power of two for a mirror to track the FIFO's slot
    // identities.
    localparam int SC_PTR_W = $clog2(FIFO_D);              // 2

    localparam logic [SC_PTR_W-1:0] SC_PTR_ONE =
        {{(SC_PTR_W-1){1'b0}}, 1'b1};

    // The completion counter's width: one bit above the FIFO's occupancy
    // width, the wrapping-counter idiom this tree exports in-flight arithmetic
    // through (see the port list).
    localparam int COMP_W = $clog2(FIFO_D + 1) + 1;         // 4

    localparam logic [COMP_W-1:0] COMP_ONE =
        {{(COMP_W-1){1'b0}}, 1'b1};

    // Static assert idiom: an instance of a module that does not exist, so a
    // violated guard fails elaboration under the assertion's NAME (Verilator
    // MODMISSING, Quartus error 12006) and costs nothing when it holds.
    //   - The phase sequencer partitions the lanes into equal BANKS-wide
    //     phases, so BANKS must divide LANES.
    //   - The networks are 2**STAGES positions wide, which must be the bank
    //     count.
    //   - The read cut's alignment rank (cap2_*_q) is ONE rank, so the read
    //     network must add exactly one cycle.
    //   - A presented store record lands on the bank write ports TWO cycles
    //     later — the engine write client's stated contract and the width the
    //     store-landing shadow is built at — so the write network's flight must
    //     be exactly two whichever cut positions realize it.
    genvar gl;
    genvar gb;
    genvar gp;
    genvar gs;
    generate
    if ((LANES % BANKS) != 0) begin : g_phase_guard
        smem_unit_lanes_must_be_a_multiple_of_banks u_static_assert ();
    end
    if (BANKS != (1 << SEL_W)) begin : g_net_guard
        smem_unit_banks_must_be_a_power_of_two u_static_assert ();
    end
    if (RNET_LAT != 1) begin : g_rnet_guard
        smem_unit_read_net_must_have_exactly_one_cut u_static_assert ();
    end
    if (WNET_LAT != 2) begin : g_wnet_guard
        smem_unit_write_net_must_have_two_cycles_of_flight u_static_assert ();
    end
    if (FIFO_D != (1 << SC_PTR_W)) begin : g_depth_guard
        smem_unit_fifo_depth_must_be_a_power_of_two u_static_assert ();
    end
    endgenerate

    // =====================================================================
    // The routability detector, at the queue's INPUT
    // =====================================================================
    // The verdict is computed once per access, at the push, so nothing in the
    // bank-access path waits on this cone. It lives in its own module so it can
    // migrate to the real AGU stage when one exists.
    //
    // ITS ENDPOINT IS THE WHOLE POINT. The detector's disagreement folds read
    // 32 lane addresses and an active mask, and one period is all they get, so
    // where they LAND decides whether the path closes: the fold cone ends at
    // the INTERMEDIATE rank below — ROUTE_PARTIAL_W flops the fitter can place
    // against the reductions that drive them — and not at a field of the
    // 4 x 2,089 b queue ring, whose write-data bits fan out across the 105
    // memory LABs the ring is spread over. The few gates that turn the folds
    // into a verdict then run on the SIDECAR'S ARM CYCLE, in the slack the
    // admission distance already contained.
    logic [LANES*WIDX_W-1:0] push_lane_word;

    generate
    for (gl = 0; gl < LANES; gl++) begin : g_push_word
        assign push_lane_word[gl*WIDX_W +: WIDX_W] =
            fifo_entry.lane_addr[gl*WORD_W + 2 +: WIDX_W];
    end
    endgenerate

    smem_pkg::smem_route_partial_t push_partial;

    smem_route_detect u_detect (
        .active   (fifo_entry.active_mask),
        .lane_word(push_lane_word),
        .partial  (push_partial)
    );

    // =====================================================================
    // SIMT decoupling FIFO (spec §5.7's second AGU FIFO)
    // =====================================================================
    // The queue carries the BARE entry: the verdict travels beside it, in the
    // sidecar below, so the detector's cone never has to reach these slots.
    //
    // STORAGE FORM. The ring is one prim_ram_mlab of ceil(2089/20) = 105
    // memory LABs, each holding FIFO_D = 4 of its 32 rows; the head is the
    // only slot standing in flops. The ring is read at the slot behind the
    // head (a register) on every cycle, and the head LOADS from that read on a
    // pop at occupancy >= 2, from push_data when the push becomes the head
    // (an empty queue, or a head popped this cycle with nothing behind it),
    // and HOLDS otherwise -- so the pop steers only the head's enable, never
    // the LUTRAM address. A record this wide at a depth this shallow is
    // exactly the shape LUTRAM prices well and a flop file does not.
    logic               fifo_pop;
    logic               fifo_head_valid_q;
    logic [ENTRY_W-1:0] fifo_head_data_q;

    // UNUSEDSIGNAL waiver: fifo_mlab's free-running push counter serves
    // producers that compute in-flight totals; this unit gates on size_q and
    // full_q alone. Its low SC_PTR_W bits are also the sidecar's write pointer,
    // which is a cross-check on that mirror rather than a second copy of it.
    /* verilator lint_off UNUSEDSIGNAL */
    logic [$clog2(FIFO_D+1):0] fifo_pushes_q;
    /* verilator lint_on UNUSEDSIGNAL */

    // FIFO_EN_REPL: the head-capture replication this queue asks for
    // (fifo_mlab's physical-only knob, behaviorally invisible at any value).
    // The arithmetic that picks it: the head register is ENTRY_W = 2,089 bits
    // and two nets steer every one of them -- the capture enable (a bypass or
    // a promote this cycle) and the arm select (push_data against the ring's
    // read) -- a routing tail with almost no logic depth in it. Eight bands
    // split the head into that many equal-as-possible slices, each with its
    // own copy of both cones off three registered occupancy predicates of its
    // own, so each net drives ~261 loads instead of 2,089: the range the
    // fitter routes locally, and the width at which this family stops
    // leading the whole-SM Fmax census. Cost: three flops and two LUTs per
    // band.
    localparam int FIFO_EN_REPL = 8;

    fifo_mlab #(
        .WIDTH  (ENTRY_W),
        .DEPTH  (FIFO_D),
        .EN_REPL(FIFO_EN_REPL)
    ) u_simt_fifo (
        .clk         (clk),
        .rst_n       (rst_n),
        .push        (fifo_push),
        .push_data   (fifo_entry),
        .head_valid_q(fifo_head_valid_q),
        .head_data_q (fifo_head_data_q),
        .full_q      (fifo_full_q),
        .size_q      (fifo_size_q),
        .pushes_q    (fifo_pushes_q),
        .pop         (fifo_pop),
        // The freeze exemption in one line: this unit has no tick enable, so
        // the queue it owns has none either.
        .stall       (1'b0)
    );

    // UNUSEDSIGNAL waiver: the low two bits of each lane address are the
    // sub-word offset spec §5.7 masks away — head_lane_word slices from bit 2.
    /* verilator lint_off UNUSEDSIGNAL */
    smem_pkg::smem_fifo_entry_t head_entry;
    /* verilator lint_on UNUSEDSIGNAL */
    assign head_entry = fifo_head_data_q;

    // =====================================================================
    // The verdict SIDECAR
    // =====================================================================
    // One smem_route_ctrl_t per queue slot, written on the ARM cycle — one
    // cycle after the push, from the detector's committed folds — into a small
    // bank of flops the fitter can place beside the queue's read mux, which is
    // what the wide queue array could not give it.
    //
    // THE DETECTOR'S CONE AND THE VERDICT ARE ON OPPOSITE SIDES OF A RANK.
    // det_part_q captures smem_route_detect's reductions at the PUSH edge,
    // right where they are computed; the verdict combine and the slot write
    // both happen on the ARM cycle that follows. The combine is a handful of
    // gate levels — an AND plus a NOR over SEL_W bits, a NOR over the
    // PHASES x WORD_HI_W raw row folds, and the direction select — so the arm
    // cycle carries almost nothing and the push cycle carries only the 32-lane
    // reductions.
    //
    // THE ENTRY'S DIRECTION RIDES THE DET RANK (det_is_load_q) rather than
    // being re-read from the queue: fifo_mlab exposes its HEAD alone, and the
    // slot being armed is not in general the head, so the pushed entry's
    // is_load bit has no other reader-visible source on the arm cycle.
    //
    // BACK-TO-BACK PUSHES CANNOT CROSS. The det rank is written on push and
    // read only on the arm cycle, and sc_arm_q is exactly fifo_push delayed
    // one cycle, so the read is always one cycle behind the write that fed it.
    // Push A at t commits its folds at the t edge; the arm cycle t+1 combines
    // the values committed at t. A push B on that same cycle t+1 commits ITS
    // folds at the t+1 edge — after A's combine has been sampled into A's
    // slot — and is combined in turn at t+2 under sc_arm_slot_q, which was
    // loaded with B's own write pointer at the t+1 edge. One entry per arm
    // cycle, one arm cycle per push, and no push can overwrite intermediates
    // still owed a combine.
    //
    // THE MIRROR POINTERS. The sidecar is addressed by its own pair of
    // counters rather than by shifting alongside the queue: sc_wr_ptr_q
    // advances on every push, sc_rd_ptr_q on every pop. The invariant that
    // makes that sound is fifo_mlab's: the queue is strictly in-order and a pop
    // never moves its write side, so the k-th push and the k-th pop name the
    // same slot on both sides and the mirrors cannot drift. (fifo_pushes_q's
    // low bits are sc_wr_ptr_q, available as a cross-check.) A push targets
    // sc_wr_ptr_q = sc_rd_ptr_q + size, which is an occupied slot only at
    // size == FIFO_D — where the push is illegal anyway.
    //
    // THE READY BIT IS SET BY THE SLOT WRITE, at the arm cycle's edge, so a
    // slot is poppable at push + 2 rather than push + 1 — the same admission
    // distance the trailing-ready arrangement had, now spent on the detector
    // split instead of on announcing a verdict that was already standing. The
    // pop gate still reads settled state and never the edge a fold is landing
    // on, and nothing downstream of the pop moves.
    //
    // THE SLOTS ARE ONE FLAT VECTOR, NOT AN UNPACKED ARRAY, and the shape is
    // load-bearing rather than stylistic: an unpacked array written at a
    // VARIABLE index is the memory-inference pattern, and Quartus takes it —
    // 4 x 29 b of routing controls become a block RAM, which is both a rule-2
    // violation and a read port this datapath cannot use. Written as a packed
    // vector with a decoded write enable per slot, the same storage is 116
    // flops with a 4:1 read mux, which is what it has to be. The det rank adds
    // ROUTE_PARTIAL_W + 1 = 85 flops beside the detector, the whole cost of
    // the split.
    logic [FIFO_D*CTRL_W-1:0] sc_ctrl_q;
    logic [FIFO_D-1:0]        sc_ready_q;
    logic [SC_PTR_W-1:0]      sc_wr_ptr_q;
    logic [SC_PTR_W-1:0]      sc_rd_ptr_q;
    logic                     sc_arm_q;
    logic [SC_PTR_W-1:0]      sc_arm_slot_q;

    // The detector's committed intermediates and the armed entry's direction.
    smem_pkg::smem_route_partial_t det_part_q;
    logic                          det_is_load_q;

    // The arm cycle's combine: the verdict, and the queued form of the
    // controls. Every term reads det_part_q alone.
    logic arm_routable;
    logic arm_row_uniform;
    logic arm_fast_load;
    logic arm_fast_store;

    assign arm_routable    = ((det_part_q.t_dis & det_part_q.bank_dis) == '0);
    // The per-phase row folds arrive RAW, one bit per high-word bit per phase:
    // collapsing them is a PHASES x WORD_HI_W OR tree, two gate levels, and it
    // belongs on this side of the rank rather than on the detector's 32-lane
    // reductions.
    assign arm_row_uniform = (det_part_q.hi_dis == '0);
    assign arm_fast_load   = arm_routable && arm_row_uniform;
    // A store's bijective arm: all-XOR, so no bit forces and colliding lanes
    // can only be cross-phase. Otherwise the load condition.
    assign arm_fast_store  = (det_part_q.t_dis == '0) || arm_fast_load;

    // The queued form: the entry's direction picks which verdict the drain
    // will read, and mode is the t disagreement mask verbatim (XOR is
    // preferred wherever both control families would work).
    smem_pkg::smem_route_ctrl_t arm_ctrl;
    always_comb begin
        arm_ctrl.fast       = det_is_load_q ? arm_fast_load : arm_fast_store;
        arm_ctrl.mode       = det_part_q.t_dis;
        arm_ctrl.value      = det_part_q.value;
        arm_ctrl.shared_row = det_part_q.shared_row;
        arm_ctrl.shared_oob = det_part_q.shared_oob;
    end

    logic [CTRL_W-1:0]          head_ctrl_bits;
    smem_pkg::smem_route_ctrl_t head_ctrl;
    assign head_ctrl = head_ctrl_bits;

    // The explicit read mux: slot 0 is the default arm, every other slot one
    // equality against the read pointer.
    always_comb begin
        head_ctrl_bits = sc_ctrl_q[0 +: CTRL_W];
        for (int s = 1; s < FIFO_D; s++) begin
            if (sc_rd_ptr_q == s[SC_PTR_W-1:0]) begin
                head_ctrl_bits = sc_ctrl_q[s*CTRL_W +: CTRL_W];
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sc_ready_q  <= '0;
            sc_wr_ptr_q <= '0;
            sc_rd_ptr_q <= '0;
            sc_arm_q    <= 1'b0;
        end else begin
            sc_arm_q <= fifo_push;
            if (fifo_push) begin
                sc_wr_ptr_q <= sc_wr_ptr_q + SC_PTR_ONE;
            end
            if (fifo_pop) begin
                sc_rd_ptr_q <= sc_rd_ptr_q + SC_PTR_ONE;
            end
            // The set and the clear cannot name one slot: a slot is cleared
            // only by the pop that consumes it, and a pop requires the slot to
            // be ready already, which the slot being armed is not.
            if (sc_arm_q) begin
                sc_ready_q[sc_arm_slot_q] <= 1'b1;
            end
            if (fifo_pop) begin
                sc_ready_q[sc_rd_ptr_q] <= 1'b0;
            end
        end
    end

    // The per-slot decoded write, on the ARM cycle and under the arm slot —
    // the same edge that sets the slot's ready bit above. no-reset: slot s is
    // consumed only while sc_ready_q[s] (reset) is set.
    generate
    for (gs = 0; gs < FIFO_D; gs++) begin : g_sc_slot
        localparam int unsigned SLOT = gs;
        always_ff @(posedge clk) begin
            if (sc_arm_q && (sc_arm_slot_q == SLOT[SC_PTR_W-1:0])) begin
                sc_ctrl_q[gs*CTRL_W +: CTRL_W] <= arm_ctrl;
            end
        end
    end
    endgenerate

    // The detector rank and the slot it is destined for, both written on the
    // push edge. no-reset: each is read only under sc_arm_q (reset).
    always_ff @(posedge clk) begin
        if (fifo_push) begin
            det_part_q    <= push_partial;
            det_is_load_q <= fifo_entry.is_load;
            sc_arm_slot_q <= sc_wr_ptr_q;
        end
    end

    // Lane word indices of the head entry: addr[31:2], the masking made
    // structural.
    logic [LANES*WIDX_W-1:0] head_lane_word;

    generate
    for (gl = 0; gl < LANES; gl++) begin : g_head_word
        assign head_lane_word[gl*WIDX_W +: WIDX_W] =
            head_entry.lane_addr[gl*WORD_W + 2 +: WIDX_W];
    end
    endgenerate

    // =====================================================================
    // Pop gate (spec §5.7's two ownership windows)
    // =====================================================================
    logic busy_q;
    logic pop_allowed;

    assign pop_allowed = head_entry.is_load ? !(strm_owned_q || strm_acquire)
                                            : !(eng_owned_q  || eng_acquire);
    // The sidecar term is the admission gate: the head's controls must have
    // been standing for a cycle before the pop that loads them.
    assign fifo_pop    = fifo_head_valid_q && sc_ready_q[sc_rd_ptr_q] &&
                         !busy_q && pop_allowed;

    // =====================================================================
    // Pending access (the single in-flight entry)
    // =====================================================================
    logic                       pend_is_load_q;
    logic [WARP_W-1:0]          pend_warp_q;
    logic [DEST_W-1:0]          pend_dest_q;
    logic [LANES*WIDX_W-1:0]    pend_word_q;
    logic [LANES*WORD_W-1:0]    pend_st_q;
    smem_pkg::smem_route_ctrl_t pend_ctrl_q;
    logic [LANES-1:0]           residual_q;

    // The head verdict's direction-selected fast bit, ANDed with the direction
    // and registered AT THE POP. Nothing on a bank port or a network input may
    // read the residual's 32-input OR fold: a fast access issues in exactly
    // PHASES consecutive cycles, and these two bits plus pop_phase_q name them
    // out of flops alone.
    logic pend_fast_load_q;
    logic pend_fast_store_q;

    // ---- the LANE-PHASE sequencer ------------------------------------------
    // A one-hot shift register launched by the pop: bit p is high exactly p+1
    // cycles after a pop, which is phase p's service cycle. It shifts on EVERY
    // pop, fast or slow, and every consumer qualifies it with a pop-registered
    // fast bit, so the stray upper pulses during a slow access's first election
    // are dead. No access can alias another's: one pop per occupancy and the
    // minimum occupancy exceeds PHASES.
    logic [PHASES-1:0] pop_phase_q;
    logic [PHASES-1:0] pop_phase_d;

    generate
    if (PHASES == 1) begin : g_phase_single
        assign pop_phase_d = fifo_pop;
    end else begin : g_phase_shift
        assign pop_phase_d = {pop_phase_q[PHASES-2:0], fifo_pop};
    end
    endgenerate

    // The pop-registered qualifier — an alias of phase 0's strobe: a
    // zero-logic bit-select of a committed register, which is what the
    // result bank's clear reads.
    logic just_popped_q;
    assign just_popped_q = pop_phase_q[0];

    // Any service cycle of a fast access, and the LAST one — a 2-flop OR and a
    // bit-select respectively.
    logic fast_any_issue;
    logic fast_last_phase;
    assign fast_any_issue  = (pop_phase_q != '0);
    assign fast_last_phase = pop_phase_q[PHASES-1];

    // One phase's lane slice as a 32-bit mask: the lanes phase p presents.
    logic [LANES-1:0] phase_lane_mask;
    always_comb begin
        for (int p = 0; p < PHASES; p++) begin
            phase_lane_mask[p*BANKS +: BANKS] = {BANKS{pop_phase_q[p]}};
        end
    end

    // Per-lane range verdict of the pending entry, stable for the whole access.
    logic [LANES-1:0] lane_oob;

    generate
    for (gl = 0; gl < LANES; gl++) begin : g_lane_view
        assign lane_oob[gl] =
            (pend_word_q[gl*WIDX_W + WORD_IN_W +: WORD_OOB_W] != '0);
    end
    endgenerate

    // =====================================================================
    // Service step
    // =====================================================================
    // The residual is non-empty across exactly the window an access is still
    // serving, so it needs no busy_q qualifier. It sequences the ELECTIONS;
    // nothing that reaches a bank port or a network input reads this fold.
    logic service_active;
    logic fast;
    assign service_active = (residual_q != '0);
    assign fast           = pend_ctrl_q.fast;

    // Any service cycle of a FAST access, out of flops alone: the PHASES cycles
    // after its pop.
    logic fast_service;
    assign fast_service = fast && fast_any_issue;

    // ---- the TWO-CYCLE election ---------------------------------------------
    // The drain cell's gather and serve cones cannot share one period, so the
    // leader word is registered between them: E1 gathers and registers, E2
    // serves against the registered word and updates the residual. E1 for the
    // next word cannot run until E2 has updated the residual, so elections run
    // at exactly two cycles each with no overlap.
    logic              lw_valid_q;
    logic [WIDX_W-1:0] lw_word_q;
    logic              lw_oob_q;

    logic slow_active;
    logic elect_gather;
    logic elect_serve;
    assign slow_active  = service_active && !fast;
    assign elect_gather = slow_active && !lw_valid_q;
    assign elect_serve  = lw_valid_q;

    logic [WIDX_W-1:0] gather_word;
    logic              gather_oob;
    logic [LANES-1:0]  drain_serve;

    smem_serial_drain u_drain (
        .residual   (residual_q),
        .lane_word  (pend_word_q),
        .lane_oob   (lane_oob),
        .leader_word(gather_word),
        .leader_oob (gather_oob),
        .lw_word    (lw_word_q),
        .serve      (drain_serve)
    );

    // The elected word's routing, sliced off the REGISTERED leader word: a word
    // index's low bits ARE its bank and its row, which is why the drain cell
    // hands back the word alone.
    logic [SEL_W-1:0] lw_bank;
    logic [ROW_W-1:0] lw_row;
    assign lw_bank = lw_word_q[SEL_W-1:0];
    assign lw_row  = lw_word_q[SEL_W +: ROW_W];

    logic [BANKS-1:0] lw_bank_oh;
    always_comb begin
        lw_bank_oh          = '0;
        lw_bank_oh[lw_bank] = 1'b1;
    end

    // ---- the slow path's DELIVERY RANKS -------------------------------------
    // Neither election half may reach the banks in its own cycle, and neither
    // may anything folded on top of one. RANK 1 registers the election's
    // result at the E2 edge; RANK 2 registers the folds that read rank 1, and
    // rank 2 is the cycle the banks are touched. So the bank cone is
    // registers -> write network -> banks, the same shape as the fast store's,
    // and the serve cone ends at rank 1's flops.
    //
    // The fast path never runs an election and keeps its per-phase service
    // cycles. A slow election is PHASE-AGNOSTIC by construction: it serves one
    // DISTINCT WORD, and the lanes holding that word may straddle the phase
    // boundary — all of them retire in the one slow cycle, which is exactly the
    // sim's word-serial model.
    logic             dlv_valid_q;
    logic [LANES-1:0] dlv_serve_q;
    logic [SEL_W-1:0] dlv_bank_q;
    logic [BANKS-1:0] dlv_bank_oh_q;
    logic [ROW_W-1:0] dlv_row_q;
    logic             dlv_oob_q;
    // The residual this election leaves behind, registered off the residual
    // update's own cone (which closes) rather than recomputed a rank later.
    logic [LANES-1:0] dlv_rem_q;

    logic             dlv2_valid_q;
    logic             dlv2_last_q;
    logic [LANES-1:0] dlv2_serve_q;
    logic [SEL_W-1:0] dlv2_bank_q;
    logic [BANKS-1:0] dlv2_bank_oh_q;
    logic [ROW_W-1:0] dlv2_row_q;
    logic             dlv2_oob_q;
    // The write side's three views of the duplicate-word winner: the all-XOR
    // routing value that lands it on the elected bank, the NETWORK POSITION
    // one-hot that makes its record the only valid one entering the network,
    // and the PHASE one-hot that tells the record build which lane to read the
    // winner's data and row from.
    logic [SEL_W-1:0]  dlv2_wxor_q;
    logic [BANKS-1:0]  dlv2_win_pos_oh_q;
    logic [PHASES-1:0] dlv2_win_ph_oh_q;

    // ---- the duplicate-word store winner, as a balanced tree ----------------
    // The highest-indexed served lane. Every lane served in a step addresses
    // the same location and only their data differs, and the functional model
    // applies a warp's stores in ASCENDING lane order, so the last write
    // standing is the highest-indexed served lane. The tree spans ALL 32 lanes,
    // not one phase's 16: a slow election is phase-agnostic, so the winner may
    // sit in either half and its INDEX IS A LANE INDEX — LANE_W wide, not
    // SEL_W. Narrowing it to the bank-select width would fold lanes 16..31 onto
    // 0..15 and elect the wrong lane's data.
    //
    // The shape is load-bearing, not incidental: a linear 32-iteration sweep
    // over the mask does not make the period. This is a log-depth fold —
    // LANE_W levels of {any, index} pairs, each level preferring its HIGH child
    // — and it runs off rank 1's registered serve mask, a full cycle away from
    // the election that produced it.
    localparam int WIN_NODES = 2*LANES - 1;
    logic [WIN_NODES-2:0]        win_any;   // the root's `any` has no reader
    logic [WIN_NODES*LANE_W-1:0] win_idx;

    genvar gv;
    genvar gn;
    generate
    for (gv = 0; gv <= LANE_W; gv++) begin : g_win
        // Level gv holds LANES >> gv nodes; the levels pack ascending into one
        // flat vector, so level gv starts at 2*LANES - (LANES >> (gv-1)).
        localparam int NODES = LANES >> gv;
        localparam int BASE  = (gv == 0) ? 0 : (2*LANES - (LANES >> (gv-1)));
        localparam int PREV  = (gv <= 1) ? 0 : (2*LANES - (LANES >> (gv-2)));

        for (gn = 0; gn < NODES; gn++) begin : g_node
            if (gv == 0) begin : g_leaf
                localparam int unsigned LEAF = gn;
                assign win_any[BASE+gn] = dlv_serve_q[gn];
                assign win_idx[(BASE+gn)*LANE_W +: LANE_W] = LEAF[LANE_W-1:0];
            end else begin : g_fold
                assign win_idx[(BASE+gn)*LANE_W +: LANE_W] =
                    win_any[PREV + 2*gn + 1]
                        ? win_idx[(PREV + 2*gn + 1)*LANE_W +: LANE_W]
                        : win_idx[(PREV + 2*gn)*LANE_W +: LANE_W];
                if (gv < LANE_W) begin : g_any
                    assign win_any[BASE+gn] = win_any[PREV + 2*gn + 1] |
                                              win_any[PREV + 2*gn];
                end
            end
        end
    end
    endgenerate

    logic [LANE_W-1:0] dlv_winner;
    logic [LANES-1:0]  dlv_win_oh;
    assign dlv_winner = win_idx[(WIN_NODES-1)*LANE_W +: LANE_W];

    always_comb begin
        dlv_win_oh             = '0;
        dlv_win_oh[dlv_winner] = 1'b1;
    end

    // The winner's lane one-hot, split into the two coordinates the datapath
    // actually uses. Both folds are exact because dlv_win_oh is one-hot: the
    // position is the winner's lane modulo BANKS, the phase its lane divided by
    // BANKS, and no other bit can contribute a one.
    logic [BANKS-1:0]  dlv_win_pos_oh;
    logic [PHASES-1:0] dlv_win_ph_oh;

    generate
    for (gb = 0; gb < BANKS; gb++) begin : g_win_pos
        logic [PHASES-1:0] pos_col;
        for (gp = 0; gp < PHASES; gp++) begin : g_win_pos_ph
            assign pos_col[gp] = dlv_win_oh[gp*BANKS + gb];
        end
        assign dlv_win_pos_oh[gb] = |pos_col;
    end
    for (gp = 0; gp < PHASES; gp++) begin : g_win_ph
        assign dlv_win_ph_oh[gp] = |dlv_win_oh[gp*BANKS +: BANKS];
    end
    endgenerate

    // =====================================================================
    // Bank array and its two port muxes
    // =====================================================================
    logic [BANKS-1:0]        bank_rd_en;
    logic [ROW_W-1:0]        bank_rd_row;
    logic [BANKS*WORD_W-1:0] bank_rd_data_q;
    logic [BANKS-1:0]        bank_wr_en;
    logic [BANKS*ROW_W-1:0]  bank_wr_row;
    logic [BANKS*WORD_W-1:0] bank_wr_data;

    logic [ROW_W-1:0] strm_row;
    assign strm_row = strm_rd_addr[ROW_LSB +: ROW_W];

    // ---- read side ---------------------------------------------------------
    // One shared row and a set of enables: a fast load reads THE PHASE'S row on
    // every bank (the per-phase row-uniformity its fast verdict required) on
    // each of its service cycles, so consecutive phases may name different
    // rows; a slow load reads the elected bank alone in delivery RANK 2, off
    // registers two cycles clear of the election; an out-of-range word enables
    // nothing. The two issue windows cannot overlap — a fast access never arms
    // the delivery ranks.
    //
    // EVERY TERM ON THIS ENABLE IS A FLOP. The fast arm reads the pop-registered
    // direction-and-fast bit, the sidecar-registered per-phase row/range fields
    // and the one-hot phase strobe — an AND-OR over registers, never the
    // residual fold; the slow arm reads rank 2 alone.
    logic             fast_load_issue;
    logic             slow_load_issue;
    logic [BANKS-1:0] simt_rd_en;
    logic [ROW_W-1:0] simt_rd_row;

    // The phase's row and range verdict, selected AND-OR style against the
    // one-hot phase strobe. Off a fast access's service window the selection is
    // don't-care: no enable is asserted and no capture strobe follows.
    logic [ROW_W-1:0] fast_rd_row;
    logic             fast_rd_oob;
    always_comb begin
        fast_rd_row = '0;
        fast_rd_oob = 1'b0;
        for (int p = 0; p < PHASES; p++) begin
            fast_rd_row |= {ROW_W{pop_phase_q[p]}} &
                           pend_ctrl_q.shared_row[p*ROW_W +: ROW_W];
            fast_rd_oob |= pop_phase_q[p] & pend_ctrl_q.shared_oob[p];
        end
    end

    assign fast_load_issue = pend_fast_load_q && fast_any_issue;
    assign slow_load_issue = dlv2_valid_q && pend_is_load_q;
    assign simt_rd_en =
        fast_load_issue ? {BANKS{!fast_rd_oob}}
      : slow_load_issue ? (dlv2_bank_oh_q & {BANKS{!dlv2_oob_q}})
                        : '0;
    assign simt_rd_row  = fast ? fast_rd_row : dlv2_row_q;

    // 2:1 selects, not arbiters: the two sources of each port are exclusive by
    // protocol (see the header). A streamer read spans all banks at one row.
    assign bank_rd_en  = strm_rd_en ? {BANKS{1'b1}} : simt_rd_en;
    assign bank_rd_row = strm_rd_en ? strm_row      : simt_rd_row;

    // ---- the read network --------------------------------------------------
    // Fed on capture cycles, one behind each bank access. A fast load uses
    // the access's own controls, which deliver the word of the bank a phase's
    // lane l addresses to network position l & (BANKS-1); a slow load forces
    // every stage, which broadcasts the elected bank's word to every position —
    // the free merge that retires every same-word lane at once, whichever phase
    // it sits in.
    logic [STAGES-1:0]       rnet_mode;
    logic [STAGES-1:0]       rnet_value;
    logic [BANKS*WORD_W-1:0] rnet_out;
    logic [SEL_W-1:0]        cap_bank_q;

    assign rnet_mode  = fast ? pend_ctrl_q.mode  : {STAGES{1'b1}};
    assign rnet_value = fast ? pend_ctrl_q.value : cap_bank_q;

    // ONE register row, and no INPUT rank: the routed hops from the bank
    // columns into the result slots are more than one period, but the front
    // segment starts at the bank output registers with NO input logic at all,
    // so there is nothing for an input rank to shorten and the extra stage
    // belongs on the segment that ends in the result-slot gather enables — the
    // cut sits after stage 1 rather than at the midpoint for that reason. This
    // is the write side's mirror image: there the record build owns the input
    // segment, here the input segment is empty. The controls
    // travel with their payload, so each captured step is routed by the bank
    // IT elected however many steps are in flight behind it. The routed word
    // lands one cycle after the bank presented it, and cap2_*_q below is the
    // matching alignment rank.
    butterfly_net #(
        .WIDTH    (WORD_W),
        .STAGES   (STAGES),
        .MERGE    (1'b0),
        .VALID_BIT(0),
        .INPUT_REG(RNET_INPUT_REG),
        .PIPE_MASK(RNET_PIPE_MASK)
    ) u_read_net (
        .clk       (clk),
        .in_data   (bank_rd_data_q),
        .ctrl_mode (rnet_mode),
        .ctrl_value(rnet_value),
        .out_data  (rnet_out)
    );

    // ---- the write network -------------------------------------------------
    // One record per NETWORK POSITION: the store word of the lane presented at
    // that position, the row it targets, and a valid bit that is what drops an
    // inactive, unserved or out-of-range lane. A fast store uses the access's
    // own controls (rows differ per lane and each bank takes its record's row)
    // on each of its per-phase service cycles; a slow store presents once, in
    // delivery RANK 2, all-XOR with the registered value winner ^ elected
    // bank — the s = l ^ b routing that lands the winning lane's record on the
    // elected bank, exact at position width because
    // ((w & (BANKS-1)) ^ bank) == ((w ^ bank) & (BANKS-1)).
    //
    // THE PHASE MUX IS THE INPUT SEGMENT. Position s carries lane p*BANKS + s
    // for the phase p currently selected: pop_phase_q on a fast store, the
    // winner's own phase on a slow one (the winner may sit in either half — see
    // the winner tree above). It is one AND-OR rank ahead of the engine's 2:1
    // select, and the two of them are ALL the network's input segment carries:
    // the segment runs pending flops -> phase mux -> engine mux -> the input
    // register rank, with stage 0 on the far side of it.
    //
    // ONLY THE WINNER'S RECORD IS VALID ON THE SLOW PATH. All-XOR is a
    // permutation, so every served lane would otherwise reach some bank with a
    // live record and every one of those banks would write. Presenting the
    // winner alone makes the delivered valid bit the whole write enable, which
    // is what keeps a column-spanning per-bank narrowing term off the bank
    // write-enable path — and what lets the network be pipelined at all, since
    // such a term would have to be delayed to match it.
    //
    // A RECORD'S VALID BIT IS A PER-POSITION TERM, NOT A FOLD. The fast arm
    // reads the pop-registered direction-and-fast bit, the one-hot phase strobe
    // and the selected lane's OWN residual bit, so the cone ending at the
    // network's input rank is flops plus the lane's range verdict.
    logic                    fast_store_issue;
    logic                    slow_store_issue;
    logic [BANKS*WREC_W-1:0] simt_wrec;
    logic [STAGES-1:0]       wnet_mode;
    logic [STAGES-1:0]       wnet_value;
    logic [BANKS*WREC_W-1:0] wnet_in;
    logic [BANKS*WREC_W-1:0] wnet_out;
    logic                    eng_client;

    assign fast_store_issue = pend_fast_store_q && fast_any_issue;
    assign slow_store_issue = dlv2_valid_q && !pend_is_load_q;
    assign eng_client       = ENG_WRITE_CLIENT && eng_cl_en;

    // Which phase's lanes the records are built from, one-hot.
    logic [PHASES-1:0] wrec_ph_oh;
    assign wrec_ph_oh = fast ? pop_phase_q : dlv2_win_ph_oh_q;

    generate
    for (gb = 0; gb < BANKS; gb++) begin : g_wrec
        logic [WORD_W-1:0] sel_data;
        logic [ROW_W-1:0]  sel_row;
        logic              sel_res;
        logic              sel_oob;

        always_comb begin
            sel_data = '0;
            sel_row  = '0;
            sel_res  = 1'b0;
            sel_oob  = 1'b0;
            for (int p = 0; p < PHASES; p++) begin
                sel_data |= {WORD_W{wrec_ph_oh[p]}} &
                            pend_st_q[(p*BANKS + gb)*WORD_W +: WORD_W];
                sel_row  |= {ROW_W{wrec_ph_oh[p]}} &
                            pend_word_q[(p*BANKS + gb)*WIDX_W + SEL_W +: ROW_W];
                sel_res  |= wrec_ph_oh[p] & residual_q[p*BANKS + gb];
                sel_oob  |= wrec_ph_oh[p] & lane_oob[p*BANKS + gb];
            end
        end

        assign simt_wrec[gb*WREC_W + WREC_DATA +: WORD_W] = sel_data;
        assign simt_wrec[gb*WREC_W + WREC_ROW  +: ROW_W]  = sel_row;
        assign simt_wrec[gb*WREC_W + WREC_VALID] =
            ((fast_store_issue && sel_res) ||
             (slow_store_issue && dlv2_win_pos_oh_q[gb])) && !sel_oob;
    end
    endgenerate

    // The engine's 2:1 input mux (ENG_WRITE_CLIENT = 1). Exclusivity with a
    // draining SHST is the grant protocol's, so this is a select and not an
    // arbiter — the same argument as the bank port muxes. It sits AHEAD of the
    // network's input register rank, so an engine row rides the same pipe a
    // SIMT record does and lands two cycles after it is presented.
    assign wnet_in    = eng_client ? eng_cl_rec : simt_wrec;
    assign wnet_mode  = eng_client ? eng_cl_mode
                                   : (fast ? pend_ctrl_q.mode : {STAGES{1'b0}});
    assign wnet_value = eng_client ? eng_cl_value
                                   : (fast ? pend_ctrl_q.value : dlv2_wxor_q);

    // Two register rows, at the INPUT and after stage 2 — three segments, each
    // carrying one of the three things this path is made of: the record build
    // (the phase mux and the engine select) alone, then stages 0-2, then
    // stage 3 and the fan-out route across the bank columns. The record build
    // gets a segment of its own because it reads pend_word_q / pend_st_q, whose
    // 32-lane fan-in and placement spread are what the mux ranks inherit; the
    // three mux stages behind the input rank are local column hops by
    // comparison. The controls travel with their payload, so the presenting
    // cycle stays the access's own service cycle whatever is presented behind
    // it.
    butterfly_net #(
        .WIDTH    (WREC_W),
        .STAGES   (STAGES),
        .MERGE    (1'b1),
        .VALID_BIT(WREC_VALID),
        .INPUT_REG(WNET_INPUT_REG),
        .PIPE_MASK(WNET_PIPE_MASK)
    ) u_write_net (
        .clk       (clk),
        .in_data   (wnet_in),
        .ctrl_mode (wnet_mode),
        .ctrl_value(wnet_value),
        .out_data  (wnet_out)
    );

    // What the network delivered, per bank: the row and the data are the
    // record's, and the enable IS its valid bit, for every client and every
    // path. The slow path's narrowing to the one elected bank is the RECORD's,
    // applied at the network input by presenting the winner alone, so nothing
    // downstream of the pipe has to re-decide it a cycle out of date.
    logic [BANKS-1:0]        net_wr_en;
    logic [BANKS*ROW_W-1:0]  net_wr_row;
    logic [BANKS*WORD_W-1:0] net_wr_data;

    generate
    for (gb = 0; gb < BANKS; gb++) begin : g_net_wr
        assign net_wr_row[gb*ROW_W +: ROW_W] =
            wnet_out[gb*WREC_W + WREC_ROW +: ROW_W];
        assign net_wr_data[gb*WORD_W +: WORD_W] =
            wnet_out[gb*WREC_W + WREC_DATA +: WORD_W];
        assign net_wr_en[gb] = wnet_out[gb*WREC_W + WREC_VALID];
    end
    endgenerate

    generate
    if (ENG_WRITE_CLIENT) begin : g_eng_client
        // Every bank write is a delivered record, engine and SIMT alike.
        assign bank_wr_en   = net_wr_en;
        assign bank_wr_row  = net_wr_row;
        assign bank_wr_data = net_wr_data;
    end else begin : g_eng_dedicated
        // The engine drives the bank write ports directly; the write network
        // stays SIMT-only. Its address names a bank-row group, so one row goes
        // to every bank it enables.
        logic [ROW_W-1:0] eng_row;
        assign eng_row      = eng_wr_addr[ROW_LSB +: ROW_W];
        assign bank_wr_en   = eng_wr_en ? eng_wr_mask      : net_wr_en;
        assign bank_wr_row  = eng_wr_en ? {BANKS{eng_row}} : net_wr_row;
        assign bank_wr_data = eng_wr_en ? eng_wr_data      : net_wr_data;
    end
    endgenerate

    smem_bank_array u_banks (
        .clk      (clk),
        .rd_en    (bank_rd_en),
        .rd_row   (bank_rd_row),
        .rd_data_q(bank_rd_data_q),
        .wr_en    (bank_wr_en),
        .wr_row   (bank_wr_row),
        .wr_data  (bank_wr_data)
    );

    // The frozen 1-cycle streamer contract: the bank array's registered output
    // IS the port, with nothing in between.
    assign strm_rd_data_q = bank_rd_data_q;

    // =====================================================================
    // Capture stage — one cycle behind each bank access, and the access's
    // BRAM-latency cycle — plus the read network's ALIGNMENT RANK
    // =====================================================================
    // A store is finished at the capture stage: it presented its records and
    // the cycle behind that is the BRAM latency spec §5.7 charges. A LOAD is
    // not: its words are still inside the read network's cut on that cycle, so
    // the bookkeeping naming the lanes to write follows them through it. That
    // one rank IS the fork between the two occupancies.
    logic             cap_valid_q;
    logic             cap_last_q;
    logic [LANES-1:0] cap_serve_q;

    logic             cap2_valid_q;
    logic             cap2_last_q;
    logic [LANES-1:0] cap2_serve_q;

    // The whole access is done once its last step's work lands: for a store the
    // capture stage, for a load the routed words a cycle behind it.
    logic drain_done;
    assign drain_done = pend_is_load_q ? (cap2_valid_q && cap2_last_q)
                                       : (cap_valid_q  && cap_last_q);

    // A SHLD to x0 completes the access and presents no writeback (the sim's
    // loads_dropped_x0 path); it frees the port exactly where a SHST does.
    logic wb_expected;
    assign wb_expected = pend_is_load_q && (pend_dest_q != '0);

    // The completion event, and the ONLY producer of `completions_q`: exactly
    // the two conditions that free `busy_q` below, so the count and the
    // occupancy can never disagree about how many accesses have finished. Term
    // one retires a SHST or an x0-dropped SHLD at its last step; term two
    // retires a writing SHLD when the arbiter takes its result. They are
    // mutually exclusive (a take is strictly later than the same access's
    // drain, and only one access is in the unit).
    logic op_complete;
    assign op_complete = (drain_done && !wb_expected) || (wb_valid_q && wb_take);

    // ---- the store landing shadow ------------------------------------------
    // A SIMT store record PRESENTED at its bank-access cycle LANDS on the bank
    // write ports two cycles later, inside the write network's pipe — for a
    // fast store that is after busy_q has already cleared. This shift register
    // is exactly that flight time, and it is what BARRIER-release visibility
    // reads on top of the occupancy: quiescence is a claim about the bank
    // ports, and the occupancy stops short of them.
    //
    // The occupancy itself is deliberately NOT extended. Successor ordering is
    // safe by construction: a successor cannot pop before the cycle after the
    // last landing, and its own earliest bank access is a cycle later still, so
    // it never overtakes a landing already in the pipe.
    //
    // Its width DERIVES from the write network's flight time, and its input
    // pulses on EVERY presenting cycle — each of a fast store's phases and each
    // slow rank 2 — so the shadow covers the last phase's landing without
    // knowing how many phases there were.
    logic                simt_store_present;
    logic [WNET_LAT-1:0] wr_pipe_q;
    assign simt_store_present = fast_store_issue || slow_store_issue;

    // =====================================================================
    // State
    // =====================================================================
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            busy_q         <= 1'b0;
            residual_q     <= '0;
            dlv_valid_q    <= 1'b0;
            dlv_serve_q    <= '0;
            dlv_bank_q     <= '0;
            dlv_bank_oh_q  <= '0;
            dlv_row_q      <= '0;
            dlv_oob_q      <= 1'b0;
            dlv_rem_q      <= '0;
            dlv2_valid_q   <= 1'b0;
            dlv2_last_q    <= 1'b0;
            dlv2_serve_q   <= '0;
            dlv2_bank_q    <= '0;
            dlv2_bank_oh_q <= '0;
            dlv2_row_q     <= '0;
            dlv2_oob_q     <= 1'b0;
            dlv2_wxor_q       <= '0;
            dlv2_win_pos_oh_q <= '0;
            dlv2_win_ph_oh_q  <= '0;
            cap_valid_q    <= 1'b0;
            cap_last_q     <= 1'b0;
            cap_serve_q    <= '0;
            cap_bank_q     <= '0;
            cap2_valid_q   <= 1'b0;
            cap2_last_q    <= 1'b0;
            cap2_serve_q   <= '0;
            lw_valid_q     <= 1'b0;
            pop_phase_q    <= '0;
            wr_pipe_q      <= '0;
            wb_valid_q     <= 1'b0;
            completions_q  <= '0;
        end else begin
            // Occupancy. fifo_pop implies !busy_q, so the arms cannot race.
            if (fifo_pop) begin
                busy_q <= 1'b1;
            end else if (drain_done && !wb_expected) begin
                busy_q <= 1'b0;
            end else if (wb_valid_q && wb_take) begin
                busy_q <= 1'b0;
            end

            // Completion accounting, off the same two conditions — free-running
            // and wrapping (the port list carries the contract).
            if (op_complete) begin
                completions_q <= completions_q + COMP_ONE;
            end

            // The lane-phase sequencer: one-hot, launched by the pop, bit p
            // high on phase p's service cycle. It shifts on every pop, so a
            // slow access pulses it too — dead, because every consumer ANDs a
            // pop-registered fast bit into it.
            pop_phase_q <= pop_phase_d;

            // Residual mask: seeded from the active mask, retired whole at a
            // fast access's LAST phase and one elected word at a time by a slow
            // one's serve half. Holding it across the phases is what lets each
            // phase's records read their own 16-lane slice of it; the other
            // half's held bits are never read on that cycle.
            if (fifo_pop) begin
                residual_q <= head_entry.active_mask;
            end else if (fast && fast_last_phase) begin
                residual_q <= '0;
            end else if (elect_serve) begin
                residual_q <= residual_q & ~drain_serve;
            end

            // The election's two halves. E1 gathers while no leader is held;
            // E2 serves against the held one and hands it on. The next E1
            // cannot run until E2 has updated the residual, which is what makes
            // an election exactly two cycles. A pop cannot interrupt one: it
            // requires !busy_q, and the residual is empty by then.
            lw_valid_q <= elect_gather;

            // Delivery rank 1: the election's result, registered at the E2
            // edge. The one-hot bank decode and the residual this step leaves
            // behind are pre-shaped here, each off a cone that closes on its
            // own.
            dlv_valid_q <= elect_serve;
            if (elect_serve) begin
                dlv_serve_q   <= drain_serve;
                dlv_bank_q    <= lw_bank;
                dlv_bank_oh_q <= lw_bank_oh;
                dlv_row_q     <= lw_row;
                dlv_oob_q     <= lw_oob_q;
                dlv_rem_q     <= residual_q & ~drain_serve;
            end

            // Delivery rank 2: the folds that read rank 1's own result — the
            // winner tree over the served mask and the last-step verdict —
            // plus a pass-through of the rest. This rank IS the bank-access
            // cycle, so its whole cone is registers to banks.
            dlv2_valid_q <= dlv_valid_q;
            if (dlv_valid_q) begin
                dlv2_last_q    <= (dlv_rem_q == '0);
                dlv2_serve_q   <= dlv_serve_q;
                dlv2_bank_q    <= dlv_bank_q;
                dlv2_bank_oh_q <= dlv_bank_oh_q;
                dlv2_row_q     <= dlv_row_q;
                dlv2_oob_q     <= dlv_oob_q;
                // The winner's lane index truncated to the position width:
                // (w & (BANKS-1)) ^ bank == (w ^ bank) & (BANKS-1), so the
                // truncation is exact and the phase rides separately.
                dlv2_wxor_q       <= dlv_winner[SEL_W-1:0] ^ dlv_bank_q;
                dlv2_win_pos_oh_q <= dlv_win_pos_oh;
                dlv2_win_ph_oh_q  <= dlv_win_ph_oh;
            end

            // Capture stage — one cycle behind each bank access. A fast
            // access feeds it once per phase, naming only THAT phase's retired
            // lanes; a slow access feeds it from delivery rank 2. cap_bank_q
            // carries the elected bank forward, because the read network's
            // broadcast runs a cycle after the read it steers.
            cap_valid_q <= fast_service || dlv2_valid_q;
            if (fast_service) begin
                cap_last_q  <= fast_last_phase;
                cap_serve_q <= residual_q & phase_lane_mask;
                cap_bank_q  <= '0;
            end else if (dlv2_valid_q) begin
                cap_last_q  <= dlv2_last_q;
                cap_serve_q <= dlv2_serve_q;
                cap_bank_q  <= dlv2_bank_q;
            end

            // The read network's alignment rank: the same bookkeeping one
            // cycle on, where the cut delivers the routed words. cap_bank_q
            // has no counterpart here — it steered the route at the network's
            // INPUT and travels through the cut with its payload.
            cap2_valid_q <= cap_valid_q;
            if (cap_valid_q) begin
                cap2_last_q  <= cap_last_q;
                cap2_serve_q <= cap_serve_q;
            end

            // The store landing shadow: one bit per cycle of the write
            // network's flight time.
            wr_pipe_q <= {wr_pipe_q[WNET_LAT-2:0], simt_store_present};

            // Writeback buffer valid. drain_done cannot coincide with a take of
            // the same access's result — the take is strictly later.
            if (drain_done && wb_expected) begin
                wb_valid_q <= 1'b1;
            end else if (wb_valid_q && wb_take) begin
                wb_valid_q <= 1'b0;
            end
        end
    end

    // no-reset: the pending entry is consumed only under busy_q / residual_q /
    // cap_valid_q, all of which reset, and the two pop-registered issue bits
    // only under just_popped_q (reset).
    always_ff @(posedge clk) begin
        if (fifo_pop) begin
            pend_is_load_q    <= head_entry.is_load;
            pend_warp_q       <= head_entry.warp;
            pend_dest_q       <= head_entry.dest;
            pend_word_q       <= head_lane_word;
            pend_st_q         <= head_entry.st_data;
            pend_ctrl_q       <= head_ctrl;
            pend_fast_load_q  <= head_ctrl.fast &&  head_entry.is_load;
            pend_fast_store_q <= head_ctrl.fast && !head_entry.is_load;
        end
    end

    // The election's GATHER rank. no-reset: the gathered leader is consumed
    // only under lw_valid_q (reset), which is what makes a cycle an E2.
    always_ff @(posedge clk) begin
        if (elect_gather) begin
            lw_word_q <= gather_word;
            lw_oob_q  <= gather_oob;
        end
    end

    // Result gather, at the read network's OUTPUT rank. Each captured step
    // writes only the lanes it retired, so the 32 slots fill across the access
    // and are complete once the last step's routed words arrive. An
    // out-of-range lane's bank was never read; its slot is forced to zero
    // (spec §5.7's out-of-range read returns 0).
    //
    // LANE i READS NETWORK POSITION i & (BANKS-1), whichever path served it. On
    // a fast load that is the identity the routing was built on: the phase
    // presenting lane i puts its word at position i & (BANKS-1), and the two
    // phases strobe DISJOINT halves of cap2_serve_q on consecutive cycles, so
    // the two writes never clash. On a slow load the network is all-FORCE and
    // every position carries the one elected word, so the same index is right
    // for a served lane in either half.
    //
    // An access clears all 32 slots so an INACTIVE lane (§2.6) reads zero rather
    // than the previous access's value: inactive lanes never enter the residual
    // and are therefore never captured, and zero is what the functional model
    // puts in their result slots.
    //
    // THE CLEAR IS TIMED OFF just_popped_q, NOT off the pop. This bank is 1,024
    // registers, and its enable is not a place to spend the pop cone's fan-in
    // (the head's grant gate, the sidecar's ready bit, the busy predicate); the
    // pop-registered qualifier names the same access one cycle later. Landing
    // the clear a cycle late is safe at both ends: the earliest capture write is
    // at t+3 (a fast load's cap2 rank), and the previous access's result left
    // through wb_data_q at its take, which is strictly before the pop that
    // follows it. Every term of this bank's write condition is therefore a
    // register — the pop-registered clear, and the cap2 rank plus the pending
    // direction for the capture arm.
    //
    // no-reset: res_data_q leaves the unit as wb_data_q, qualified by
    // wb_valid_q (reset).
    logic [LANES*WORD_W-1:0] res_data_q;
    always_ff @(posedge clk) begin
        if (just_popped_q) begin
            res_data_q <= '0;
        end else if (cap2_valid_q && pend_is_load_q) begin
            for (int i = 0; i < LANES; i++) begin
                if (cap2_serve_q[i]) begin
                    res_data_q[i*WORD_W +: WORD_W] <=
                        lane_oob[i] ? '0
                                    : rnet_out[(i % BANKS)*WORD_W +: WORD_W];
                end
            end
        end
    end

    // =====================================================================
    // Committed-state outputs
    // =====================================================================
    // These three carry the _q classification because they are what the sim's
    // current_*() accessors are: zero-logic functions of committed registers,
    // stable for the whole cycle, with no combinational path from any input.
    // Registering them would insert a cycle the sim does not have.
    // Quiescence needs no sidecar term: an entry whose verdict has not been
    // announced yet is still HEAD-VALID, because fifo_mlab registers head
    // validity at the push edge, one cycle ahead of the ready bit. The staged
    // cycle is therefore already covered by the conservative queue term.
    assign strm_port_busy_q       = busy_q &&  pend_is_load_q;
    assign eng_wr_port_busy_q     = busy_q && !pend_is_load_q;
    assign store_path_quiescent_q = !fifo_head_valid_q &&
                                    !(busy_q && !pend_is_load_q) &&
                                    (wr_pipe_q == '0);

    assign wb_warp_q = pend_warp_q;
    assign wb_dest_q = pend_dest_q;
    assign wb_data_q = res_data_q;

endmodule
