// l1_data_array — the L1 data cache's array and its shared, beat-serialized
// lane<->line port (spec §5.2.1 *Write port*, §5.3 *Read hit*, §5.3.1 *Port
// model*, §5.2's per-byte store-collision contract). One physical resource
// carries the storage AND every crossing between a warp's 32 lanes and a
// 128-byte cache line:
//
//   GATHER     (line -> lane)  hit extraction and secondary-load drain. Each
//                              active lane names an arbitrary byte of the
//                              resident line and receives a sized,
//                              sign/zero-extended word.
//   SCATTER    (lane -> line)  the store-side compose. The beat's served lanes
//                              are merged into one {word data, byte enable}
//                              pair per bank and written STRAIGHT INTO THE
//                              ARRAY —
//                              there is no read-modify-write and no line
//                              register. Under `cmd_compose_only_q` the merge
//                              still runs but the ARRAY WRITE IS SUPPRESSED:
//                              that is the write-around store miss of §5.3,
//                              whose line is not resident and must not be
//                              installed.
//   FILL       (install only, beat-sourced)  a fetched line installs a quarter
//                              at a time from the fill skid's head — one array
//                              write per beat, in the SAME cycles a scatter
//                              writes, under the byte enables of that beat's
//                              quarter. Nothing is extracted: the lanes waiting
//                              on the line are served afterwards by an ordinary
//                              GATHER of the installed row (the §5.3.1 drain
//                              replay), so a fill is exactly "a store whose data
//                              comes from memory".
//
// ---------------------------------------------------------------------
// THE COMPOSE TAP: WHERE THE WRITE-THROUGH RECORD COMES FROM
//
// Every write-through enqueue arm of §5.3.2 — store hit, written-around store
// miss, store-secondary drain — is exactly ONE scatter pass through this unit,
// and the merge that pass runs already produces, per beat, the composed bytes
// and byte enables it hands the bank write port. Those products leave here as
// the TAP (`tap_valid_q` / `tap_data_q` / `tap_be_q`), registered one cycle
// behind the merge, and they are what the cache controller assembles into the
// masked store record the write buffer holds. Consequences worth stating:
//
//   - THE TAP FIRES FOR BOTH SCATTER VARIANTS, AND ONLY FOR SCATTERS. A store
//     hit taps AND writes the array; a write-around store miss taps ONLY; a
//     FILL taps nothing — its bytes came FROM memory, so writing them back
//     would be a fetch echoed straight into a store. Under write-around the tap
//     is the store's whole effect, which is why it is not conditioned on
//     residency in any way.
//   - THERE IS NO SECOND PORT GRANT for write-through staging, and no
//     whole-line read-back of a line the store just composed: the products are
//     taken where they are produced.
//   - THE TAP BEATS OF ONE OPERATION ARE CONTIGUOUS AND END ON ITS COMPLETION
//     PULSE. Beat g's merge runs at G+3+g and its tap lands at G+4+g, so the
//     last one is published on the same cycle as `out_valid_q` at G+N+3, where
//     N is the operation's phased beat count (see THE PHASED BEAT SEQUENCER).
//     An overlapping successor cannot interleave: its earliest grant is G+N, so
//     its first tap is at G+N+4, one cycle after the last of the retiring
//     store's. The consumer therefore needs no per-beat tag and no beat count
//     of its own — which is what makes a variable-length walk consumable: the
//     run's end is marked in band by `tap_last_q`, coincident with its final
//     `tap_valid_q` pulse.
//   - A BEAT'S BYTES LIE IN ONE QUARTER OF THE LINE under the banked walk: the
//     beat carries the served lanes of one phase, and those all name bytes of
//     the quarter that beat serves. The tap keeps its LINE-WIDE shape anyway —
//     the enables outside the served quarter are simply clear, and the data
//     outside it is a replicated copy that nothing consumes — so the consumer's
//     accumulation is a byte-enable-qualified merge of the run's N beats, which
//     is the same masked store record the external port takes beat by beat.
//
// ---------------------------------------------------------------------
// THE WRITEBACK BEAT FACE: THE GATHER SIDE LEAVES ONE BEAT AT A TIME
//
// A GATHER's product is the mirror image of a scatter's, and it leaves the same
// way. FABRIC-B finishes BEAT_LANES lanes per beat, and the gather buffer file
// (`lsu_gather_file`) stores a warp's values in a byte-enabled block RAM whose
// write port takes per-lane enables natively — so there is nothing for a
// warp-wide result register here to do that the consumer's own write port does
// not already do. The extraction therefore terminates in a PER-BEAT REGISTERED
// RECORD, `wbb_valid_q` / `wbb_data_q` / `wbb_srv_q` / `wbb_ph_oh_q` /
// `wbb_last_q` / `wbb_tag_q`, and the consumer writes each beat under the
// beat's own serve mask.
//
//   - THE FACE FIRES FOR GATHERS AND ONLY FOR GATHERS. The valid is qualified
//     at the source (`md_op_q == OP_GATHER`), so a scatter's or a fill's beats
//     never reach the gather RAM's write port. That qualification is HERE and
//     not at the consumer because the consumer's write enable IS this valid.
//   - EVERY FIELD THE WRITE NEEDS RIDES EVERY BEAT. The serve mask names which
//     of the beat's lanes are finished; the PHASE one-hot places those lanes
//     inside the warp's 32-lane row (a serve mask alone cannot — phase p owns
//     lanes p*BEAT_LANES ..); and the TAG names the row itself. The tag rides
//     every beat and not just the last because intermediate beats WRITE, and
//     they precede the operation's completion pulse.
//   - AN EMPTY BEAT IS PUBLISHED, WITH ITS SERVES CLEAR. An empty phase costs
//     its beat like any other (§5.3's walk has no early exit) and the walk stays
//     uniform: an all-clear byte-enable write is a defined no-op at the
//     consumer's wrapper, the same precedent as the compose tap, where an empty
//     phase still taps with every enable clear.
//   - THE RUN'S END IS MARKED IN BAND by `wbb_last_q`, coincident with the run's
//     final beat and with `out_valid_q`, exactly as `tap_last_q` marks the store
//     side's. The completion EVENT the consumer acts on is `out_valid_q` and its
//     metadata; `wbb_last_q` is the data face's own delimiter.
//
// THERE IS NO BACKWARD WIRE, AND NONE IS NEEDED (design principle 6, sketched
// rather than assumed). The consumer's write port is a single RAM write port
// with no competing writer: the machine has ONE lane<->line extraction port
// (§5.2.1 *Write port*), so at most one beat can exist per cycle across all
// warps, and a write is never refused. A backward wire would additionally have
// to reach back through the cluster boundary into this unit's fixed beat
// sequencer, which has no stall input by construction — the walk runs to
// completion once granted. So the face is REGISTERED forward, GUARANTEED-ACCEPT.
//
// WHY THE LAST BEAT AND THE COMPLETION PULSE SHARE A CYCLE. Beat g registers at
// the edge into G+4+g and presents during it, so beat N-1 presents during
// G+N+3 — the same cycle `out_valid_q` pulses — and its write lands at the edge
// into G+N+4, which is the same edge the completion is recorded at the consumer.
// Earlier beats land sooner and are invisible: nothing reads a gather buffer's
// row before that buffer is complete. Evaluating completion one cycle earlier,
// during FABRIC-B's last cycle, would run this unit's widest gather cone
// combinationally across three module boundaries into the consumer's RAM write
// setup, which is exactly the spend the tap rank's rationale forbids.
//
// Sim mirror: the timing model's `line_port_beat_lanes` datapath in `L1Cache`
// (sim/src/timing/cache.cpp — `line_port_free()`, `grant_line_port_gather()`,
// `grant_line_port_scatter()`, `advance_line_port()`) plus the data array the
// data-free timing model does not carry at all. The sim is the cycle authority
// for occupancy and grant priority; this unit owns the routing and the storage
// the sim does not model (the sim carries lane masks only — byte offsets are,
// per §5.2, an RTL detail).
//
// ARBITRATION LIVES ABOVE. §5.3.1's FILL > secondary drain > HIT priority is
// the cache controller's, not this unit's: here there is exactly one command
// port, one operation in flight, and a combinational `cmd_stall` that says
// whether the next one can start.
//
// ---------------------------------------------------------------------
// PORT SERIALIZATION — HOW THE TWO ARRAY PORTS SHARE A CYCLE
//
// `prim_ram_sdp_be`'s MIXED-PORT read-during-write is DONT_CARE: a read
// accepted on the same edge as a write TO THE SAME ROW returns an UNDEFINED
// line. A read and a write to DIFFERENT rows are unconditionally defined — the
// wrapper's two ports are independent — and this unit spends that fact rather
// than forbidding the coincidence outright: the grant rule refuses exactly the
// cases that are undefined or misordered, so a load behind a store to another
// line keeps the full port cadence. Three facts compose into the guarantee:
//
//   1. THE ARRAY IS READ ONLY ON A GRANT CYCLE. `rd_en` is `grant` AND'd with
//      "this command reads" (GATHER). The line lands on the array's
//      output register TWO cycles later, in time for FABRIC-A beat 0, and the
//      wrapper's documented hold (`rd_en` low updates nothing) keeps it stable
//      for the whole beat run. No beat ever re-reads, and one command port
//      cannot present two commands, so at most one read is accepted per cycle.
//   2. THE ARRAY IS WRITTEN ON A WRITER'S COMPOSE-STAGE CYCLES, one write per
//      beat, running one cycle behind the FABRIC-A beat of the same beat
//      number. BOTH WRITERS RIDE THAT ONE WINDOW: a SCATTER writes its composed
//      partial line, a FILL writes the fill skid's head beat into that beat's
//      quarter of the row. Nothing else writes — in particular FABRIC-A, which
//      produces only the per-lane compose products, touches neither array port.
//      One uniform write window is why a fill needs no schedule term of its
//      own: the port carries at most one write per cycle BY CONSTRUCTION, since
//      the compose stage carries exactly one operation's beat.
//   3. THE GRANT RULE REFUSES THE UNDEFINED AND THE MISORDERED. A WRITER
//      (scatter or fill) has WRITES OUTSTANDING from its grant until its final
//      compose beat, and it occupies THREE stages on the way there: the select
//      stage before its first write, FABRIC-A, and the compose stage that
//      carries the write itself. While a writer sits in ANY of the three,
//      `cmd_stall` is asserted — beyond the ordinary busy condition — for a
//      GATHER whose `cmd_row_q` EQUALS that writer's row, compared against the
//      row THAT stage holds, since at the regrant overlap the three stages can
//      carry three different operations.
//      THE WINDOW IS THE SAME FOR BOTH SCATTER VARIANTS. A compose-only
//      scatter writes nothing and could in principle be waived, but the grant
//      rule is deliberately a function of the operation and the rows alone:
//      one uniform port schedule is worth more to the controller than a
//      residency-dependent one, and a waiver would make the port's cadence
//      depend on a tag verdict.
//      A different-row reader is granted, and a WRITER is never refused by
//      this term (its first compose write lands the cycle AFTER the retiring
//      writer's last — under a stream of writers the write port carries one
//      write every cycle, and no cycle ever carries two, whichever mix of
//      stores and fills the stream is).
//
// Two guarantees fall out of 1-3. (a) NO UNDEFINED READ: the only cycle that
// can enable both ports is a reader granted during a writer's tail writes,
// and the rule compared the reader's row against the row held by EVERY stage a
// writer occupies — so whichever write shares the cycle, the rows differ.
// (b) WRITE-BEFORE-READ ORDER (§5.4): a read accepted
// at edge C sees every write accepted at a STRICTLY EARLIER edge (the
// wrapper's contract — a same-edge collision is the DONT_CARE corner the rule
// refuses), and the rule holds
// a same-row reader until the whole in-flight writer has been accepted, so a
// gather issued behind a store OR behind the fill of its own line sees all of
// it. The latter is what makes the §5.3.1 drain replay safe: the primary's
// GATHER is exactly a same-row reader behind the fill that installed the line.
//
// WHAT THE RULE COSTS: a same-row reader is granted THREE cycles after the
// port's ordinary regrant point, at writer-G+N+3. Every other handoff
// (writer -> writer in either direction, writer -> different-row reader, and
// anything at all with no writer in flight) keeps the full
// one-operation-per-N cadence. The window ends with the writer's write
// occupancy: refusal spans its whole pipeline residence (G+1 through its last
// compose write at G+N+2), and the first same-row grant lands the cycle
// after that last write is accepted. The comparator this buys is one
// ROW_W equality per pipeline stage the writer occupies, in the `cmd_stall`
// cone; the alternative —
// refusing every reader behind a writer, as a strict rd_en/wr_en exclusion
// would — costs those same three cycles on EVERY load that follows a store,
// which is the common case in real code.
//
// ---------------------------------------------------------------------
// THE PHASED BEAT SEQUENCER AND ITS FOUR PIPELINE STAGES
//
// The line is four 32-byte QUARTERS and the port reaches ONE of them per beat
// (spec §5.3 *Beat formation is a fixed phased walk*). The warp's lanes are
// partitioned into BEATS fixed PHASES of BEAT_LANES lanes each — phase p is
// lanes p*BEAT_LANES .. +BEAT_LANES-1, hardwired and never repacked — and the
// walk visits the phases in ASCENDING order, serving within each phase one beat
// per quarter that phase's ACTIVE lanes touch, in ASCENDING quarter order. A
// beat serves exactly (that phase's lanes) AND (active) AND (in the served
// quarter). A phase whose lanes are empty, or lie in one quarter, costs exactly
// one beat: there is no early exit and no population-dependent shortening, so a
// one-lane secondary drain still costs the floor. Occupancy is therefore
//
//     N = SUM over phases p of max(1, quarters touched by phase p),  N in [4,16]
//
// and the ORDER IS NORMATIVE, not an implementation choice: a store's beats can
// revisit one byte only across quarters, a later beat's enables overwrite an
// earlier beat's in the array, and those bytes reach the external face through
// the compose tap in the same order — so the walk fixes which beat's product a
// §5.2-undefined byte ends up holding, on both copies alike.
//
// A FILL IS ALWAYS EXACTLY FOUR BEATS, beat b installing quarter b. Its
// presence pattern is the IDENTITY and carries no lane-mask dependence at all:
// a fill writes the whole line, its command's mask is not a lane mask, and a
// mask-derived pattern would be empty and break the skid's one-pop-per-beat
// contract.
//
// `BANKED = 0` REPLACES THE PRESENCE MATRIX WITH THE IDENTITY FOR EVERY
// OPERATION, which folds the walk to one unconditional beat per phase —
// N == BEATS for everything, the sim's regression-anchor configuration and the
// A/B baseline the banked charge is measured against. The sequencer is one
// source for both; only the two datapath cones below are shaped by the
// parameter.
//
// Writing G for the grant cycle, the pipeline is:
//
//   ARRAY READ  Cycle G. The read is issued on the grant cycle; the bank's
//               internal read register and the block's OUTPUT REGISTER are its
//               two stages, so the line stands on `rd_line_q` from cycle G+2
//               and holds until the next accepted read.
//   SELECT      Cycles G+1 .. G+N. The LIVE PHASE's lane group is extracted
//               from the operand record — BEAT_LANES offsets and active bits
//               through a BEATS:1 mux, and BEAT_LANES store words through the
//               payload MLAB's asynchronous read at the same phase index — the
//               walk state names the quarter this beat serves, and both land in
//               the narrow BEAT-GROUP RANK together with the operation's
//               controls. A phase that spans k quarters holds the selection on
//               its own group for k consecutive cycles; what changes beat to
//               beat is the served quarter and the per-lane SERVE MASK (this
//               beat's lanes whose quarter id equals the served one). Its cone
//               is record flops -> one mux level -> rank flops on the
//               offset/mask legs and a LUTRAM lookup -> rank flops on the
//               payload leg, plus BEAT_LANES two-bit equalities.
//   FABRIC-A    Cycles G+2 .. G+N+1. Beat g runs at cycle G+2+g. THE PER-LANE
//               WORK, both directions of it, launched from the beat-group rank:
//               the shared 3-to-8 word-within-quarter decode; the gather side's
//               shared 4:1 quarter select of the held line followed by a
//               one-hot AND-OR over that 256-bit slice; and the store side's
//               byte placement and byte-enable generation. NOTHING HERE TOUCHES
//               THE ARRAY. Both directions terminate in the STAGE RANK — the
//               extraction in its MID-RANK half, the store's decode products in
//               its COMPOSE RANK half.
//   FABRIC-B    Cycles G+3 .. G+N+2. Beat g runs at cycle G+3+g. THE PER-LINE
//               WORK, both directions of it, launched from that stage rank: the
//               gather's per-lane 4:1 byte rotate and size/sign extend,
//               terminating in the WRITEBACK BEAT RANK, and the store's 32-byte
//               8-way per-byte AND-OR merge, replicated across the line and
//               enabled into the served quarter, terminating in the banks'
//               write port.
//               A scatter's array writes therefore land at G+3 .. G+N+2, one
//               per cycle, the last of them one cycle before the port publishes
//               its completion pulse.
//
// WHY THE FABRIC SPLITS IN TWO, ONCE PER DIRECTION. Each direction is one
// combinational cone if the fabric is one stage, and both are too long for the
// period (probe P18 measured them in that order). Each is cut where its width
// collapses, so both halves are short and the rank between them is narrow:
//
//   - THE GATHER CUT is after the AND-OR, where a lane has stopped being a
//     quarter's worth of candidate words and is one word plus two byte-select
//     bits. The MID-RANK is therefore BEAT_LANES*(WORD_W+BSEL_W) plus a handful
//     of controls, and the cone becomes rank -> quarter select -> decode ->
//     AND-OR -> mid-rank, then mid-rank -> rotate -> extend -> wb beat rank.
//   - THE STORE CUT is after the per-lane decode products, where a lane is
//     still only its own word one-hot, its own placed word and its own four
//     byte enables — BEFORE the 32-byte 8-way AND-OR merge fans those eight
//     lanes across the quarter. The COMPOSE RANK is therefore
//     BEAT_LANES*(QUARTER_WORDS+WORD_W+WORD_BYTES+1) plus the write row and the
//     served quarter's one-hot, and the cone becomes rank -> decode + place +
//     enable -> compose rank, then compose rank -> per-byte merge -> quarter
//     placement -> the banks' write port.
//
// The two cuts land on the SAME pipeline stage, which is why FABRIC-B is not a
// gather-only stage and why the store cut costs no cycle of latency: the
// completion pulse already trails the store's last write. What the compose-side
// cut costs is ORDERING WINDOW — the store's writes run in the compose stage,
// one stage behind the products that form them, so its same-row window spans
// one more cycle than a single-stage compose would need — and that, not
// latency, is its price.
//
// THE SELECT STAGE RUNS EXACTLY ONE BEAT AHEAD OF FABRIC-A, and the array's
// two read stages are what pay for beat 0's select: the line is not on
// `rd_line_q` until G+2 in any case, so the mux gets that cycle for free and
// EVERY beat — beat 0 included — comes through it. There is no beat-0 special
// case and no path from the command wires into the rank.
//
// REGRANT ONE BEAT EARLY. The resource that paces the port is the SELECT stage,
// not the fabric: a command granted at cycle C begins selecting at C+1, so the
// earliest legal grant is the retiring operation's LAST SELECT CYCLE, which is
// its PENULTIMATE FABRIC-A BEAT, cycle G+N. `cmd_stall` drops there and
// stays down (subject only to the write-turnaround rule above), so a stream of
// operations sustains ONE PER ITS OWN N CYCLES with no bubble and the
// successor's array read overlaps the retiring operation's last two FABRIC-A
// beats. The successor's own N is a property of ITS lanes, so the cadence is
// per-operation rather than fixed; nothing downstream restates it.
// FABRIC-B is a pure pipeline extension hanging off the end: it holds no
// resource the grant rule arbitrates, so adding it moved the port's LATENCY and
// not its cadence.
//
// WHAT THE EARLY REGRANT COSTS: PER-OPERATION STATE MUST RIDE THE PIPELINE. The
// new grant reloads the operand record AND THE WALK STATE at the edge into
// cycle G+N+1 — one cycle BEFORE the retiring operation's final FABRIC-A beat —
// and reloads the BEAT-GROUP RANK at the edge into cycle G+N+2, the retiring
// operation's final FABRIC-B beat. Each stage therefore reads only the rank
// IMMEDIATELY BEHIND it, never a rank two stages back:
//
//   - THE OPERATION CONTROLS (op, size, signedness, the line-source select and
//     the array-write suppression), THE WRITE ROW and THE RESULT METADATA (lane mask,
//     tag) are copied from the record into the BEAT-GROUP RANK on every select
//     cycle, alongside the lane group. The rank FABRIC-A reads therefore always
//     describes the operation whose beat it is carrying. THE WALK'S OWN PER-BEAT
//     PRODUCTS ride the same rank: the served quarter, the serve mask and the
//     run's last-beat marker, which is why nothing downstream re-derives a
//     schedule the sequencer alone knows.
//   - EVERYTHING FABRIC-B READS TRAVELS ONE STAGE FURTHER, into the STAGE RANK
//     between the two fabric halves. On the gather side that is the MID-RANK:
//     the extracted words, the per-lane byte-select bits, the shaping controls,
//     the phase one-hot, the serve mask, the last-beat marker and valid, AND THE
//     RESULT METADATA (op, mask, tag). On the store side it is the COMPOSE RANK:
//     the per-lane word one-hots, placed words, byte enables and SERVED bits,
//     plus THE WRITE ROW, the served quarter's one-hot and a store-beat valid.
//     Both copies exist for the same reason. FABRIC-B's final beat runs
//     at G+N+2, by which time the beat-group rank has been reloaded with
//     the SUCCESSOR's beat 0 — so publishing `out_mask_q`/`out_tag_q`/
//     `out_op_q`, or the writeback beat face's own `wbb_tag_q`/`wbb_ph_oh_q`/
//     `wbb_srv_q`, from `bg_*` would publish the successor's beat under the
//     retiring operation's valids, and driving `wr_row` from `bg_row_q`
//     would land the retiring store's last beat in the successor's row.
//     Metadata rides to the mid-rank and the write row to the compose rank for
//     exactly that reason.
//   - A FILL'S DATA NEEDS NO STAGING AT ALL, which is the whole point of
//     sourcing it from the skid. The beat being written is read out of the skid
//     head in the cycle it is written and popped in the same cycle, so no
//     fill payload is ever held across a regrant and the widest per-operation
//     structure the early regrant used to force into the fabric — a whole-line
//     register — does not exist. What the fill DOES need from the pipeline is
//     the same thing a store needs: its write row, which rides to the compose
//     rank for the same reason a store's does.
//   - THE ARRAY'S READ OUTPUT NEEDS NOTHING. The successor's read is accepted
//     at G+N and appears at G+N+2 — the first cycle the retiring
//     operation no longer needs `rd_line_q`. The block's own two-stage read
//     pipeline is exactly the depth the overlap wants, which is why there is
//     no line-holding register here.
//
// The operand record itself is read ONLY by the select stage and by the grant
// rule, both of which run combinationally before the edge that reloads it.
//
// ---------------------------------------------------------------------
// THE PAYLOAD IS A ROW-ADDRESSED MLAB, AND THE WALK IS WHAT MAKES THAT FREE
//
// A store's payload does not arrive as a line. `cmd_payload_beat_q` carries ONE
// eight-lane phase group per cycle, and an internal burst counter started at the
// grant writes row p at the edge ending cycle G+p — so the pin carries row p
// during G+p and the phase-p slot is readable from cycle G+p+1 onward. The
// producer owns the schedule; nothing here handshakes.
//
// ONE ROW WRITTEN PER CYCLE AND ONE ROW READ PER CYCLE IS THE MLAB'S OWN SHAPE,
// so the payload half of the operand record is a BEATS x GRP_DATA_W
// `prim_ram_mlab` rather than BEATS*GRP_DATA_W flops behind a BEATS:1 mux. The
// burst's one-hot IS the write address and the select stage's live-phase
// one-hot IS the read address; the wrapper's read is ASYNCHRONOUS, so the
// payload leg's cone is "MLAB lookup -> rank flops" — the same cycle shape as
// reading a flop array through a mux, at the same schedule, with no valid and
// no stall.
// The offsets, the lane mask and the operation controls stay in flops: they are
// latched WHOLE at the grant from pins that are not held afterwards, so
// serializing them into a single-write-port array would need a staging rank
// wider than the storage it saves.
//
// WHY THE ROW IS ALWAYS IN TIME. The select stage reads the LIVE PHASE's group,
// phases run in ascending order, and every phase costs at least one beat
// (§5.3's normative walk has no early exit), so phase p's first select cycle is
// no earlier than G+1+p — exactly the cycle its row becomes readable, and later
// whenever an earlier phase spans several quarters. The row-fill is therefore
// just-in-time by construction rather than by a schedule this unit enforces.
//
// WHY NO READ EVER COLLIDES WITH THE WRITE. `prim_ram_mlab`'s input contract
// (its artifact 4) forbids presenting `raddr == waddr` on ANY cycle `wen` is
// high — the whole cycle, not merely the write edge, because the MLAB's
// internal write pulse is not pinned down by the sources and a combinational
// read of a cell in transition is a metastability hazard rather than a
// stale-value one.
// This unit discharges that structurally, and the argument is a strict
// inequality in every case rather than an ordering:
//
//   1. WITHIN AN OPERATION. On the wen-high cycle G+r the write address is row
//      r, and the read address is the LIVE PHASE, which is at most r-1: every
//      phase costs at least one beat, so phase p is not live before G+1+p. Read
//      index < write index, always, and by at least one.
//   2. AT THE REGRANT OVERLAP. The earliest legal regrant is the retiring
//      operation's cycle G+N, so the successor's row-0 write is presented on a
//      cycle the retiring operation is making its LAST select. All phases are
//      always visited (no population early exit), so that last select is always
//      the last phase, BEATS-1 — never row 0. The burst itself never overlaps
//      either: N is at least BEATS, so the retiring walk has written its last
//      row before a successor's grant restarts it, and the counter is one shift
//      register with no arbitration.
//   3. WHEN THE SELECT STAGE IS IDLE. A read address is still presented and is
//      free to name the row being written, because nothing CAPTURES it — the
//      beat-group rank loads under `sel_valid_q` only. That is exactly the
//      presented-but-unused allowance the wrapper's contract states.
//
// GATHER AND FILL ROWS ARE WRITTEN TOO, and are meaningless: their pin is
// don't-care by the input contract, so the array simply takes whatever stood
// there. One uniform row-fill is worth more than an operation-dependent enable,
// and nothing reads a non-SCATTER's payload — the address argument above is a
// property of the WALK and holds for every operation, so a non-scatter's writes
// need no waiver, and the value a non-scatter's select captures is defined
// array contents that no downstream consumer looks at.
//
// TIMING RELATIVE TO THE SIM. The walk is the SAME walk the timing model
// charges — `l1_fixed_phase_beat_count` in sim/src/timing/coalescing_unit.cpp
// computes this unit's N from the same lane mask and the same quarter bits, so
// occupancy matches beat for beat. `out_valid_q` is asserted N + 3 cycles after
// the grant cycle, FOR ALL THREE OPERATIONS, where the timing model's apply
// lands N cycles after it. A writer's completion pulse rides that same
// schedule even though its final array write landed one cycle earlier, at
// G+N+2: one uniform schedule is worth more to the consumer than a
// per-operation one, and the ordering guarantee is carried by the grant rule,
// not by when the pulse arrives.
// SUSTAINED THROUGHPUT MATCHES (one operation per its own N cycles) except for
// the three-cycle writer -> same-row-reader turnaround above, which the timing
// model does not have at all; LATENCY IS THREE CYCLES LONGER. Both
// divergences are registered rather than absorbed silently. The three latency
// cycles are one each: the select stage (the command carries a full line, 32
// lane words and 32 byte offsets, and routing all three into a 32:1 select
// fabric in the producer's own cycle would put the producer's address path and
// this fabric in one period); the banks' output register, which keeps the
// gather cone's launch inside the M10K instead of paying a flow-through read's
// Tco and its block->fabric clock skew; and the FABRIC-A/FABRIC-B cut, which
// halves both of the per-direction cones described above. THE STORE PATH COSTS
// THE SIM'S ONE GRANT AND NO MORE: the write-through record comes off the
// compose tap of the pass that produced it, so a store is one port operation
// here exactly as it is there.
//
// ---------------------------------------------------------------------
// WHAT IS ONE COPY AND WHAT IS PER-DIRECTION
//
// The probe-P11 calibration (`resources/fpga_resource_budget.md`) prices an
// arbitrary 32-lane x 32-word crossbar at ~11 K ALUT PER DIRECTION, so what the
// two directions share is the design's central question. Shared, one copy for
// both:
//
//   - THE ARRAY ITSELF (`l1_bank_array`, LINE_WORDS byte-enabled banks). The
//     single assembly point: the extraction source for a gather and the compose
//     target for a scatter are the same physical storage. Composing IN the
//     array is what removes the line-wide assembly register and its
//     one-mux-level feedback loop from the fabric entirely — the accumulation a
//     multi-beat store needs is the M10K's own read-modify-nothing write.
//   - THE OPERAND RECORD — the 32 byte offsets, the per-lane store words, the
//     lane mask, the row, the tag and the operation controls. Everything but the
//     store words is latched once at grant, in flops; the store words arrive
//     one PHASE ROW per cycle over the BEATS cycles from the grant and live in
//     a BEATS-deep LUTRAM instead (THE PAYLOAD IS A ROW-ADDRESSED MLAB below).
//     The payload is per-lane store words and NOTHING ELSE: it is a SCATTER's
//     field, read by no other operation, since a fill's data comes off the skid
//     and a gather's comes off the array.
//   - THE SELECT STAGE and THE BEAT-GROUP RANK: one mux over the record's flop
//     half, the payload MLAB's asynchronous lookup beside it, and one narrow
//     register serve every operation, and the operation controls, row and
//     result metadata travel in the rank alongside the lane group they
//     describe.
//   - THE FABRIC-A/FABRIC-B CUT ITSELF — one pipeline stage serving both
//     directions, carrying the gather's valid-plus-phase-one-hot (`md_valid_q`/
//     `md_ph_oh_q`) and the store's write valid (`cp_store_q`). Its DATA halves
//     are per-direction and are charged below; what is shared is the stage.
//   - THE SEQUENCER: the presence matrix and the walk state (phase one-hot plus
//     remaining quarters) with their per-beat isolate/encode, the select stage's
//     valid bit, and the two fabric stages' valid bits and phase one-hots, each
//     a straight one-cycle delay of the stage before it — so a beat's state
//     rides with the data it describes at every stage — plus `cmd_stall`.
//   - THE SERVED QUARTER, decoded once and consumed by both directions: as the
//     gather's 4:1 line select in FABRIC-A, and as the store's byte-enable
//     placement in FABRIC-B, where it is exactly the steering a FILL beat
//     already needed.
//   - THE WORD DECODE. BEAT_LANES 3-to-8 one-hot decoders over the rank's
//     word-within-quarter offsets. A gather uses the one-hot as its AND-OR
//     select; a scatter uses the same bits, qualified by the lane's SERVED bit,
//     as its per-word hit terms. This is why the gather side is written as a
//     one-hot AND-OR rather than a binary mux tree — the tree would be
//     marginally cheaper alone and would share nothing.
//
// Per-direction, and deliberately so:
//
//   - THE GATHER CONE, split across the two fabric stages: one shared 4:1
//     QUARTER_BITS-wide select of the line the array read, then BEAT_LANES
//     8-way AND-OR selects of WORD_W bits in FABRIC-A, terminating in the
//     MID-RANK (BEAT_LANES extracted words and byte-select pairs, the shaping
//     controls, the serve mask and the result metadata), and a per-lane byte
//     rotate plus size/sign extend in FABRIC-B, terminating in the WRITEBACK
//     BEAT RANK. The AND-OR has ONE source —
//     the quarter slice of `rd_line_q` — because extraction is a GATHER's
//     business alone. The 4:1 + 8:1 split is what the banked walk buys on
//     this side: two selector levels, a quarter of the AND-OR width, and
//     the 4:1 shared by all eight lanes.
//   - THE WRITEBACK BEAT RANK (`wbb_*`: BEAT_LANES*WORD_W of data plus the
//     beat's serve mask, phase one-hot, last marker, tag and valid), the gather
//     side's export of the shaping stage — the mirror image of the store side's
//     TAP RANK below, and registered for the same two reasons. It is BEAT-WIDE
//     rather than warp-wide because the consumer's storage takes per-lane byte
//     enables natively: a beat's finished lanes are handed over to be written
//     where they land, so no warp-wide result register exists on this side at
//     all. See THE WRITEBACK BEAT FACE above for the face's contract.
//   - THE STORE COMPOSE, likewise split: BEAT_LANES byte placements and
//     byte-enable generations in FABRIC-A, terminating in the COMPOSE RANK
//     (per-lane word one-hot, placed word, byte enables and served bit, plus
//     the write row, the served quarter's one-hot and a store-beat valid), and
//     QUARTER_WORDS*WORD_BYTES byte-wide BEAT_LANES-way AND-OR merges in
//     FABRIC-B, terminating in the banks' write port AND in the TAP RANK. That
//     is the SAME structure the gather cone uses — one AND term per (lane, byte)
//     hit into one OR tree —
//     because §5.2 gives the merge no ordering to resolve; a priority select
//     would additionally gate every lane's term with the negated hits of all
//     higher lanes. The P18 refit measured the two forms AREA-EQUIVALENT —
//     the fracturable ALM folds the priority gating into inputs the select
//     already needed — so the order-free form is kept for TIMING (the
//     compose family's depth) and contract simplicity, not area.
//     A beat's served lanes all lie in ONE quarter, so the merge is a quarter
//     wide and reaches the line by REPLICATION plus byte enables — the same
//     replicate-and-enable shape a FILL beat uses, and the reason the two
//     writers share one port with a 2:1 rather than two datapaths. What
//     compose-in-array removes is the merge's feedback arm (each byte's "no
//     writer" case is now a cleared enable rather than a re-circulated register
//     byte) and the line-wide register and byte-enable accumulator behind it.
//     The compose rank re-registers the WORD ONE-HOT rather than the offset it
//     decodes from: the decode is the one thing the two directions share, so
//     re-deriving it in FABRIC-B would fork it into two copies, and
//     QUARTER_WORDS bits per lane of one-hot is cheaper than re-decoding into
//     the merge's critical path.
//   - THE TAP RANK (LINE_BITS + LINE_BYTES + 1 bits), the store side's export
//     of the merge. Its SHAPE is line-wide even though the merge is a quarter
//     wide: it carries exactly what the write port carries — the replicated
//     quarter and the placed enables — so the data outside the served quarter
//     is a meaningless copy and the enables outside it are always clear.
//     Narrowing the port to {quarter, quarter select} is a deferred follow-on,
//     not a property of the walk. It is a register and not a wire because a
//     module's forward data edge is REGISTERED (timing_discipline.md) and
//     because the merge is
//     this unit's widest cone — extending it across a module boundary into the
//     consumer's flop is the one place the cut must not be spent. Nothing
//     accumulates here: the run's N beats are merged by their consumer under
//     their own byte enables — a later beat's byte REPLACES an earlier one's,
//     the same ascending overwrite the bank write port applies — into
//     the write-buffer record that has to exist there regardless, which is why
//     the line register and byte-enable accumulator this datapath deleted do
//     not come back. The consumer needs no collision rule of its own: under
//     §5.2 two beats naming one byte either carry EQUAL values, in which case
//     the replacement is a no-op, or carry differing values, in which case the
//     byte is undefined and the replacement is one legal outcome.
//
// These two are NOT profitably merged. Folding them onto a shared crosspoint
// array — one AND-OR cell per (lane, word) pair with a direction mux on its
// source — replaces two select trees of different radix (8:1 read, 8:1 write
// over the served quarter) with a two-input mux of WORD_W bits per crosspoint
// feeding two OR trees, which is strictly more logic than building each tree
// separately.
//
// ---------------------------------------------------------------------
// SUB-WORD HANDLING LIVES HERE
//
// Per-lane byte rotate + sign/zero extension (gather) and byte placement +
// enable generation (store) are part of THIS unit, not of a lane-side load or
// store unit. Two reasons, one architectural and one physical:
//
//   - §5.2.1 puts the per-lane byte offset on the line request and §5.3's read
//     hit extracts "the bytes for each lane ... using per-lane byte offsets
//     within the line". The offset is a property of the line crossing.
//   - Beat serialization is exactly what makes it cheap: the rotate/extend
//     population is BEAT_LANES, not LANES. On the lane side it would be 32
//     copies of each; here it is 8, reused every beat.
//
// The access SIZE and SIGNEDNESS are operation-uniform (one warp instruction
// has one opcode), so they are single ports rather than per-lane fields. Every
// access lies inside one 128-byte line (§5.1, enforced by the natural-alignment
// rule of §2.1), so no lane's bytes can straddle the line and no cross-line
// path exists here.
//
// ---------------------------------------------------------------------
// THE STORE COLLISION CONTRACT: PER BYTE, AN ORDER-FREE OR
//
// Spec §5.2 leaves the stored value UNDEFINED when two or more active lanes of
// one store name the same BYTE — unless every colliding lane writes the same
// value for that byte, in which case that value is stored. There is therefore
// no ordering for this unit to resolve, and the merge does not build one: each
// line byte is the bitwise OR of the placed bytes of the lanes that hit it. The
// carve-out holds structurally rather than by a check (the OR of equal values
// is that value), and the differing-value case is free to produce a byte no
// lane wrote, which is exactly what "undefined" licenses.
//
// WHAT THE ORDER-FREE FORM BUYS. A priority select gates each lane's term with
// the negated hits of every higher lane; an AND-OR gates nothing, so the cone
// is SHALLOWER — the P18 refit moved this network's family from the unit's
// worst (the five-round campaign's binding cone) to second, +0.508 ns on the
// floor. It buys no AREA: the fit measured the two forms equivalent at this
// width, because the fracturable ALM packs the priority gating into inputs
// the select already consumes (the probe README's P18 rounds record both
// measurements).
//
// Resolution is still per BYTE and not per word: two lanes storing to DIFFERENT
// bytes of one word are NOT a collision and must both land exactly, which a
// per-word merge would break, and the datapath is byte-granular anyway.
//
// THE BYTE ENABLE WAS ALWAYS ORDER-FREE and is unchanged: a byte is enabled if
// ANY hitting lane named it. A colliding byte IS written; only its value is
// undefined.
//
// ACROSS BEATS the composition needs no ordering term either. Beats run in
// ascending phase order and, within a phase, ascending quarter order (§5.3's
// normative walk), and each is its own array write, so a later beat's byte
// enable overwrites an earlier beat's byte in the M10K. Colliding lanes in
// different beats that write EQUAL values land that value whichever beat wrote
// last; colliding lanes that write differing values leave an undefined byte, so
// the overwrite is one legal outcome. Either way the contract holds over the
// whole warp store with no cross-beat merge network. Two beats can collide only
// ACROSS phases, since within one phase each byte belongs to exactly one
// quarter and that quarter is served exactly once.
//
// ---------------------------------------------------------------------
// INPUT CONTRACTS (unguarded — the producer owns them)
//
//   - `cmd_valid_q` is presented only when `cmd_stall` is low, and is low while
//     `rst_n` is low (the array has no reset; a write during reset would land).
//   - Every active lane's byte offset addresses a naturally-aligned access of
//     `cmd_size_q` (§2.1), so a half-word offset has bit 0 clear and a word
//     offset has bits 1:0 clear.
//   - `cmd_row_q` is the direct-mapped set index of the line the operation
//     addresses; residency and tag matching are the cache controller's.
//   - `cmd_payload_beat_q` carries a SCATTER's store words one eight-lane phase
//     group at a time: BEAT p's group stands on the pin during cycle G+p, where
//     G is the grant cycle. It is don't-care for a GATHER and for a FILL, and
//     don't-care on every cycle outside a scatter's own BEATS-cycle window.
//   - `cmd_compose_only_q` is meaningful for a SCATTER and ignored otherwise.
//   - A FILL is presented only when the fill skid's head is the FIRST beat of
//     the line being installed and that line's every beat is already staged
//     (§5.3.4's receipt). The install then pops one beat per compose cycle and
//     cannot underrun; nothing here re-checks the head's id or beat index.
//   - Inactive lanes (§2.6) contribute nothing in either direction; their
//     offsets and payload words are don't-care.
//
// `butterfly_net` (rtl/common/) is NOT reusable here and the shapes are not
// close: it routes 2**STAGES positions under GLOBAL per-stage controls, so its
// realizable family is XOR permutations and broadcast/merge collapses over a
// square position set. This unit needs BEAT_LANES lanes each selecting an
// ARBITRARY one of QUARTER_WORDS words — per-lane controls over a rectangular
// 8 x 8 mapping, which is outside that family in both respects.
module l1_data_array #(
    // Lanes per warp (spec WARP_SIZE).
    parameter int unsigned LANES      = 32,
    // Lanes carried per beat. Must divide LANES; BEATS = LANES / BEAT_LANES is
    // the walk's PHASE count. Mirrors the sim's `line_port_beat_lanes`.
    parameter int unsigned BEAT_LANES = 8,
    // Cache lines (direct-mapped sets). 256 x 128 B = spec §5.3's 32 KB.
    parameter int unsigned LINES      = 256,
    // Words per cache line. LINE_WORDS * WORD_W / 8 is the line size in bytes.
    parameter int unsigned LINE_WORDS = 32,
    parameter int unsigned WORD_W     = 32,
    // Opaque per-operation tag: warp id + gather-buffer slot for an extraction,
    // the MSHR index or line address for an install. Carried through untouched.
    parameter int unsigned TAG_W      = 16,
    // 1 = the §5.3 banked phased walk: the line is four quarters, a beat reaches
    // one of them, and an operation occupies the port for its own
    // N = SUM_p max(1, quarters phase p touches) beats. Legal only at the
    // quarter shape (BEATS == 4, BEAT_LANES == 8, LINE_WORDS == 32), which the
    // elaboration guard below enforces.
    // 0 = the unconditional whole-line port: presence is the identity for every
    // operation, so every crossing is exactly BEATS beats and the lane<->line
    // datapath spans the whole line. This is the sim's regression-anchor
    // configuration (`l1_banked_line_port = false`) and the only legal setting
    // at any other shape.
    parameter bit          BANKED     = 1
) (
    input  logic                                             clk,
    input  logic                                             rst_n,

    // Command in (REGISTERED forward: the cache controller's flop outputs).
    // Accepted on any cycle `cmd_stall` is low; one command occupies the port
    // for its own N beats (§5.3's phased walk, N in [4, 16] at the banked
    // shape), a fill always for exactly BEATS.
    input  logic                                             cmd_valid_q,
    // Operation, one of OP_GATHER / OP_SCATTER / OP_FILL.
    input  logic [1:0]                                       cmd_op_q,
    // SCATTER only: run the compose but SUPPRESS the array write — the
    // write-around store miss of §5.3, whose line is not resident. The compose
    // tap publishes either way.
    input  logic                                             cmd_compose_only_q,
    // Access size, operation-uniform: 0 = byte, 1 = half, 2/3 = word.
    input  logic [1:0]                                       cmd_size_q,
    // 1 = sign-extend a sub-word gather; ignored otherwise.
    input  logic                                             cmd_signed_q,
    // Per-lane active mask (§2.6).
    input  logic [LANES-1:0]                                 cmd_mask_q,
    // Direct-mapped set index of the addressed line.
    input  logic [$clog2(LINES)-1:0]                         cmd_row_q,
    // Per-lane byte offset within the line: high bits select the word, low
    // bits the byte inside it.
    input  logic [LANES*$clog2(LINE_WORDS*WORD_W/8)-1:0]     cmd_off_q,
    // Command payload: one PHASE GROUP of per-lane store words, SCATTER only.
    // Beat p — lanes p*BEAT_LANES .. +BEAT_LANES-1 — stands on this pin during
    // cycle G+p, where G is the grant cycle; the record fills a row per cycle
    // from it (THE PAYLOAD IS A ROW-ADDRESSED MLAB). Ignored by a GATHER, which
    // reads the array, and by a FILL, whose data comes off the fill skid.
    input  logic [BEAT_LANES*WORD_W-1:0]                     cmd_payload_beat_q,
    input  logic [TAG_W-1:0]                                 cmd_tag_q,

    // Fill beat in (REGISTERED forward: the fill skid's show-ahead head). Read
    // on the FILL's compose cycles and nowhere else; one quarter line, written
    // straight into the quarter that beat of the run owns.
    input  logic [BEAT_LANES*WORD_W-1:0]                     fill_beat_data_q,

    // Completion out (REGISTERED forward). Valid for one cycle, N + 3 cycles
    // after the grant cycle — one uniform schedule for all three operations,
    // a SCATTER's completion pulse included. It carries no data: a GATHER's
    // values leave beat by beat on the writeback beat face below, whose LAST
    // beat is published on this very cycle.
    output logic                                             out_valid_q,
    output logic [1:0]                                       out_op_q,
    // The operation's lane mask, echoed: which gather slots this extraction
    // populated.
    output logic [LANES-1:0]                                 out_mask_q,
    output logic [TAG_W-1:0]                                 out_tag_q,

    // Writeback beat out (REGISTERED forward, GUARANTEED-ACCEPT — there is no
    // backward wire; see THE WRITEBACK BEAT FACE). One record per GATHER beat,
    // at G+4 .. G+N+3, the last of them on the same cycle as `out_valid_q` and
    // marked by a coincident `wbb_last_q`. A SCATTER and a FILL publish nothing
    // here.
    output logic                                             wbb_valid_q,
    // The beat's BEAT_LANES finished lane words, lane l of the beat's PHASE at
    // slot l. A lane the beat does not serve carries a meaningless extraction
    // of the served quarter; `wbb_srv_q` is what says which slots are live.
    output logic [BEAT_LANES*WORD_W-1:0]                     wbb_data_q,
    // This beat's SERVED lanes — active, and lying in the quarter this beat
    // serves. Clear throughout on an empty phase's beat, which is published
    // like any other.
    output logic [BEAT_LANES-1:0]                            wbb_srv_q,
    // The beat's PHASE as a one-hot: phase p's slots are warp lanes
    // p*BEAT_LANES .. +BEAT_LANES-1. The consumer needs it to place the beat
    // inside the warp's row — the serve mask alone cannot.
    output logic [LANES/BEAT_LANES-1:0]                      wbb_ph_oh_q,
    // The run's end marker, coincident with its final `wbb_valid_q` pulse and
    // clear on every other cycle, so the data face delimits itself.
    output logic                                             wbb_last_q,
    // The operation's tag, echoed on EVERY beat: intermediate beats write, and
    // they precede the completion pulse that carries `out_tag_q`.
    output logic [TAG_W-1:0]                                 wbb_tag_q,

    // Compose tap out (REGISTERED forward). One pulse per SCATTER beat, at
    // G+4 .. G+N+3 — the last of them on the same cycle as `out_valid_q`.
    // It carries the merge products the bank write port takes, whether or not
    // the array write was suppressed, and it is what the cache controller
    // assembles into the §5.3.2 write-buffer record. Bytes this beat's lanes
    // did not name have their enable clear — which, under the banked walk,
    // includes every byte outside the quarter this beat served: the data
    // outside it is a replicated copy of the served quarter and is meaningless.
    // An EMPTY phase still taps, with every enable clear.
    output logic                                             tap_valid_q,
    output logic [LINE_WORDS*WORD_W-1:0]                     tap_data_q,
    output logic [LINE_WORDS*WORD_W/8-1:0]                   tap_be_q,
    // Compose tap end marker (REGISTERED forward, consumed by `lsu_l1`).
    // Coincident with the run's LAST `tap_valid_q` pulse and clear on every
    // other cycle, so the consumer delimits a scatter's record from the walk
    // itself rather than from a beat count of its own.
    output logic                                             tap_last_q,

    // Backward control (COMBINATIONAL: driven by this unit, read by the fill
    // skid the same cycle). Asserted = the presented head beat is consumed
    // this cycle, so the skid may advance. It is the FILL's per-beat pop, and
    // it is high on exactly the BEATS cycles the install writes — a fill's
    // presence is the identity regardless of its mask, so an install run is
    // always exactly BEATS beats and exactly BEATS pops.
    output logic                                             fill_beat_taken,

    // Backward control (COMBINATIONAL: driven by this unit, read by the cache
    // controller the same cycle). Asserted = the PRESENTED command cannot be
    // granted this cycle. It is a function of `cmd_op_q` and `cmd_row_q` (the
    // write-turnaround term refuses only same-row readers, so a writer or a
    // different-row reader may be granted on a cycle a gather would be
    // refused) — the controller must not derive `cmd_op_q` or `cmd_row_q`
    // combinationally from `cmd_stall`, which would loop.
    output logic                                             cmd_stall
);

    localparam int unsigned BEATS      = LANES / BEAT_LANES;
    localparam int unsigned WORD_BYTES = WORD_W / 8;
    localparam int unsigned LINE_BYTES = LINE_WORDS * WORD_BYTES;
    localparam int unsigned LINE_BITS  = LINE_WORDS * WORD_W;
    localparam int unsigned OFF_W      = $clog2(LINE_BYTES);
    localparam int unsigned BSEL_W     = $clog2(WORD_BYTES);
    localparam int unsigned ROW_W      = $clog2(LINES);

    // Quarter geometry (§5.3: the line is four 32-byte quarter banks). The
    // quarter count IS the phase count — both are BEATS — and a lane's quarter
    // id is the TOP QSEL_W bits of its byte offset, `off[6:5]` at the shipped
    // shape. QUARTER_WORDS reduces to BEAT_LANES under the LANES == LINE_WORDS
    // guard, and is written in line terms because it is a property of the LINE.
    localparam int unsigned QUARTERS      = BEATS;
    localparam int unsigned QSEL_W        = 2;
    localparam int unsigned QUARTER_WORDS = LINE_WORDS / QUARTERS;
    localparam int unsigned QUARTER_BITS  = QUARTER_WORDS * WORD_W;

    // The lane<->line datapath's word span, and the whole of the parameter's
    // datapath effect: one quarter under the banked walk, the whole line under
    // the unconditional one. Both cones — the gather's AND-OR and the store's
    // per-byte merge — are written once against these.
    localparam int unsigned MRG_WORDS = BANKED ? QUARTER_WORDS : LINE_WORDS;
    localparam int unsigned MRG_BITS  = BANKED ? QUARTER_BITS  : LINE_BITS;
    localparam int unsigned MRG_BYTES = MRG_WORDS * WORD_BYTES;
    localparam int unsigned MRG_SEL_W = $clog2(MRG_WORDS);

    // Beat-group widths: the narrow rank FABRIC-A launches from.
    localparam int unsigned GRP_OFF_W  = BEAT_LANES * OFF_W;
    localparam int unsigned GRP_DATA_W = BEAT_LANES * WORD_W;
    // Mid-rank width: the narrower rank FABRIC-B's shaping launches from — one
    // extracted word and one byte-select pair per beat lane.
    localparam int unsigned GRP_BSEL_W = BEAT_LANES * BSEL_W;
    // Compose-rank widths: the rank FABRIC-B's per-byte merge launches from —
    // one word one-hot over the merge's word span, one placed word (GRP_DATA_W,
    // shared with the select stage's store words) and one byte-enable nibble
    // per beat lane.
    localparam int unsigned GRP_WOH_W  = BEAT_LANES * MRG_WORDS;
    localparam int unsigned GRP_BE_W   = BEAT_LANES * WORD_BYTES;

    localparam logic [1:0] OP_GATHER    = 2'd0;
    localparam logic [1:0] OP_SCATTER   = 2'd1;
    localparam logic [1:0] OP_FILL      = 2'd2;
    localparam logic [1:0] SZ_BYTE      = 2'd0;
    localparam logic [1:0] SZ_HALF      = 2'd1;

    // Phase 0 / quarter 0 as one-hots. Legal at BEATS == 1: a zero replication
    // inside a concatenation with another operand.
    localparam logic [BEATS-1:0]    BEAT0_OH    = {{(BEATS-1){1'b0}}, 1'b1};
    localparam logic [QUARTERS-1:0] QUARTER_ONE = {{(QUARTERS-1){1'b0}}, 1'b1};

    // Bytes a FILL beat covers: one quarter of the line at the shipped shape,
    // and by construction exactly the bytes of the words BEAT_LANES lanes span.
    localparam int unsigned QUARTER_BYTES = BEAT_LANES * WORD_BYTES;
    localparam logic [QUARTER_BYTES-1:0] BE_QUARTER = {QUARTER_BYTES{1'b1}};

    // Elaboration guards. Static-assert idiom (as in butterfly_net): an
    // instance of a module that does not exist, so a violated guard fails
    // elaboration under the assertion's NAME and costs nothing when it holds.
    // The banked walk is defined ONLY at the quarter shape: four phases of
    // eight lanes against a 32-word line, which is what makes a lane's quarter
    // id two offset bits and the phase count equal to the quarter count. Any
    // other geometry must set BANKED = 0.
    localparam int BAD_BEAT_SPLIT = ((LANES % BEAT_LANES) != 0) ? 1 : 0;
    localparam int BAD_LANE_WORDS = (LANES != LINE_WORDS) ? 1 : 0;
    localparam int BAD_WORD_WIDTH = (WORD_W != 32) ? 1 : 0;
    localparam int BAD_LINE_COUNT = ((1 << $clog2(LINES)) != LINES) ? 1 : 0;
    localparam int BAD_BANK_SHAPE = (BANKED && ((BEATS != 4)
                                                || (BEAT_LANES != 8)
                                                || (LINE_WORDS != 32))) ? 1 : 0;
    generate
    if (BAD_BEAT_SPLIT != 0) begin : g_beat_split_guard
        l1_data_array_beat_lanes_must_divide_lanes u_static_assert ();
    end
    if (BAD_LANE_WORDS != 0) begin : g_lane_words_guard
        l1_data_array_lanes_must_equal_line_words u_static_assert ();
    end
    if (BAD_WORD_WIDTH != 0) begin : g_word_width_guard
        l1_data_array_word_width_must_be_32 u_static_assert ();
    end
    if (BAD_LINE_COUNT != 0) begin : g_line_count_guard
        l1_data_array_lines_must_be_a_power_of_two u_static_assert ();
    end
    if (BAD_BANK_SHAPE != 0) begin : g_bank_shape_guard
        l1_data_array_banked_walk_requires_the_quarter_shape u_static_assert ();
    end
    endgenerate

    // ---- sequencer ---------------------------------------------------------
    // Three stage valids and three travelling PHASE one-hots. The SELECT
    // stage's pair is the master — it is what the grant rule paces — and each
    // fabric stage's pair is a straight one-cycle delay of the stage before
    // it, so a beat's state rides with the lane group it describes at every
    // stage rather than being re-derived from a counter. The select one-hot is
    // a register rather than a decode of the fabric's so its wide mux fan-out
    // launches from a flop the fitter can place and replicate independently of
    // the fabric-side enables. It is a PHASE one-hot, not a beat one-hot:
    // a phase that spans several quarters holds it for several beats,
    // and "which beat of the run is the last" is a separate term that rides the
    // pipeline as `bg_last_q` / `md_last_q`. The store side of FABRIC-B needs
    // no one-hot at all — its merge is fully described by the compose rank —
    // so it carries only a store-beat valid, `cp_store_q` below.
    logic [BEATS-1:0] sel_ph_oh_q;
    logic             sel_valid_q;
    logic             sel_last;
    logic [BEATS-1:0] bg_ph_oh_q;
    logic             bg_valid_q;
    logic [BEATS-1:0] md_ph_oh_q;
    logic             md_valid_q;
    logic             grant;

    // Write-turnaround terms (see PORT SERIALIZATION). A WRITER — a scatter or
    // a fill, which share one write window — has writes outstanding from its
    // grant until its final COMPOSE beat, which spans THREE stages: the select
    // stage carries it before its first write, FABRIC-A produces the per-lane
    // compose products (a fill's beat needs none, but rides the same stage),
    // and the compose stage merges and writes. Each stage compares against the
    // row IT holds, because at the regrant overlap the three can carry three
    // different operations. The third term is the compose stage's own pair of
    // beat valids, declared with the compose rank below — both are reset flops
    // and each IS its operation's write enable, so neither needs further
    // qualification.
    logic sel_write_pending;
    logic bg_store_pending;
    logic bg_fill_pending;
    logic bg_write_pending;
    logic cmd_reads;
    logic cmd_port_conflict;

    // ---- the quarter-presence matrix ----------------------------------------
    // Row p is the set of quarters phase p's ACTIVE lanes touch, formed
    // combinationally from the PRESENTED command and registered at the grant
    // edge — outside the `cmd_stall` cone, which reads none of it.
    //
    // THE ROW IS MASK-QUALIFIED. An inactive lane's byte offset is don't-care
    // by the input contract, so letting it raise a presence bit would both cost
    // beats the sim does not charge and propagate X in a mask-sparse operation.
    //
    // A FILL LOADS THE IDENTITY. A fill installs the whole line from the skid,
    // its command carries no lane mask worth the name, and a mask-derived row
    // would be empty — so its walk is the fixed phase-p-serves-quarter-p
    // pattern, exactly BEATS beats and exactly BEATS skid pops.
    //
    // AT BANKED = 0 EVERY OPERATION LOADS THE IDENTITY, which is what folds the
    // walk to one unconditional beat per phase. The sequencer below is then
    // bit-for-bit the fixed travelling one-hot it replaced.
    logic [QUARTERS-1:0] cmd_pres [BEATS];
    logic [QSEL_W-1:0]   cmd_lane_qsel [LANES];

    genvar gq;
    generate
    for (gq = 0; gq < LANES; gq++) begin : g_lane_qsel
        assign cmd_lane_qsel[gq] =
            cmd_off_q[gq*OFF_W + OFF_W - QSEL_W +: QSEL_W];
    end
    endgenerate

    always_comb begin
        for (int unsigned p = 0; p < BEATS; p++) begin
            cmd_pres[p] = '0;
        end
        if (BANKED && (cmd_op_q != OP_FILL)) begin
            for (int unsigned p = 0; p < BEATS; p++) begin
                for (int unsigned l = 0; l < BEAT_LANES; l++) begin
                    for (int unsigned b = 0; b < QUARTERS; b++) begin
                        if (cmd_mask_q[p*BEAT_LANES + l]
                            && (cmd_lane_qsel[p*BEAT_LANES + l]
                                == b[QSEL_W-1:0])) begin
                            cmd_pres[p][b] = 1'b1;
                        end
                    end
                end
            end
        end else begin
            for (int unsigned p = 0; p < BEATS; p++) begin
                cmd_pres[p][p] = 1'b1;
            end
        end
    end

    // ---- the walk state ------------------------------------------------------
    // `rem_q` is the set of quarters the LIVE phase still owes; `pres_q` holds
    // the rows the walk has not reached yet (row 0 bypasses straight into
    // `rem_q` at the grant edge). Each beat serves the LOWEST remaining
    // quarter — ascending order is normative, §5.3 — and the phase advances
    // when none remain. An EMPTY phase loads '0, so `phase_done` is true
    // immediately and it costs exactly its one beat with no lane served.
    logic [QUARTERS-1:0] pres_q [BEATS];
    logic [QUARTERS-1:0] rem_q;
    logic [QUARTERS-1:0] sel_q_oh;
    logic [QSEL_W-1:0]   sel_qsel;
    logic [QUARTERS-1:0] rem_next;
    logic [QUARTERS-1:0] pres_row_next;
    logic                phase_done;

    // Isolate the lowest set bit. '0 on an empty phase, which is what makes an
    // empty phase serve nothing rather than serving quarter 0.
    assign sel_q_oh   = rem_q & (~rem_q + QUARTER_ONE);
    assign rem_next   = rem_q & ~sel_q_oh;
    assign phase_done = (rem_next == '0);
    assign sel_last   = sel_ph_oh_q[BEATS-1] && phase_done;

    // The served quarter's index, defaulted rather than left don't-care: on an
    // empty beat nothing consumes it, but the X policy forbids letting an
    // undriven encode reach the gather's quarter select.
    always_comb begin
        sel_qsel = '0;
        for (int unsigned b = 0; b < QUARTERS; b++) begin
            if (sel_q_oh[b]) begin
                sel_qsel = b[QSEL_W-1:0];
            end
        end
    end

    // The row the next phase starts from. Row 0 is never selected here — the
    // grant edge bypasses it into `rem_q` — so the mux spans rows 1..BEATS-1.
    always_comb begin
        pres_row_next = '0;
        for (int unsigned p = 1; p < BEATS; p++) begin
            if (sel_ph_oh_q[p-1]) begin
                pres_row_next = pres_q[p];
            end
        end
    end

    // The port is blocking unless the select stage is idle or running its LAST
    // select cycle — the retiring operation's penultimate FABRIC-A beat, where a
    // grant overlaps with no bubble. The one exception is the write turnaround.
    // The last select cycle is now the last beat of the LAST phase rather than
    // a fixed count, so the cadence is per-operation while the form is
    // unchanged.
    assign cmd_stall = (sel_valid_q && !sel_last) || cmd_port_conflict;
    assign grant     = cmd_valid_q && !cmd_stall;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sel_valid_q <= 1'b0;
            bg_valid_q  <= 1'b0;
            md_valid_q  <= 1'b0;
        end else begin
            sel_valid_q <= grant || (sel_valid_q && !sel_last);
            bg_valid_q  <= sel_valid_q;
            md_valid_q  <= bg_valid_q;
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sel_ph_oh_q <= '0;
            bg_ph_oh_q  <= '0;
            md_ph_oh_q  <= '0;
        end else begin
            bg_ph_oh_q <= sel_ph_oh_q;
            md_ph_oh_q <= bg_ph_oh_q;
            if (grant) begin
                sel_ph_oh_q <= BEAT0_OH;
            end else if (sel_valid_q && phase_done) begin
                sel_ph_oh_q <= sel_ph_oh_q << 1;
            end
        end
    end

    // no-reset: the presence matrix and the remaining-quarter set are read only
    // while sel_valid_q (reset) is set, and every grant loads both in full.
    always_ff @(posedge clk) begin
        if (grant) begin
            rem_q <= cmd_pres[0];
            for (int unsigned p = 0; p < BEATS; p++) begin
                pres_q[p] <= cmd_pres[p];
            end
        end else if (sel_valid_q) begin
            rem_q <= phase_done ? pres_row_next : rem_next;
        end
    end

    // ---- operand record ----------------------------------------------------
    // Everything but the payload is loaded once at grant, in flops; the payload
    // fills a row per cycle from the beat pin into its own LUTRAM (see below).
    // Read by the SELECT stage and by the grant rule, both of which run before
    // the edge that reloads them on an overlapping regrant. Nothing in either
    // fabric stage reads the record — see the header's early-regrant section.
    logic [LANES*OFF_W-1:0]  off_q;
    logic [LANES-1:0]        mask_q;
    logic [ROW_W-1:0]        row_q;
    logic [TAG_W-1:0]        tag_q;
    logic [1:0]              op_q;
    logic [1:0]              size_q;
    logic                    sgn_q;
    logic                    nowr_q;

    // no-reset: the operand record is read only while sel_valid_q (reset) is
    // set, and is loaded in full at every grant.
    always_ff @(posedge clk) begin
        if (grant) begin
            off_q     <= cmd_off_q;
            mask_q    <= cmd_mask_q;
            row_q     <= cmd_row_q;
            tag_q     <= cmd_tag_q;
            op_q      <= cmd_op_q;
            size_q    <= cmd_size_q;
            sgn_q     <= cmd_signed_q;
            nowr_q    <= cmd_compose_only_q;
        end
    end

    // ---- the payload row burst ----------------------------------------------
    // One row per cycle off the pin, starting on the grant cycle itself (THE
    // PAYLOAD IS A ROW-ADDRESSED MLAB in the header carries the just-in-time
    // and no-collision arguments).
    // `pay_row_q` names the row the NEXT cycle writes; the grant cycle's own row
    // is row 0, taken combinationally so the burst needs no start state.
    logic [BEATS-1:0] pay_row_q;
    logic [BEATS-1:0] pay_row_wr;

    assign pay_row_wr = grant ? BEAT0_OH : pay_row_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            pay_row_q <= '0;
        end else begin
            // The shift runs the one-hot off the top after the last row, and a
            // regrant cannot land inside the burst (N >= BEATS), so the two arms
            // never contend.
            pay_row_q <= pay_row_wr << 1;
        end
    end

    // ---- the payload store -------------------------------------------------
    // BEATS rows of one phase group each, written one row per cycle by the
    // burst above and read one row per cycle by the select stage — the shape an
    // MLAB is, so it is one rather than BEATS*GRP_DATA_W flops behind a BEATS:1
    // mux. The wrapper's read is ASYNCHRONOUS, so `sel_data` stands in the
    // select stage's own cycle exactly as the mux output did: no schedule
    // moves, and the boundary this unit publishes is still the beat-group rank.
    //
    // The same-address prohibition of the wrapper's input contract is
    // discharged by the walk, not by an interlock — see WHY NO READ EVER
    // COLLIDES WITH THE WRITE in the header, whose three cases cover every
    // wen-high cycle.
    //
    // BEATS == 1 IS A REGISTER, NOT AN ARRAY. A one-deep record has no read
    // address to form and no mux to delete, and `prim_ram_mlab` requires
    // DEPTH >= 2, so the degenerate shape keeps its single row in flops. Both
    // arms drive `sel_data` and nothing outside them can tell which is present.
    // BEATS is LANES / BEAT_LANES and must be a power of two for the array arm,
    // which the wrapper's own depth guard enforces.
    logic [GRP_DATA_W-1:0] sel_data;

    generate
    if (BEATS >= 2) begin : g_payload_mlab
        localparam int unsigned PAY_ADDR_W = $clog2(BEATS);

        logic [PAY_ADDR_W-1:0] pay_waddr;
        logic [PAY_ADDR_W-1:0] pay_raddr;

        // The burst one-hot and the live-phase one-hot, binary-encoded. Both
        // default to row 0 when their one-hot is clear: the write address is
        // then unused (`wen` is low with it) and the read address is then
        // presented but not captured.
        always_comb begin
            pay_waddr = '0;
            for (int unsigned p = 0; p < BEATS; p++) begin
                if (pay_row_wr[p]) begin
                    pay_waddr = p[PAY_ADDR_W-1:0];
                end
            end
        end

        always_comb begin
            pay_raddr = '0;
            for (int unsigned p = 0; p < BEATS; p++) begin
                if (sel_ph_oh_q[p]) begin
                    pay_raddr = p[PAY_ADDR_W-1:0];
                end
            end
        end

        prim_ram_mlab #(
            .WIDTH(GRP_DATA_W),
            .DEPTH(BEATS)
        ) u_payload (
            .clk  (clk),
            .wen  (|pay_row_wr),
            .waddr(pay_waddr),
            .wdata(cmd_payload_beat_q),
            .raddr(pay_raddr),
            .rdata(sel_data)
        );
    end else begin : g_payload_row
        // no-reset: the row is read only through the select stage under
        // sel_valid_q (reset), and is written on the grant cycle itself.
        logic [GRP_DATA_W-1:0] pay_row0_q;

        always_ff @(posedge clk) begin
            if (pay_row_wr[0]) begin
                pay_row0_q <= cmd_payload_beat_q;
            end
        end

        assign sel_data = pay_row0_q;
    end
    endgenerate

    // ---- SELECT stage ------------------------------------------------------
    // One BEATS:1 mux over the record's flop half, terminating in the
    // beat-group rank and nothing else; the store-word leg comes off the
    // payload store above at the same phase index. Lanes within a phase are
    // contiguous, so each field's group is a contiguous slice. A multi-quarter
    // phase holds the selection on its own group for consecutive beats; what
    // changes beat to beat is the SERVE MASK.
    logic [GRP_OFF_W-1:0]  sel_off;
    logic [BEAT_LANES-1:0] sel_act;
    logic [BEAT_LANES-1:0] sel_srv;

    always_comb begin
        sel_off  = '0;
        sel_act  = '0;
        for (int unsigned b = 0; b < BEATS; b++) begin
            if (sel_ph_oh_q[b]) begin
                sel_off  = off_q [b*GRP_OFF_W  +: GRP_OFF_W];
                sel_act  = mask_q[b*BEAT_LANES +: BEAT_LANES];
            end
        end
    end

    // THE SERVE MASK: this beat's lanes that are active AND lie in the quarter
    // this beat serves. BEAT_LANES two-bit equalities against the already-muxed
    // phase slice — the whole per-beat cost of the walk on the lane side. It is
    // what the writeback beat face publishes as its serve mask and what gates
    // the compose merge's hit terms, so a lane is served on exactly one beat of
    // its phase.
    // At BANKED = 0 the served quarter IS the phase and no lane may be
    // excluded, so the mask degenerates to the active bits.
    always_comb begin
        sel_srv = sel_act;
        if (BANKED) begin
            for (int unsigned l = 0; l < BEAT_LANES; l++) begin
                sel_srv[l] = sel_act[l]
                    && (sel_off[l*OFF_W + OFF_W - QSEL_W +: QSEL_W] == sel_qsel);
            end
        end
    end

    // ---- the beat-group rank -----------------------------------------------
    // The live slice's offsets, serve mask and store words, plus everything
    // else the FABRIC-A stage needs about the operation: the controls that
    // steer the two directions, and the row and metadata that travel on to the
    // stage rank between the fabric halves. All of it is copied from the record
    // on every select cycle, which is what keeps the retiring operation's final
    // FABRIC-A beat correct across an overlapping regrant.
    //
    // THE WALK'S PER-BEAT PRODUCTS RIDE HERE TOO — the served quarter
    // (`bg_qsel_q`, the gather's 4:1 line select and the store's enable
    // placement), the serve mask (`bg_srv_q`, which REPLACES the raw active
    // bits: nothing downstream wants "active but not served") and the run's
    // last-beat marker (`bg_last_q`, which the fixed walk could derive from the
    // phase one-hot and this one cannot).
    logic [GRP_OFF_W-1:0]  bg_off_q;
    logic [BEAT_LANES-1:0] bg_srv_q;
    logic [GRP_DATA_W-1:0] bg_data_q;
    logic [1:0]            bg_op_q;
    logic                  bg_nowr_q;
    logic [1:0]            bg_size_q;
    logic                  bg_sgn_q;
    logic [ROW_W-1:0]      bg_row_q;
    logic [LANES-1:0]      bg_mask_q;
    logic [TAG_W-1:0]      bg_tag_q;
    logic [QSEL_W-1:0]     bg_qsel_q;
    logic                  bg_last_q;

    // no-reset: the rank is read only while bg_valid_q (reset) is set.
    // bg_nowr_q rides one more stage, to the array write enable.
    always_ff @(posedge clk) begin
        if (sel_valid_q) begin
            bg_off_q  <= sel_off;
            bg_srv_q  <= sel_srv;
            bg_data_q <= sel_data;
            bg_op_q   <= op_q;
            bg_nowr_q <= nowr_q;
            bg_size_q <= size_q;
            bg_sgn_q  <= sgn_q;
            bg_row_q  <= row_q;
            bg_mask_q <= mask_q;
            bg_tag_q  <= tag_q;
            bg_qsel_q <= sel_qsel;
            bg_last_q <= sel_last;
        end
    end

    // ---- the array and its one line source ---------------------------------
    // A GATHER reads the array on its grant cycle; the banks' output register
    // presents the line two cycles later, in time for fabric beat 0, and the
    // wrapper's hold semantics keep `rd_line_q` stable for the whole beat run.
    // It is the extraction's only source: a FILL installs and extracts nothing,
    // so the second source the extraction cone used to carry — and the
    // whole-line register that fed it — are gone.
    logic                  rd_en;
    logic                  wr_en;
    logic [ROW_W-1:0]      wr_row;
    logic [LINE_BITS-1:0]  wr_data;
    logic [LINE_BYTES-1:0] wr_be;
    logic [LINE_BITS-1:0]  rd_line_q;

    assign rd_en = grant && (cmd_op_q == OP_GATHER);

    l1_bank_array #(
        .LINES     (LINES),
        .LINE_WORDS(LINE_WORDS),
        .WORD_W    (WORD_W)
    ) u_banks (
        .clk      (clk),
        .rd_en    (rd_en),
        .rd_row   (cmd_row_q),
        .rd_line_q(rd_line_q),
        .wr_en    (wr_en),
        .wr_row   (wr_row),
        .wr_data  (wr_data),
        .wr_be    (wr_be)
    );

    // ---- the shared quarter select -----------------------------------------
    // ONE 4:1 mux of QUARTER_BITS, shared by all BEAT_LANES gather lanes: the
    // beat serves one quarter, so every lane it serves reads out of the same
    // 256-bit slice. This is the first of the gather's two selector levels and
    // the reason the second one shrank from 32-way to 8-way.
    //
    // At BANKED = 0 there is no quarter to pick and the source is the whole
    // line — the ONE place besides the write port where the parameter splits
    // the datapath.
    logic [MRG_BITS-1:0] rd_src;

    generate
    if (BANKED) begin : g_rd_quarter
        always_comb begin
            rd_src = '0;
            for (int unsigned b = 0; b < QUARTERS; b++) begin
                if (bg_qsel_q == b[QSEL_W-1:0]) begin
                    rd_src = rd_line_q[b*MRG_BITS +: MRG_BITS];
                end
            end
        end
    end else begin : g_rd_line
        assign rd_src = rd_line_q;
    end
    endgenerate

    // ---- shared word decode ------------------------------------------------
    // One MRG_SEL_W-to-MRG_WORDS one-hot per beat lane — a 3-to-8 over the
    // lane's word WITHIN THE SERVED QUARTER at the banked shape — decoded ONCE
    // and consumed twice: the extraction's AND-OR select takes it
    // combinationally here in FABRIC-A, and the store side takes a REGISTERED
    // copy of it into the compose rank, where it becomes the merge's per-word
    // hit term one stage later. Sharing the decode is why the store cut
    // registers the one-hot per lane rather than re-decoding offset bits into
    // FABRIC-B.
    //
    // The lane's QUARTER bits do not appear here at all: the quarter select
    // above already consumed them, and the serve mask guarantees every lane
    // this beat serves lies in the quarter that slice came from.
    logic [MRG_WORDS-1:0] word_oh [BEAT_LANES];

    // ---- FABRIC-A: the per-lane work, both directions ----------------------
    // Nothing here reaches the array: the gather half ends at the mid-rank and
    // the store half at the compose rank, both on the same pipeline stage.
    logic [WORD_W-1:0]     ex_word  [BEAT_LANES];
    logic [WORD_W-1:0]     sc_place [BEAT_LANES];
    logic [WORD_BYTES-1:0] sc_be    [BEAT_LANES];

    logic [OFF_W-1:0]  g_off  [BEAT_LANES];
    logic [WORD_W-1:0] g_data [BEAT_LANES];

    genvar gl;
    generate
    for (gl = 0; gl < BEAT_LANES; gl++) begin : g_lane
        // Per-lane views of the rank. Pure slices — no logic.
        assign g_off[gl]  = bg_off_q [gl*OFF_W  +: OFF_W];
        assign g_data[gl] = bg_data_q[gl*WORD_W +: WORD_W];

        assign word_oh[gl] = {{(MRG_WORDS-1){1'b0}}, 1'b1}
                                 << g_off[gl][BSEL_W +: MRG_SEL_W];

        // THE EXTRACTION. A GATHER takes the word the lane's own offset names,
        // through a one-hot AND-OR over the quarter slice that shares the
        // decode above with the store compose. This is the wide half of the
        // gather cone, and it ends at the mid-rank. A lane this beat does NOT
        // serve still extracts — harmlessly, since the beat's serve mask rides
        // the wb beat rank and excludes its slot at the consumer, and it will
        // extract again on the beat that does serve its quarter.
        always_comb begin
            ex_word[gl] = '0;
            for (int unsigned w = 0; w < MRG_WORDS; w++) begin
                ex_word[gl] = ex_word[gl]
                    | ({WORD_W{word_oh[gl][w]}} & rd_src[w*WORD_W +: WORD_W]);
            end
        end

        // STORE sub-word: place the lane's bytes at their offset and name them.
        // This is the narrow half of the store cone — per-lane only, before the
        // merge fans eight lanes across the quarter — and it ends at the
        // compose rank.
        always_comb begin
            sc_place[gl] = g_data[gl];
            case (g_off[gl][BSEL_W-1:0])
                2'd1:    sc_place[gl] = {g_data[gl][WORD_W-9:0],  8'b0};
                2'd2:    sc_place[gl] = {g_data[gl][WORD_W-17:0], 16'b0};
                2'd3:    sc_place[gl] = {g_data[gl][WORD_W-25:0], 24'b0};
                default: sc_place[gl] = g_data[gl];
            endcase
        end

        always_comb begin
            sc_be[gl] = {WORD_BYTES{1'b1}};
            case (bg_size_q)
                SZ_BYTE: sc_be[gl] = {{(WORD_BYTES-1){1'b0}}, 1'b1}
                                         << g_off[gl][BSEL_W-1:0];
                SZ_HALF: sc_be[gl] = {{(WORD_BYTES-2){1'b0}}, 2'b11}
                                         << g_off[gl][BSEL_W-1:0];
                default: sc_be[gl] = {WORD_BYTES{1'b1}};
            endcase
        end
    end
    endgenerate

    // ---- the mid-rank (the cut's GATHER half) ------------------------------
    // Placed where the extraction's width collapses: one word and one
    // byte-select pair per beat lane instead of a quarter's worth of candidate
    // words. Everything FABRIC-B's shaping, the writeback beat rank and the
    // completion pulse read lives here — the shaping controls, the beat's
    // placement and the result metadata included — because by the
    // time this stage's final beat runs, the beat-group rank has been reloaded
    // with an overlapping successor's beat 0.
    //
    // The shaping stage has no operation-dependent path at all: every reading
    // that reaches it is a per-lane extraction, so the byte-select bits are
    // always the lane's own and the size/signedness are always the operation's.
    logic [GRP_BSEL_W-1:0] a_bsel;

    always_comb begin
        a_bsel = '0;
        for (int unsigned l = 0; l < BEAT_LANES; l++) begin
            a_bsel[l*BSEL_W +: BSEL_W] = bg_off_q[l*OFF_W +: BSEL_W];
        end
    end

    // The served quarter as a one-hot, decoded once in FABRIC-A and registered
    // for both write-port users one stage down — the store's byte-enable
    // placement and the fill's install enable, which are the same steering.
    logic [QUARTERS-1:0] a_q_oh;

    always_comb begin
        a_q_oh = '0;
        for (int unsigned b = 0; b < QUARTERS; b++) begin
            if (bg_qsel_q == b[QSEL_W-1:0]) begin
                a_q_oh[b] = 1'b1;
            end
        end
    end

    logic [GRP_DATA_W-1:0] md_word_q;
    logic [GRP_BSEL_W-1:0] md_bsel_q;
    logic [1:0]            md_size_q;
    logic                  md_sgn_q;
    logic [1:0]            md_op_q;
    logic [LANES-1:0]      md_mask_q;
    logic [TAG_W-1:0]      md_tag_q;

    // The walk's per-beat products, one stage on from the beat-group rank. Both
    // directions read them: the serve mask is what the writeback beat face
    // publishes AND (through the compose rank's own copy) the merge's hit
    // terms, the quarter one-hot places the write port's byte enables, and the
    // last-beat marker publishes the completion pulse and both faces' end
    // markers.
    // They ride here for the same reason the result metadata does — by this
    // stage's final beat the beat-group rank carries a successor's beat 0.
    logic [QUARTERS-1:0]   md_q_oh_q;
    logic [BEAT_LANES-1:0] md_srv_q;
    logic                  md_last_q;

    // no-reset: the mid-rank is read only while md_valid_q (reset) is set —
    // the same qualified-by-valid pattern the record and the beat-group rank
    // use, one stage further down.
    always_ff @(posedge clk) begin
        if (bg_valid_q) begin
            for (int unsigned l = 0; l < BEAT_LANES; l++) begin
                md_word_q[l*WORD_W +: WORD_W] <= ex_word[l];
            end
            md_bsel_q <= a_bsel;
            md_size_q <= bg_size_q;
            md_sgn_q  <= bg_sgn_q;
            md_op_q   <= bg_op_q;
            md_mask_q <= bg_mask_q;
            md_tag_q  <= bg_tag_q;
            md_q_oh_q <= a_q_oh;
            md_srv_q  <= bg_srv_q;
            md_last_q <= bg_last_q;
        end
    end

    // ---- the compose rank (the cut's STORE half) ---------------------------
    // The same pipeline stage as the mid-rank, loaded under the same enable,
    // and kept as its own structure because the two halves are per-direction:
    // the mid-rank's consumers are qualified by `md_valid_q`, the compose
    // rank's by `cp_store_q`, and the resource ledger above charges each to the
    // direction that pays for it.
    //
    // Placed where the store's width collapses — a lane is still only its own
    // word one-hot, placed word and byte enables, BEFORE the merge fans eight
    // lanes across the served quarter's MRG_BYTES bytes. The WRITE ROW travels
    // here too: the retiring store's last compose write runs at G+N+2, one cycle
    // after an overlapping successor's first select cycle has reloaded
    // `bg_row_q`, so driving the banks from `bg_row_q` would land those bytes in
    // the successor's row.
    //
    // `cp_srv_q` is the beat's SERVED lanes, not its active ones: a lane whose
    // quarter this beat does not serve contributes nothing to this beat's merge
    // and lands on the beat that does serve it.
    logic [GRP_WOH_W-1:0]  cp_woh_q;
    logic [GRP_DATA_W-1:0] cp_place_q;
    logic [GRP_BE_W-1:0]   cp_be_q;
    logic [BEAT_LANES-1:0] cp_srv_q;
    logic [ROW_W-1:0]      cp_row_q;
    logic                  cp_store_q;
    logic                  cp_array_wr_q;
    logic                  cp_fill_q;

    // `cp_store_q` is the compose stage's store-beat valid: a straight
    // one-cycle delay of the FABRIC-A store-pending term, so it is exactly
    // "this cycle carries a scatter beat's merge". It gates the compose tap and
    // the grant rule; `cp_array_wr_q` is the same term minus the write-around
    // suppression and gates the array write alone, so a compose-only scatter
    // taps without storing. `cp_fill_q` is the fill's counterpart — "this cycle
    // carries an install beat" — and gates the array write, the skid pop and
    // the grant rule alike. The two can never both be set: the stage they
    // describe carries one operation's beat. All three are reset because they
    // gate a port directly — everything else in this rank is qualified by them.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            cp_store_q    <= 1'b0;
            cp_array_wr_q <= 1'b0;
            cp_fill_q     <= 1'b0;
        end else begin
            cp_store_q    <= bg_store_pending;
            cp_array_wr_q <= bg_store_pending && !bg_nowr_q;
            cp_fill_q     <= bg_fill_pending;
        end
    end

    // no-reset: the compose rank's data is read only while cp_store_q (reset)
    // is set — the same qualified-by-valid pattern the mid-rank uses beside it.
    always_ff @(posedge clk) begin
        if (bg_valid_q) begin
            for (int unsigned l = 0; l < BEAT_LANES; l++) begin
                cp_woh_q[l*MRG_WORDS +: MRG_WORDS] <= word_oh[l];
                cp_place_q[l*WORD_W  +: WORD_W]    <= sc_place[l];
                cp_be_q[l*WORD_BYTES +: WORD_BYTES] <= sc_be[l];
            end
            cp_srv_q <= bg_srv_q;
            cp_row_q <= bg_row_q;
        end
    end

    // ---- the grant rule's write-turnaround terms ---------------------------
    // A WRITER's — a scatter's or a fill's, which share one write window —
    // writes are outstanding from its grant (it is then in the select stage)
    // through its final COMPOSE beat. The stages it can occupy are tested,
    // each against the row IT holds, because at the regrant overlap they
    // carry different operations.
    //
    // EVERY TERM IS STAGE-OCCUPANCY HELD, so the window self-extends over a
    // walk of any length: a writer occupies the select stage for all N of its
    // select cycles, the beat-group stage for all N of its FABRIC-A beats and
    // the compose stage for all N of its writes, and each term is simply "that
    // stage is occupied by a writer whose row matches". Nothing here counts
    // beats, so N never appears.
    //
    // The SELECT-stage term is load-bearing only when a walk can be ONE beat
    // long, which is exactly BEATS == 1 (at BANKED = 1 the floor is BEATS == 4;
    // at BANKED = 0 every walk is BEATS beats). At N >= 2 it is subsumed by the
    // beat-group term on every GRANTABLE cycle: a grantable cycle with the
    // select stage occupied is the writer's LAST select cycle, and a last select
    // cycle is preceded by at least one earlier one, so the same writer — same
    // row — is also in the beat-group stage (two different operations cannot
    // occupy the two stages on a grantable cycle; the younger one's presence
    // makes the port busy). At N == 1 the writer is in the select stage a full
    // cycle before it reaches the beat-group stage, so the term is load-bearing
    // there and only there. The elaboration-time gate keeps the redundant ROW_W
    // equality out of the `cmd_stall` cone at the shipped shape.
    localparam bit SEL_TERM_LIVE = (BEATS == 1);

    assign sel_write_pending = sel_valid_q && ((op_q == OP_SCATTER)
                                               || (op_q == OP_FILL));
    assign bg_store_pending  = bg_valid_q  && (bg_op_q == OP_SCATTER);
    assign bg_fill_pending   = bg_valid_q  && (bg_op_q == OP_FILL);
    assign bg_write_pending  = bg_store_pending || bg_fill_pending;
    assign cmd_reads         = (cmd_op_q == OP_GATHER);

    assign cmd_port_conflict =
        (SEL_TERM_LIVE && sel_write_pending && cmd_reads && (cmd_row_q == row_q))
     || (bg_write_pending && cmd_reads && (cmd_row_q == bg_row_q))
     || ((cp_store_q || cp_fill_q) && cmd_reads && (cmd_row_q == cp_row_q));

    // ---- STORE COMPOSE: the per-byte merge (FABRIC-B) ----------------------
    // One BEAT_LANES-way AND-OR per byte OF THE SERVED QUARTER, launched from
    // the compose rank and terminating in the array's write port and in the
    // compose tap. A LANE HITS A BYTE when it is SERVED by this beat, its word
    // one-hot names that byte's word within the quarter, and its byte-enable
    // nibble names that byte; the byte's data is the OR of every hitting lane's
    // placed byte and its enable is the OR of the hits. Nothing here resolves an
    // ordering — §5.2 leaves a same-byte collision's value undefined unless
    // every colliding lane wrote the same value, and an OR reproduces that value
    // exactly. A byte no lane names has its enable clear and reads out of the OR
    // as zero, which nothing consumes: there is no re-circulated register byte
    // and no read-modify-write. An EMPTY phase's beat serves no lane at all, so
    // every enable is clear and the beat writes nothing.
    logic [MRG_BITS-1:0]   mrg_data;
    logic [MRG_BYTES-1:0]  mrg_be;
    logic [BEAT_LANES-1:0] byte_hit;

    always_comb begin
        mrg_data = '0;
        mrg_be   = '0;
        byte_hit = '0;
        for (int unsigned w = 0; w < MRG_WORDS; w++) begin
            for (int unsigned by = 0; by < WORD_BYTES; by++) begin
                for (int unsigned l = 0; l < BEAT_LANES; l++) begin
                    byte_hit[l] = cp_srv_q[l] && cp_woh_q[l*MRG_WORDS + w]
                                  && cp_be_q[l*WORD_BYTES + by];
                end
                for (int unsigned l = 0; l < BEAT_LANES; l++) begin
                    mrg_data[(w*WORD_BYTES + by)*8 +: 8] =
                        mrg_data[(w*WORD_BYTES + by)*8 +: 8]
                        | ({8{byte_hit[l]}} & cp_place_q[l*WORD_W + by*8 +: 8]);
                end
                mrg_be[w*WORD_BYTES + by] = |byte_hit;
            end
        end
    end

    // ---- the merge's line placement ------------------------------------------
    // The merge is a QUARTER wide and the array's write port is a LINE wide, so
    // the quarter reaches the line the same way a FILL beat does: REPLICATED
    // across all four quarters, with byte enables set only inside the one this
    // beat served. The replication is wires; the enables are the one-hot's
    // steering. `st_data` / `st_be` are what both the array write port and the
    // compose tap take, which is why the tap's line-wide shape survives the
    // narrowing unchanged.
    //
    // At BANKED = 0 the merge already spans the line and there is nothing to
    // place — the second and last of the parameter's datapath splits.
    logic [LINE_BITS-1:0]  st_data;
    logic [LINE_BYTES-1:0] st_be;

    generate
    if (BANKED) begin : g_st_quarter
        always_comb begin
            st_data = {QUARTERS{mrg_data}};
            st_be   = '0;
            for (int unsigned b = 0; b < QUARTERS; b++) begin
                if (md_q_oh_q[b]) begin
                    st_be[b*MRG_BYTES +: MRG_BYTES] = mrg_be;
                end
            end
        end
    end else begin : g_st_line
        assign st_data = mrg_data;
        assign st_be   = mrg_be;
    end
    endgenerate

    // ---- the array write port ----------------------------------------------
    // Two writers, both in the compose stage and mutually exclusive by
    // construction (the stage carries one operation's beat): a store's per-beat
    // compose, and a fill's per-beat install. The row comes from the compose
    // rank for both, so the retiring operation's last beats write ITS row and
    // not an overlapping successor's.
    //
    // A FILL BEAT NEEDS NO BEAT-SELECT DATAPATH OF ITS OWN, and the STORE now
    // reaches the port the same way. The fill's head beat is replicated across
    // the line and the byte enables of the quarter this beat owns select which
    // copy lands, so the skid's registers reach the write port's data through
    // wires alone and the only per-beat decode a fill pays for is `fill_be`, a
    // `QUARTER_BYTES`-wide enable steered by the SERVED-QUARTER one-hot — which
    // for a fill is the identity, phase p serving quarter p. What the two
    // writers DO share is the port itself: `wr_data` is a LINE-WIDE 2:1 between
    // the replicated fill beat and the replicated store merge, and `wr_be` the
    // same 2:1 between `fill_be` and `st_be`, both selected by `cp_fill_q`. That
    // mux is charged to the write port rather than to either writer, and
    // collapsing it — by giving the fill its own array write port, or by routing
    // fill data through the merge's OR — is a datapath change deliberately out
    // of scope here.
    //
    // A COMPOSE-ONLY SCATTER DRIVES NOTHING HERE. Its beats leave through the
    // tap and the array keeps whatever line that set holds — which is the
    // point: a written-around store's line is not resident, so installing its
    // bytes under the resident line's tag would fabricate a line that never
    // existed.
    logic [LINE_BYTES-1:0] fill_be;

    always_comb begin
        fill_be = '0;
        for (int unsigned b = 0; b < QUARTERS; b++) begin
            if (md_q_oh_q[b]) begin
                fill_be[b*QUARTER_BYTES +: QUARTER_BYTES] = BE_QUARTER;
            end
        end
    end

    always_comb begin
        wr_en   = 1'b0;
        wr_row  = cp_row_q;
        wr_data = st_data;
        wr_be   = st_be;
        if (cp_fill_q) begin
            wr_en   = 1'b1;
            wr_data = {BEATS{fill_beat_data_q}};
            wr_be   = fill_be;
        end else if (cp_array_wr_q) begin
            wr_en = 1'b1;
        end
    end

    // The skid advances on exactly the cycles the install consumes a beat.
    assign fill_beat_taken = cp_fill_q;

    // ---- the compose tap ----------------------------------------------------
    // The store side's export of the merge, one beat per cycle, registered
    // because a module's forward data edge is registered and because the merge
    // is this unit's widest cone. It fires for BOTH scatter variants: the array
    // write is what residency gates, never the write-through. It publishes
    // exactly what the write port takes, replication and all.
    //
    // `tap_last_q` marks the run's final beat, registered alongside the pulse it
    // qualifies from the walk's own last-beat marker. The consumer's record is
    // therefore delimited by the walk, not by a beat count restated on the other
    // side of the boundary — which is what lets one consumer serve every
    // N in [4, 16] with no schedule of its own.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            tap_valid_q <= 1'b0;
            tap_last_q  <= 1'b0;
        end else begin
            tap_valid_q <= cp_store_q;
            tap_last_q  <= cp_store_q && md_last_q;
        end
    end

    // no-reset: the tap payload is read only while tap_valid_q (reset) is set,
    // and every published beat loads it in full.
    always_ff @(posedge clk) begin
        if (cp_store_q) begin
            tap_data_q <= st_data;
            tap_be_q   <= st_be;
        end
    end

    // ---- FABRIC-B: byte shaping --------------------------------------------
    // Rotate the addressed byte down to bit 0, then size and sign/zero extend
    // under the operation-uniform size/signedness. BEAT_LANES copies, reused
    // every beat — the whole reason sub-word handling lives on the line side of
    // the crossing rather than in 32 lane-side copies.
    logic [WORD_W-1:0] md_word  [BEAT_LANES];
    logic [BSEL_W-1:0] md_bsel  [BEAT_LANES];
    logic [WORD_W-1:0] shp_rot  [BEAT_LANES];
    logic [WORD_W-1:0] shp_ext  [BEAT_LANES];

    genvar sl;
    generate
    for (sl = 0; sl < BEAT_LANES; sl++) begin : g_shape
        // Per-lane views of the mid-rank. Pure slices — no logic.
        assign md_word[sl] = md_word_q[sl*WORD_W +: WORD_W];
        assign md_bsel[sl] = md_bsel_q[sl*BSEL_W +: BSEL_W];

        always_comb begin
            shp_rot[sl] = md_word[sl];
            case (md_bsel[sl])
                2'd1:    shp_rot[sl] = {8'b0,  md_word[sl][WORD_W-1:8]};
                2'd2:    shp_rot[sl] = {16'b0, md_word[sl][WORD_W-1:16]};
                2'd3:    shp_rot[sl] = {24'b0, md_word[sl][WORD_W-1:24]};
                default: shp_rot[sl] = md_word[sl];
            endcase
        end

        always_comb begin
            shp_ext[sl] = shp_rot[sl];
            case (md_size_q)
                SZ_BYTE: shp_ext[sl] = {{(WORD_W-8){md_sgn_q & shp_rot[sl][7]}},
                                        shp_rot[sl][7:0]};
                SZ_HALF: shp_ext[sl] = {{(WORD_W-16){md_sgn_q & shp_rot[sl][15]}},
                                        shp_rot[sl][15:0]};
                default: shp_ext[sl] = shp_rot[sl];
            endcase
        end
    end
    endgenerate

    // ---- the completion pulse and the writeback beat rank ------------------
    // The gather side's two exports, on the same cycle at the run's end: the
    // COMPLETION PULSE, which every operation publishes, and the last beat of
    // the WRITEBACK BEAT RANK, which only a gather does. `gather_beat` is the
    // face's qualification at the source — a scatter's or a fill's beats must
    // never reach the gather buffer file's RAM write port, and that write
    // enable IS this valid.
    logic final_beat;
    logic gather_beat;
    assign final_beat  = md_valid_q && md_last_q;
    assign gather_beat = md_valid_q && (md_op_q == OP_GATHER);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            out_valid_q <= 1'b0;
            wbb_valid_q <= 1'b0;
            wbb_last_q  <= 1'b0;
        end else begin
            out_valid_q <= final_beat;
            wbb_valid_q <= gather_beat;
            wbb_last_q  <= gather_beat && md_last_q;
        end
    end

    // no-reset: the beat payload is read only while wbb_valid_q (reset) is set,
    // and every published beat loads it in full. A phase spanning k quarters
    // publishes k beats, each carrying the lanes whose quarter THAT beat serves
    // — the walk visits a quarter once per phase, so no lane is published twice
    // and none is missed, and a lane the beat does not serve rides along with a
    // meaningless extraction that `wbb_srv_q` excludes. An INACTIVE lane is
    // never served on any beat, which is what `out_mask_q` tells the consumer
    // to expect. The whole run becomes visible atomically (§5.2.1) not because
    // the writes coincide but because nothing reads a gather buffer's row
    // before its completion, and completion is the run's last beat.
    always_ff @(posedge clk) begin
        if (gather_beat) begin
            for (int unsigned l = 0; l < BEAT_LANES; l++) begin
                wbb_data_q[l*WORD_W +: WORD_W] <= shp_ext[l];
            end
            wbb_srv_q   <= md_srv_q;
            wbb_ph_oh_q <= md_ph_oh_q;
            wbb_tag_q   <= md_tag_q;
        end
    end

    // no-reset: the result metadata is read only when out_valid_q (reset) is
    // set. It comes from the MID-RANK, not the record and not the beat-group
    // rank: by this stage's final beat the record carries an overlapping
    // successor's operation and the beat-group rank carries that successor's
    // first beat.
    always_ff @(posedge clk) begin
        if (final_beat) begin
            out_op_q   <= md_op_q;
            out_mask_q <= md_mask_q;
            out_tag_q  <= md_tag_q;
        end
    end

endmodule
