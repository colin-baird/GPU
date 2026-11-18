// issue_pkg: the issue stage's types and geometry: the per-warp instruction-buffer head
// entry the warp scheduler consumes, the writeback-bitmap offsets and issue spacings it
// schedules against, and its per-warp diagnostic enum.
//
// Spec: §4.2, §4.3, §4.7 (offset table), §8.
// Sim: the default-configuration values of sim/include/gpu_sim/timing/execution_unit.h
// and WarpScheduler (sim/include/gpu_sim/timing/warp_scheduler.h). The sim derives these
// from SimConfig at runtime; the RTL pins the defaults, so changing a sim geometry default
// is a change to this package.
//
// dispatch_pkg holds what the scheduler produces (dispatch_bundle_t and the unit-local
// `op` encodings); nothing here re-declares a bundle field's encoding.
//
// A package may not reference another package (rtl_coding_standard.md § Packages), so
// NUM_WARPS / WARP_W / DEST_W / UNIT_W / OP_W restate dispatch_pkg's copies, and
// WB_OFF_SFU, WB_OFF_DIVIDE and SPACING_SFU are written as numbers with their
// dispatch_pkg derivation beside them.
//
// Invariants:
//   1. WB_OFF_ALU / _MULTIPLY / _SFU / _DIVIDE equal the spec §4.7 offset table.
//   2. BITMAP_LEN == WB_OFF_DIVIDE + 1, the largest offset the refuse test reads.
//   3. IB_ENTRY_W == $bits(ib_entry_t).
//   4. issue_outcome_e matches the sim's SchedulerIssueOutcome value for value.
//
// UNUSEDPARAM waiver: the scheduler, scoreboard and TBs each use a subset.
/* verilator lint_off UNUSEDPARAM */
package issue_pkg;

    // ---- warp/register geometry (spec §3, §7; == dispatch_pkg's copies) -----
    localparam int NUM_WARPS = 8;               // MAX_WARPS (spec §3)
    localparam int WARP_W    = 3;               // $clog2(NUM_WARPS)
    localparam int DEST_W    = 5;               // RV32 architectural reg id
    localparam int NUM_REGS  = 32;              // per-thread registers (§7)
    localparam int UNIT_W    = 3;               // dispatch_pkg::exec_unit_e
    localparam int OP_W      = 10;              // dispatch_pkg::OP_W

    // ---- scoreboard counter width (spec §8) --------------------------------
    // Width of the per-warp outstanding tensor / copy / LSU counters. Their issue gates cap
    // them at tensor_fifo_depth / copy_fifo_depth / gather_entries, which
    // SimConfig::validate() holds <= 255, so no legal configuration wraps; no saturation.
    localparam int OUTSTANDING_W = 8;

    // ---- the binding writeback-slot bitmap (spec §4.3/§4.7) ----------------
    // A shifting array of reserved future writeback cycles: bit i means a writeback is
    // promised i cycles from now, and the array shifts toward bit 0 on every non-frozen
    // cycle. Every index the issue stage touches is a constant WB_OFF_*.
    localparam int BITMAP_LEN   = 280;

    // ---- issue→writeback reserved-slot offsets (spec §4.7 offset table) ----
    // Cycles from the ELIG evaluation to the cycle the writeback arbiter consumes the
    // result: the four registered issue-path edges (elig -> select -> act -> operand collect
    // -> accept) plus the unit's depth from its accept. A candidate is refused when the bit
    // at its offset is claimed; the issuing op claims it (§4.7). Global LDST loads,
    // TMMA/TMEMLD/TMEMZ, CPASYNC and any op without rd reserve nothing.
    localparam int WB_OFF_ALU      = 8;    // 4 issue edges + EX0..EX3 (3) + 1 to the
                                           // arbiter; TMEMRD retires here too
    localparam int WB_OFF_MULTIPLY = 15;   // 4 + multiply_pipeline_stages (4)
                                           // + (drain groups (8) - 1)
    localparam int WB_OFF_SFU      = 28;   // dispatch_pkg::SFU_OCCUPANCY (24)
                                           // + 4 issue edges
    localparam int WB_OFF_DIVIDE   = 279;  // dispatch_pkg::DIV_WC_COMPUTE
                                           // (272) + 7: the worst-case slot; the
                                           // drain is usually earlier (§4.6)
    // The bitmap offset a reservable SHLD claims (spec §4.3, SHLD reserved-writeback gate;
    // the sim's WarpScheduler::smem_wb_offset_). Written as POP_OFF_SHLD + BRAM capture (1)
    // + fast-load service (32/banks + the read network's cut = 3) + result present (1).
    // The SMEM unit holds nothing to this slot: it presents each SHLD when it completes,
    // and a result off its slot arbitrates as an LDST-typed source (§4.7).
    localparam int WB_OFF_SHLD     = 14;

    // The SHLD pop distance the pipelined half of the §4.3 reservability predicate looks
    // ahead by (the sim's WarpScheduler::smem_pop_offset_). Written as 4 issue edges +
    // addr-gen beats (WARP_SIZE / num_ldst_units = 4) + FIFO pop (1).
    localparam int POP_OFF_SHLD    = 9;

    // ---- per-unit issue spacing (spec §4.3 unit_busy_ countdowns) ----------
    // Cycles a unit refuses a second issue after accepting one; scheduler-side bookkeeping,
    // not a downstream busy poll. MULTIPLY, SFU and LDST hold one op in a single front-end
    // slot that each accept overwrites. warp_scheduler arms every countdown, and
    // DIV_TRAVEL_WINDOW, from its ACT rank with the value minus 2.
    localparam int SPACING_MULTIPLY = 8;   // ceil(32 / num_multiply_lanes(4))
    localparam int SPACING_SFU      = 24;  // dispatch_pkg::SFU_OCCUPANCY —
                                           // groups(16) + pipe depth(8)
    localparam int SPACING_LDST     = 4;   // ceil(32 / num_ldst_units(8)):
                                           // the addr-gen cadence, shared by
                                           // global and shared-memory ops

    // DIVIDE occupancy is data-dependent, so DIV issue gates on `countdown OR
    // divide_unit.busy_q`. This window covers the evaluations at N+1..N+4 after an issue
    // evaluated at N, before busy_q is observable at N+5; it is the only thing refusing a
    // second DIV in that gap, so it is exact (spec §4.3).
    localparam int DIV_TRAVEL_WINDOW = 5;

    // ---- §4.3 occupancy-cap defaults ----------------------------------------
    localparam int LDST_FIFO_ENTRIES = 4;    // lsu_cluster.FIFO_ENTRIES
    localparam int SMEM_FIFO_DEPTH   = 4;    // smem_pkg::FIFO_DEPTH
    localparam int TENSOR_FIFO_DEPTH = 128;  // tensor_pkg::TENSOR_FIFO_DEPTH
    localparam int COPY_FIFO_DEPTH   = 16;   // copy_engine.FIFO_DEPTH

    // ---- the instruction-buffer head entry (spec §4.2/§4.3) ----------------
    // The head face is two entries per warp (hd0 head, hd1 behind it): ELIG evaluates both
    // so one warp can issue every cycle through the three-rank issue path. One pop advances
    // the pair by one; a one-instruction buffer presents hd0 with hd1 invalid. The entry
    // is a dispatch_bundle_t minus `warp` and `active_mask`, plus the static prediction
    // and pre-decoded class flags that keep decoders out of the eligibility cone.
    typedef struct packed {
        logic [31:0]       pc;
        logic [UNIT_W-1:0] unit;    // dispatch_pkg::exec_unit_e by value
        logic [OP_W-1:0]   op;      // the unit-local operation select
        logic              has_rd;
        logic [DEST_W-1:0] rd;
        logic [DEST_W-1:0] rs1;
        logic [DEST_W-1:0] rs2;     // TMMA's rd-field source rides here
                                    // (a decode-side field mux, §4.4)
        logic [31:0]       imm;

        // --- static branch prediction (spec §4.2) ---------------------------
        // Backward branches and JAL predict taken, JALR not; the target is always pc + imm.
        // A named bit rather than op[7]: JOIN sets the shadow and its class leaves op[7] unused.
        logic              predicted_taken;

        // --- pre-decoded class flags ----------------------------------------
        // Issue gates (barrier / twait / cpwait / shadow / memory class) and
        // issue-consumed arms (barrier park, side-state writes, panic registration).

        // BARRIER, custom-2 funct3=0x0 (§2.5). Issue-consumed: parks the warp
        // until every active warp has arrived.
        logic              is_barrier;
        // GBARRIER, custom-2 funct3=0x7 (§4.9.1). Parks on the grid plane;
        // release comes from outside the SM.
        logic              is_gbarrier;
        // TWAIT, custom-0 funct3=0x4 (§2.2). Ineligible while the warp's
        // outstanding-tensor counter is > imm.
        logic              is_twait;
        // CPWAIT, custom-2 funct3=0x6 (§2.7.3). The same gate on the
        // outstanding-copy counter.
        logic              is_cpwait;
        // TMEMBASE, custom-2 funct3=0x1 (§2.2). Issue-consumed: writes the
        // per-warp TMEM base register.
        logic              is_tmembase;
        // EBREAK (§4.8.3). Issue-consumed: registers a panic cause.
        logic              is_ebreak;
        // No legal decode (§4.8.3). Issue-consumed: registers a panic cause.
        logic              is_invalid;
        // ECALL (§6.5). Dispatched on UNIT_SYSTEM, where `opcol` retires the
        // warp; the scheduler reads it for its §4.8.3 retirement set, never as a gate.
        logic              is_ecall;
        // Enters the branch shadow at issue (§4.3): BRANCH, JAL, JALR and JOIN
        // (which may redirect, §2.6). SETRPC does not.
        logic              shadow_setting;
        // TMEM writer: TMMA, TMEMLD, TMEMZ. Increments the outstanding-tensor
        // counter at issue and gates on the tensor FIFO occupancy (§4.3, §8).
        logic              is_tensor_writer;
        // CPASYNC, custom-2 funct3=0x4 (§2.7.2). Increments the outstanding-copy
        // counter at issue and gates on the copy FIFO occupancy.
        logic              is_cpasync;
        // CPSHAPE, custom-2 funct3=0x5 (§2.7.1). Runs on the ALU with has_rd = 0;
        // drives the cps_valid_q marker by which copy_dispatch latches the shape.
        logic              is_cpshape;
        // SETRPC, custom-0 funct3=0x5 (§2.6). Dispatches as an ADD with has_rd = 0,
        // so this flag is what tells reconv_stack (via the issue-stage arm face)
        // to arm the per-warp rpc at pc + imm.
        logic              is_setrpc;
        // TMEMRD, custom-0 funct3=0x2 (§7.1). Gated only by the row-parity
        // read-port check (§4.3), never by the outstanding-tensor counter.
        logic              is_tmemrd;

        // Memory classification by decoded type (§2.4, §4.3, §5.2, §8): is_load /
        // is_store give the direction, is_shared the path; a global op is
        // (is_load | is_store) & ~is_shared. Decoded type, not lane behavior, so a
        // fully inactive SHLD is still classified shared.
        logic              is_load;
        logic              is_store;
        logic              is_shared;
    } ib_entry_t;

    // Width of ib_entry_t as the field sum, usable in a parameter position on
    // every frontend; the trailing 17 is the class flags.
    localparam int IB_ENTRY_W = 32 + UNIT_W + OP_W + 1 + DEST_W + DEST_W
                              + DEST_W + 32 + 1 + 17;   // 111

    // ---- the pending-source face beside each entry (§8, §4.3) ---------------
    // One committed pending bit per register field the RAW/WAW check reads,
    // maintained by `instr_buffer`; bit indices below.
    localparam int IB_PEND_W   = 3;
    localparam int IB_PEND_RS1 = 0;
    localparam int IB_PEND_RS2 = 1;
    localparam int IB_PEND_RD  = 2;

    // ---- per-warp issue diagnostic (TB observability) ----------------------
    // Why each warp did or did not issue on a cycle; no gate reads it. Value for value
    // the sim's SchedulerIssueOutcome (sim/include/gpu_sim/timing/warp_scheduler.h),
    // including SMEM_STORE_DRAIN (the §5.7 TMMA/TMEMLD store-drain gate) past ISSUED.
    // At most one warp per cycle reports ISSUED.
    typedef enum logic [4:0] {
        ISO_INACTIVE           = 5'd0,
        ISO_BUFFER_EMPTY       = 5'd1,
        ISO_BRANCH_SHADOW      = 5'd2,
        ISO_SCOREBOARD         = 5'd3,
        ISO_UNIT_BUSY_ALU      = 5'd4,
        ISO_UNIT_BUSY_MULTIPLY = 5'd5,
        ISO_UNIT_BUSY_DIVIDE   = 5'd6,
        ISO_UNIT_BUSY_SFU      = 5'd7,
        ISO_UNIT_BUSY_LDST     = 5'd8,
        ISO_LSU_OUTSTANDING    = 5'd9,
        ISO_UNIT_BUSY_TENSOR   = 5'd10,
        ISO_UNIT_BUSY_COPY     = 5'd11,
        ISO_AT_BARRIER         = 5'd12,
        ISO_AT_GBARRIER        = 5'd13,
        ISO_AT_TWAIT           = 5'd14,
        ISO_AT_CPWAIT          = 5'd15,
        ISO_TMEM_PORT_PARITY   = 5'd16,
        ISO_READY_NOT_SELECTED = 5'd17,
        ISO_ISSUED             = 5'd18,
        ISO_SMEM_STORE_DRAIN   = 5'd19
    } issue_outcome_e;

    localparam int OUTCOME_W = 5;

endpackage
/* verilator lint_on UNUSEDPARAM */
