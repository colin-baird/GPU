// tensor_pkg — tensor-cluster geometry, schedule constants and the orchestrator command record.
//
// Spec: §2.2, §2.2.1, §4.6.1, §5.7, §7.1.
// Sim: names mirror gpu_sim types.h and the SimConfig defaults (sim/include/gpu_sim/config.h);
// the sim's config validation pins tensor_array_dim to 16, so these are localparams, not
// module parameters.
//
// UNUSEDPARAM waiver: each top that reads this package (the tensor units and their
// synthesis probes) uses a different subset of it.
/* verilator lint_off UNUSEDPARAM */
package tensor_pkg;

    localparam int TENSOR_ARRAY_DIM    = 16;
    localparam int TENSOR_ACT_W        = 8;   // INT8 operands
    localparam int TENSOR_ACC_W        = 32;  // INT32 TMEM accumulators
    localparam int TENSOR_ROW_BITS     = TENSOR_ARRAY_DIM * TENSOR_ACT_W;  // 128
    localparam int TENSOR_OUT_ROW_BITS = TENSOR_ARRAY_DIM * TENSOR_ACC_W;  // 512

    // In-array sum width. The array emits the raw tile product (the cross-tile += is TMEM's
    // read-modify-write, spec §2.2 / §7.1), so every output lane is a sum of at most DIM
    // signed INT8 products: |sum| <= DIM * 2^14 = 2^18 (an all-(-128) column), which signed
    // 2*ACT_W + $clog2(DIM) bits hold and signed 19 bits do not. The array's exit
    // sign-extends to TENSOR_ACC_W (tensor_core_cluster acc_data), so the narrowing is exact.
    localparam int TENSOR_ARRAY_PSUM_W = 2 * TENSOR_ACT_W
                                       + $clog2(TENSOR_ARRAY_DIM);  // 20
    localparam int TENSOR_ARRAY_OUT_ROW_BITS =
        TENSOR_ARRAY_DIM * TENSOR_ARRAY_PSUM_W;  // 320

    // TMEM geometry (spec §7.1). TMEM_COLS is what the spec and sim call TMEM banks; TMEM_ROWS
    // is SimConfig::tmem_rows' default. TMEM_ROW_W is the 12-bit row index, so a resolved row
    // can exceed TMEM_ROWS and its consumer clamps it. tensor_mem's two halves are the physical
    // row parities (row bit 0), unrelated to spec §9.1's software accumulator parities.
    localparam int TMEM_ROWS          = 512;
    localparam int TMEM_COLS          = 32;
    localparam int TMEM_ROW_W         = 12;
    localparam int TMEM_FULL_ROW_BITS = TMEM_COLS * TENSOR_ACC_W;  // 1024
    // Accumulate read-modify-write depth (SimConfig::tmem_rmw_pipeline_depth, spec §4.6.1):
    // read address at c0, RAM q registered at c1, sum registered at c2, write presented at c3.
    // The odd depth keeps the RMW's own read and write on opposite row parities every cycle.
    localparam int TMEM_RMW_PIPE      = 3;

    // ---- schedule constants (spec §4.6.1) ----
    // MAC pipe depth (SimConfig::tensor_mac_pipeline_depth): prim_mult8_s_p3's operand,
    // multiply and product registers.
    localparam int TENSOR_MAC_PIPE      = 3;
    // Array input stage (SimConfig::tensor_array_input_stage_depth): tensor_array's edge flops.
    localparam int TENSOR_ARRAY_IN_STAGE = 1;
    // Adder-tree ranks per dot-product unit, output register included
    // (SimConfig::tensor_sum_pipeline_depth); tensor_dpu places them.
    localparam int TENSOR_SUM_PIPE      = 2;
    // L, the in-array latency at the array port: activation row i presented at a_start + i
    // is on the output flops L cycles later.
    localparam int TENSOR_ARRAY_LAT = TENSOR_ARRAY_IN_STAGE + TENSOR_MAC_PIPE
                                    + TENSOR_SUM_PIPE;
    // TMMA start S to its last accumulated row write presented: with a_start = S + 1 and row
    // DIM-1, (S + DIM) + L + TMEM_RMW_PIPE (TensorUnit::tmma_completion_offset()).
    localparam int TENSOR_TMMA_LAT  = TENSOR_ARRAY_DIM + TENSOR_ARRAY_LAT
                                    + TMEM_RMW_PIPE;
    // Chain-point offset of a TMEMZ: execute at S, chain point S+1, row write presented and op
    // retired at S+2. A TMEMLD chains at S + TENSOR_TMEMLD_BURST and retires one cycle later.
    localparam int TENSOR_MOVE_LAT  = 1;
    // tensor_stage read-out depth (index capture, select, mux): a row indexed at X is on the
    // read port at X + TENSOR_RD_LEAD, so the sequencer drives beat B's index that much early.
    localparam int TENSOR_RD_LEAD   = 3;

    // ---- orchestrator command record (spec §4.6.1) ----
    // MAX_WARPS mirrors the sim's MAX_WARPS (types.h).
    localparam int MAX_WARPS       = 8;
    localparam int TENSOR_WARP_W   = 3;     // $clog2(MAX_WARPS)
    localparam int SMEM_SIZE_WORDS = 8192;  // 32 KB, spec 5.7 default
    localparam int SMEM_ADDR_W     = 15;    // $clog2(SMEM_SIZE_WORDS * 4)
    localparam int SMEM_BANKS      = 16;    // spec 5.7 shared_mem_banks
    localparam int TENSOR_OP_W     = 2;

    // TMEMLD burst length B (spec §2.2.1): one 32-word TMEM row read as aligned bank rows of
    // SMEM_BANKS words on consecutive cycles (TensorUnit::tmemld_burst_cycles()). tensor_stage
    // holds the earlier returns and presents the whole row with the last.
    localparam int TENSOR_TMEMLD_BURST =
        TMEM_FULL_ROW_BITS / (SMEM_BANKS * 32);

    // Operand staging pair slots (SimConfig::tensor_stage_pair_slots): one slot is an
    // activation tile plus a weight tile. Two sustain the DIM-cycle tile cadence; one
    // serializes fill behind stream and is not a supported operating point.
    localparam int TENSOR_STAGE_PAIR_SLOTS = 2;

    typedef enum logic [TENSOR_OP_W-1:0] {
        TENSOR_OP_TMMA   = 2'd0,
        TENSOR_OP_TMEMLD = 2'd1,
        TENSOR_OP_TMEMZ  = 2'd2
    } tensor_op_e;

    // One entry of the single arrival-ordered command FIFO. Fields map to the sim's TensorOp
    // (timing/tensor_unit.h): op <- type, warp <- warp_id, and the four same-named fields;
    // TensorOp's trace-only fields (tmem_row, pc, raw_instruction, issue_cycle) are omitted.
    // effective_row is resolved at issue, (tmem_base[warp] + imm12) & 0xFFF (spec §2.2), so a
    // queued op never sees a later TMEMBASE; the TMMA row sweep and the §7.1 clamp belong to
    // tensor_drain.
    typedef struct packed {
        tensor_op_e               op;             // [47:46]
        logic [TENSOR_WARP_W-1:0] warp;           // [45:43]
        logic [TMEM_ROW_W-1:0]    effective_row;  // [42:31]
        logic                     tmma_hi;        // [30]
        // Scratchpad byte addresses (spec §5.7). The low bank-row bits are zero by the operand
        // alignment rule but are carried: the rule is checked at issue
        // (PANIC_TENSOR_OPERAND_ALIGN), not built into the representation.
        logic [SMEM_ADDR_W-1:0]   a_base;         // [29:15]
        logic [SMEM_ADDR_W-1:0]   b_base;         // [14:0]
    } tensor_cmd_t;

    // Width of tensor_cmd_t, written as the field sum so it is usable in a
    // parameter position on every frontend.
    localparam int TENSOR_CMD_W = TENSOR_OP_W + TENSOR_WARP_W + TMEM_ROW_W
                                + 1 + SMEM_ADDR_W + SMEM_ADDR_W;  // 48

    // Depth of the command FIFO (spec 4.6.1 / SimConfig::tensor_fifo_depth).
    localparam int TENSOR_FIFO_DEPTH = 128;

endpackage
/* verilator lint_on UNUSEDPARAM */
