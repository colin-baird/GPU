// tensor_pkg — tensor-cluster constants. Names mirror the sim where a
// counterpart exists (TENSOR_ARRAY_DIM == gpu_sim types.h TENSOR_ARRAY_DIM;
// the sim's config validates tensor_array_dim == 16 in v1, so these are
// fixed localparams, not module parameters).
//
// UNUSEDPARAM waiver: this package serves several tops (tensor_array,
// tensor_mem, the synthesis probes), each of which uses a different subset of
// its constants — Verilator's per-top unused-parameter check therefore fires
// on every constant the top under lint happens not to need, which is a
// property of the file list, not a defect in the package.
/* verilator lint_off UNUSEDPARAM */
package tensor_pkg;

    localparam int TENSOR_ARRAY_DIM    = 8;
    localparam int TENSOR_ACT_W        = 8;   // INT8 operands
    localparam int TENSOR_ACC_W        = 32;  // INT32 TMEM accumulators
    localparam int TENSOR_ROW_BITS     = TENSOR_ARRAY_DIM * TENSOR_ACT_W;  // 128
    localparam int TENSOR_OUT_ROW_BITS = TENSOR_ARRAY_DIM * TENSOR_ACC_W;  // 512

    // In-array partial-sum width, and why it is narrower than TENSOR_ACC_W.
    //
    // The array emits the RAW tile product C = A*B; the cross-tile `+=` is
    // TMEM's read-modify-write, downstream (spec 2.2 / 7.1). So every value
    // riding the PE grid — intermediate or final — is a dot product of at most
    // TENSOR_ARRAY_DIM signed INT8 products. A product spans [-16256, +16384],
    // giving |sum| <= DIM * 16384 = 262144 = 2^18, reached exactly by an
    // all-(-128)x(-128) column. Signed 19 bits misses that corner by one count
    // (+262143 is its maximum); signed 20 bits holds +/-2^19 with room to
    // spare, and every k <= DIM-term partial obeys the same bound, so there is
    // no transient-overflow case either.
    //
    // Structurally: a signed INT8 product fits in 2*TENSOR_ACT_W bits, and
    // summing TENSOR_ARRAY_DIM of them costs $clog2(TENSOR_ARRAY_DIM) more —
    // 16 + 4 = 20 at the default geometry, rescaling with it.
    //
    // TENSOR_ACC_W is untouched: TMEM accumulates in wrapping INT32, and the
    // array's exit sign-extends to it (tensor_core_cluster.sv). The narrowing
    // is therefore bit-exact — no representable tile value is lost.
    localparam int TENSOR_ARRAY_PSUM_W = 2 * TENSOR_ACT_W
                                       + $clog2(TENSOR_ARRAY_DIM);  // 20
    localparam int TENSOR_ARRAY_OUT_ROW_BITS =
        TENSOR_ARRAY_DIM * TENSOR_ARRAY_PSUM_W;  // 320

    // Tensor Memory geometry (spec 7.1). The TMEM_COLS columns (32 at the
    // shipped geometry) are what the sim and the spec call TMEM "banks"
    // (gpu_sim TMEM_BANKS == TMEM_COLS); one row is TMEM_COLS INT32
    // accumulators. TMEM_ROWS mirrors SimConfig::tmem_rows at its
    // default, and TMEM_ROW_W is the spec's 12-bit imm12 row index, so a
    // resolved row can exceed TMEM_ROWS and must be clamp-handled.
    //
    // The two TMEM_ROWS/2 slices tensor_mem builds out of these constants are
    // the PHYSICAL ROW PARITIES (even rows / odd rows, selected by row bit 0).
    // They are unrelated to spec 9.1's software "accumulator parities", which
    // are contiguous row RANGES a kernel double-buffers; an accumulator parity
    // spans both physical row parities uniformly.
    localparam int TMEM_ROWS          = 512;
    // One TMEM row holds the two column halves a TMMA.LO / TMMA.HI pair
    // writes (spec 2.2): TMEM_COLS moves with the array dimension.
    localparam int TMEM_COLS          = 2 * TENSOR_ARRAY_DIM;  // 32
    localparam int TMEM_ROW_W         = 12;
    localparam int TMEM_FULL_ROW_BITS = TMEM_COLS * TENSOR_ACC_W;  // 1024
    // Accumulate read-modify-write depth: read address presented (c0) -> RAM q
    // registered (c1) -> TENSOR_ARRAY_DIM wrapping-INT32 adds (one column
    // half), sum registered (c2) -> write
    // presented (c3). Mirrors SimConfig::tmem_rmw_pipeline_depth (spec 4.6.1);
    // the depth being ODD is architectural — it keeps the RMW's own read and
    // write on opposite row parities every cycle.
    localparam int TMEM_RMW_PIPE      = 3;

    // ---------------------------------------------------------------------
    // Schedule constants (spec 4.6.1's pinned timing derivation)
    //
    // TENSOR_MAC_PIPE is the tensor_mac_pipeline_depth knob: prim_mult8_s_p2's
    // two stages plus tensor_pe's fabric product re-register. It is the same
    // architectural constant rtl/core/tensor_array.sv carries as its local
    // MAC_PIPE.
    //
    // TENSOR_ARRAY_IN_STAGE is the array's BEAT-BUS INPUT REGISTER: one flop
    // stage on each of the weight and activation buses at the array's edge, so
    // the cross-module hop from the operand staging buffer terminates there
    // and the DIM-wide broadcast runs entirely inside the array's own
    // placement domain. It is a placement/timing term, not an architectural
    // one -- see the beat-bus input register note in tensor_array.sv. The
    // timing model carries the same stage (tensor_array_input_stage_depth).
    //
    // TENSOR_ARRAY_LAT is spec 4.6.1's in-array latency L, measured at the
    // array's PORT: the input stage, then an activation hops PE-to-PE across
    // TENSOR_ARRAY_DIM columns while its partial sum hops down
    // TENSOR_ARRAY_DIM rows, plus the feed-forward MAC pipe once (not once per
    // row). Activation row i is PRESENTED at the port at a_start + i and exits
    // at a_start + i + TENSOR_ARRAY_LAT.
    //
    // TENSOR_TMMA_LAT is the completion offset from a TMMA's weight-stream
    // start S to the cycle its LAST accumulated row write is presented -- the
    // uniform completion rule. Writing a_start = S + 1 and the last row
    // i = DIM-1: (S + DIM) + L + TMEM_RMW_PIPE. 55 at the defaults; the
    // timing model's tmma_completion_offset() computes the same cycle.
    //
    // TENSOR_MOVE_LAT is the sequencer's chain-point offset for a move whose
    // SMEM window is a single cycle -- a TMEMZ, which reads no scratchpad at
    // all: execute cycle S, chain point S+1, the bound the next op's order
    // countdown reads. The overwriting row write is presented -- and the op
    // retires -- one cycle later at S+2; no accumulate RMW. A TMEMLD's window
    // is its whole burst, so it chains at S + TENSOR_TMEMLD_BURST and retires
    // one cycle after that (spec 4.6.1's move timing box).
    //
    // TENSOR_RD_LEAD is tensor_stage's read-out depth: an operand row indexed
    // at cycle X is on the read port at X + TENSOR_RD_LEAD, so the stream
    // sequencer drives beat B's index TENSOR_RD_LEAD cycles before B. Three
    // stages -- INDEX CAPTURE, SELECT, MUX -- which is what lets the index
    // port register the sequencer's address on arrival instead of feeding a
    // cross-module combinational leg straight into the select decode.
    localparam int TENSOR_MAC_PIPE      = 3;
    localparam int TENSOR_ARRAY_IN_STAGE = 1;
    localparam int TENSOR_ARRAY_LAT = 2 * TENSOR_ARRAY_DIM + TENSOR_MAC_PIPE
                                    + TENSOR_ARRAY_IN_STAGE;
    localparam int TENSOR_TMMA_LAT  = TENSOR_ARRAY_DIM + TENSOR_ARRAY_LAT
                                    + TMEM_RMW_PIPE;
    localparam int TENSOR_MOVE_LAT  = 1;
    localparam int TENSOR_RD_LEAD   = 3;

    // ---------------------------------------------------------------------
    // Orchestrator command record (spec 4.6.1)
    //
    // One entry of the tensor orchestrator's single command FIFO: every queued
    // TMEM-writing op from every warp, in arrival order. TENSOR_CMD_W is 48
    // bits at the defaults, which is the "128 entries x ~50b" line the M10K
    // audit prices (resources/fpga_resource_budget.md).
    //
    // Correspondence with the sim's TensorOp (timing/tensor_unit.h), field for
    // field. RTL carries the five behavioral fields and omits the rest, which
    // exist there for trace/debug only:
    //     op            <- TensorOp::type       (InstructionType, narrowed to
    //                                            the three TMEM writers)
    //     warp          <- TensorOp::warp_id
    //     effective_row <- TensorOp::effective_row
    //     tmma_hi       <- TensorOp::tmma_hi
    //     a_base        <- TensorOp::a_base     (byte address; TMMA activation
    //                                            tile, TMEMLD burst base)
    //     b_base        <- TensorOp::b_base     (byte address; TMMA weight tile)
    //     -- omitted: tmem_row (the raw imm12 literal), pc, raw_instruction,
    //        issue_cycle -- none is read behaviorally by the unit.
    //
    // effective_row is the ISSUE-TIME-RESOLVED row, (tmem_base[warp] + imm12)
    // & 0xFFF (spec 2.2), never the raw literal: resolving at drain time would
    // mis-bind a since-rebased TMEMBASE against ops still queued ahead. It is
    // therefore <= 0xFFF and 12 bits is exact. The DRAIN's row sweep is a
    // different quantity: a TMMA walks effective_row + i for i in
    // 0..TENSOR_ARRAY_DIM-1, which reaches 4110 and needs 13 bits. That
    // arithmetic and the spec 7.1 out-of-range clamp belong to the CONSUMER
    // (the drain tracker), not to this record -- the field stays 12 bits.
    //
    // a_base/b_base are scratchpad BYTE addresses, so they span the whole
    // shared-memory address space (SMEM_SIZE_WORDS x 4 = 32 KB at the
    // defaults, spec 5.7 / the shared_mem_size_words config knob). The spec's
    // operand rule pins both to bank-row alignment, so the low
    // log2(shared_mem_banks x 4) bits are architecturally zero -- they are
    // carried anyway rather than pre-shifted, because the alignment is a
    // checked contract (PANIC_TENSOR_OPERAND_ALIGN at issue) rather than a
    // representation.
    //
    // MAX_WARPS mirrors the sim's MAX_WARPS (types.h): the spec's recommended
    // operating range is 4-8 resident warps and the hard ceiling is 8, so a
    // warp id is 3 bits. It belongs in a tree-wide root package rather than
    // here; move it to gpu_pkg when that package lands.
    localparam int MAX_WARPS       = 8;
    localparam int TENSOR_WARP_W   = 3;     // $clog2(MAX_WARPS)
    localparam int SMEM_SIZE_WORDS = 8192;  // 32 KB, spec 5.7 default
    localparam int SMEM_ADDR_W     = 15;    // $clog2(SMEM_SIZE_WORDS * 4)
    localparam int SMEM_BANKS      = 16;    // spec 5.7 shared_mem_banks
    localparam int TENSOR_OP_W     = 2;

    // A TMEMLD's burst length B (spec 2.2.1 / 4.6.1): the op moves one whole
    // TMEM row -- TMEM_COLS words, 32 at the shipped geometry -- and the
    // scratchpad delivers SMEM_BANKS words per aligned bank-row read, so the
    // burst is TMEM_FULL_ROW_BITS / (SMEM_BANKS x 32) reads on consecutive
    // cycles, 2 at the 16-bank default. Mirrors the sim's
    // tmemld_burst_cycles(). A burst of B > 1 assembles its earlier
    // returns in tensor_stage's assembly register and presents the whole row on
    // the last return; B = 1 degenerates to the straight-through single read.
    localparam int TENSOR_TMEMLD_BURST =
        TMEM_FULL_ROW_BITS / (SMEM_BANKS * 32);

    // Operand staging buffer capacity (spec 4.6.1 tensor_stage_pair_slots).
    // One slot is an activation tile plus a weight tile (2 x 256 B at the
    // default geometry). Two slots are what keeps the steady-state cadence at
    // TENSOR_ARRAY_DIM cycles/tile despite the start gate; one slot serializes
    // fill behind stream and is not a supported operating point.
    localparam int TENSOR_STAGE_PAIR_SLOTS = 2;

    typedef enum logic [TENSOR_OP_W-1:0] {
        TENSOR_OP_TMMA   = 2'd0,
        TENSOR_OP_TMEMLD = 2'd1,
        TENSOR_OP_TMEMZ  = 2'd2
    } tensor_op_e;

    typedef struct packed {
        tensor_op_e               op;             // [47:46]
        logic [TENSOR_WARP_W-1:0] warp;           // [45:43]
        logic [TMEM_ROW_W-1:0]    effective_row;  // [42:31]
        logic                     tmma_hi;        // [30]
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
