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

    localparam int TENSOR_ARRAY_DIM    = 16;
    localparam int TENSOR_ACT_W        = 8;   // INT8 operands
    localparam int TENSOR_ACC_W        = 32;  // INT32 partial sums
    localparam int TENSOR_ROW_BITS     = TENSOR_ARRAY_DIM * TENSOR_ACT_W;  // 128
    localparam int TENSOR_OUT_ROW_BITS = TENSOR_ARRAY_DIM * TENSOR_ACC_W;  // 512

    // Tensor Memory geometry (spec 7.1). The 32 columns are what the sim and
    // the spec call TMEM "banks" (gpu_sim TMEM_BANKS == TMEM_COLS); one row is
    // 32 INT32 accumulators. TMEM_ROWS mirrors SimConfig::tmem_rows at its
    // default, and TMEM_ROW_W is the spec's 12-bit imm12 row index, so a
    // resolved row can exceed TMEM_ROWS and must be clamp-handled.
    //
    // The two TMEM_ROWS/2 slices tensor_mem builds out of these constants are
    // the PHYSICAL ROW PARITIES (even rows / odd rows, selected by row bit 0).
    // They are unrelated to spec 9.1's software "accumulator parities", which
    // are contiguous row RANGES a kernel double-buffers; an accumulator parity
    // spans both physical row parities uniformly.
    localparam int TMEM_ROWS          = 512;
    localparam int TMEM_COLS          = 32;
    localparam int TMEM_ROW_W         = 12;
    localparam int TMEM_FULL_ROW_BITS = TMEM_COLS * TENSOR_ACC_W;  // 1024
    // Accumulate read-modify-write depth: read address presented (c0) -> RAM q
    // registered (c1) -> 16 wrapping-INT32 adds, sum registered (c2) -> write
    // presented (c3). Mirrors SimConfig::tmem_rmw_pipeline_depth (spec 4.6.1);
    // the depth being ODD is architectural — it keeps the RMW's own read and
    // write on opposite row parities every cycle.
    localparam int TMEM_RMW_PIPE      = 3;

endpackage
/* verilator lint_on UNUSEDPARAM */
