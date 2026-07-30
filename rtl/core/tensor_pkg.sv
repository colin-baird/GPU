// tensor_pkg — tensor-cluster constants. Names mirror the sim where a
// counterpart exists (TENSOR_ARRAY_DIM == gpu_sim types.h TENSOR_ARRAY_DIM;
// the sim's config validates tensor_array_dim == 16 in v1, so these are
// fixed localparams, not module parameters).
package tensor_pkg;

    localparam int TENSOR_ARRAY_DIM    = 16;
    localparam int TENSOR_ACT_W        = 8;   // INT8 operands
    localparam int TENSOR_ACC_W        = 32;  // INT32 partial sums
    localparam int TENSOR_ROW_BITS     = TENSOR_ARRAY_DIM * TENSOR_ACT_W;  // 128
    localparam int TENSOR_OUT_ROW_BITS = TENSOR_ARRAY_DIM * TENSOR_ACC_W;  // 512

endpackage
