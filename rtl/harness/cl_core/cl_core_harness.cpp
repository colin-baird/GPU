// The instantiating translation unit of one `cl_core` elaboration's harness
// (cl_core_harness.h, TWO ELABORATIONS). Each harness library compiles this
// file once, and its CMake call names the elaboration through three
// definitions taken from the same arguments as its verilate() call, so the
// model, its header and its SM count cannot drift apart:
//   CL_CORE_MODEL         the Verilated class (the verilate() PREFIX)
//   CL_CORE_MODEL_HEADER  that class's header
//   CL_CORE_ELAB_NUM_SMS  the -GNUM_SMS the model was elaborated with
#include CL_CORE_MODEL_HEADER

#include "cl_core_harness_impl.h"

namespace rtl_harness {

static_assert(cl_core_geometry_matches<CL_CORE_MODEL, CL_CORE_ELAB_NUM_SMS>());

template class ClCoreHarnessT<CL_CORE_MODEL, CL_CORE_ELAB_NUM_SMS>;

}  // namespace rtl_harness
