// The instantiating translation unit of one `soc_top` elaboration's harness
// (soc_top_harness.h, ONE DRIVER, SEVERAL ELABORATIONS). Each harness library
// compiles this file once, and its CMake call names the elaboration through
// three definitions taken from the same arguments as its verilate() call, so
// the model, its header and its SM count cannot drift apart:
//   SOC_TOP_MODEL         the Verilated class (the verilate() PREFIX)
//   SOC_TOP_MODEL_HEADER  that class's header
//   SOC_TOP_ELAB_NUM_SMS  the -GNUM_SMS the model was elaborated with
#include SOC_TOP_MODEL_HEADER

#include "soc_top_harness_impl.h"

namespace rtl_harness {

static_assert(soc_top_geometry_matches<SOC_TOP_MODEL, SOC_TOP_ELAB_NUM_SMS>());

template class SocTopHarnessT<SOC_TOP_MODEL, SOC_TOP_ELAB_NUM_SMS>;

}  // namespace rtl_harness
