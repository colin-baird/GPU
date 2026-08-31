// tb_mem_port_splitter_directed — the directed L1 suite for the settled
// per-SM port splitter (rtl/core/mem_port_splitter.sv), run against the real
// unit.
//
// The scenarios live in splitter_directed.h so the mutation gate
// (tb_mem_port_splitter_mutant.cpp) runs exactly these, unmodified, against
// deliberately broken copies of the unit.
//
// rtl/formal/mem_port_splitter_sva.sv is bound in, together with the checkers
// of the fifo_reg ticket queue and the fifo_ram beat queues the unit is built
// out of, so every cycle driven below is additionally checked against the
// port-face contract re-derived from the two faces alone.
//
// TWO ELABORATIONS. The four-channel default is the validated soc shape; the
// single-channel build is the degenerate one the parameter list declares legal
// (the decode folds to a constant and the reorder core never reorders), and it
// takes a different elaboration path through the module, so the scenarios that
// do not need a second channel run against it too.
//
// Built in both --x-assign 0 and --x-assign unique (contract rule 5).
#include "splitter_directed.h"

#include "Vmem_port_splitter.h"
#include "Vmem_port_splitter_one.h"
#include "verilated.h"

namespace {
constexpr int kFour = 4;
constexpr int kOne = 1;
}  // namespace

TEST_CASE("MemPortSplitter: reset leaves both faces quiet and the splitter idle",
          "[rtl][mem][splitter]") {
    splitter_tb::scenario_reset<Vmem_port_splitter, kFour>();
}

TEST_CASE("MemPortSplitter: the presenter is cut-through and never idles while "
          "the head channel has a beat", "[rtl][mem][splitter]") {
    splitter_tb::scenario_presenter_cut_through<Vmem_port_splitter, kFour>();
}

TEST_CASE("MemPortSplitter: a later read on a fast channel never overtakes an "
          "older one", "[rtl][mem][splitter]") {
    splitter_tb::scenario_head_of_line_order<Vmem_port_splitter, kFour>();
}

TEST_CASE("MemPortSplitter: a stalled channel holds its command and never "
          "blocks another channel", "[rtl][mem][splitter]") {
    splitter_tb::scenario_route_and_skid_backpressure<Vmem_port_splitter,
                                                      kFour>();
}

TEST_CASE("MemPortSplitter: the write-admission gate holds only a new burst at "
          "the bound and never a read", "[rtl][mem][splitter]") {
    splitter_tb::scenario_write_gate_bound<Vmem_port_splitter, kFour>();
}

TEST_CASE("MemPortSplitter: forty-four beats buffered on one channel behind an "
          "older ticket are all presented in order", "[rtl][mem][splitter]") {
    splitter_tb::scenario_worst_case_fill<Vmem_port_splitter, kFour>();
}

TEST_CASE("MemPortSplitter: a randomized cross-channel storm holds issue order, "
          "conservation and idle", "[rtl][mem][splitter]") {
    splitter_tb::scenario_random_storm<Vmem_port_splitter, kFour>(0x0D15EA5Eu,
                                                                  4000);
    splitter_tb::scenario_random_storm<Vmem_port_splitter, kFour>(0xB16B00B5u,
                                                                  4000);
}

// ---- the degenerate single-channel elaboration ----------------------------
TEST_CASE("MemPortSplitter: the single-channel build is a registered "
          "pass-through that still keeps every invariant",
          "[rtl][mem][splitter]") {
    splitter_tb::scenario_reset<Vmem_port_splitter_one, kOne>();
    splitter_tb::scenario_presenter_cut_through<Vmem_port_splitter_one, kOne>();
    splitter_tb::scenario_write_gate_bound<Vmem_port_splitter_one, kOne>();
    splitter_tb::scenario_random_storm<Vmem_port_splitter_one, kOne>(0x1CE1CEu,
                                                                     3000);
}
