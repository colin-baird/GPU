// tb_mem_port_splitter_mutant — the directed L1 suite run against one
// deliberately broken copy of the splitter
// (tb/mem_port_splitter/mutants/mem_port_splitter_mut.sv), selected at build
// time by that file's mutation define.
//
// The scenarios are the SAME ones tb_mem_port_splitter_directed.cpp runs
// against the real unit, unmodified — the question is whether the SUITE catches
// a wrong implementation. No SVA is bound in: a bound property would abort the
// process on its own terms and would not answer that question.
//
// Only the four-channel elaboration runs here: every mutation arm is a claim
// about routing, ordering or the gate, and the degenerate single-channel build
// cannot express the first two at all.
#include "splitter_directed.h"

#include "Vmem_port_splitter_mut.h"
#include "verilated.h"

namespace {
constexpr int kFour = 4;
}  // namespace

TEST_CASE("MemPortSplitter: reset leaves both faces quiet and the splitter idle "
          "(mutant)", "[rtl][mem][splitter][mutant]") {
    splitter_tb::scenario_reset<Vmem_port_splitter_mut, kFour>();
}

TEST_CASE("MemPortSplitter: the presenter is cut-through and never idles while "
          "the head channel has a beat (mutant)",
          "[rtl][mem][splitter][mutant]") {
    splitter_tb::scenario_presenter_cut_through<Vmem_port_splitter_mut,
                                                kFour>();
}

TEST_CASE("MemPortSplitter: a later read on a fast channel never overtakes an "
          "older one (mutant)", "[rtl][mem][splitter][mutant]") {
    splitter_tb::scenario_head_of_line_order<Vmem_port_splitter_mut, kFour>();
}

TEST_CASE("MemPortSplitter: a stalled channel holds its command and never "
          "blocks another channel (mutant)", "[rtl][mem][splitter][mutant]") {
    splitter_tb::scenario_route_and_skid_backpressure<Vmem_port_splitter_mut,
                                                      kFour>();
}

TEST_CASE("MemPortSplitter: the write-admission gate holds only a new burst at "
          "the bound and never a read (mutant)",
          "[rtl][mem][splitter][mutant]") {
    splitter_tb::scenario_write_gate_bound<Vmem_port_splitter_mut, kFour>();
}

TEST_CASE("MemPortSplitter: forty-four beats buffered on one channel behind an "
          "older ticket are all presented in order (mutant)",
          "[rtl][mem][splitter][mutant]") {
    splitter_tb::scenario_worst_case_fill<Vmem_port_splitter_mut, kFour>();
}

TEST_CASE("MemPortSplitter: a randomized cross-channel storm holds issue order, "
          "conservation and idle (mutant)", "[rtl][mem][splitter][mutant]") {
    splitter_tb::scenario_random_storm<Vmem_port_splitter_mut, kFour>(
        0x0D15EA5Eu, 4000);
    splitter_tb::scenario_random_storm<Vmem_port_splitter_mut, kFour>(
        0xB16B00B5u, 4000);
}
