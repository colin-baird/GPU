// tb_mem_bus_wrapper_mutant — the directed L1 suite run against one
// deliberately broken copy of the unit (tb/mem_bus_wrapper/mutants/
// mem_bus_wrapper_mut.sv), selected at build time by that file's mutation
// define.
//
// The scenarios are the SAME ones tb_mem_bus_wrapper_directed.cpp runs against
// the real unit, unmodified: what is under test here is the suite's ability to
// catch a wrong implementation, so a mutant-specific scenario would prove
// nothing. Each mutation's CTest runs exactly the scenario that must catch it
// and requires a Catch2 assertion failure (tb/tensor_cmd_fe/expect_tb_failure.sh).
//
// No SVA is bound into these builds. A bound property would abort the process
// on its own terms, and the question here is whether the SCENARIO catches the
// defect.
#include "mbw_directed.h"

#include "Vmem_bus_wrapper_mut.h"
#include "verilated.h"

TEST_CASE("MemBusWrapper: a command in flight holds the engine and its "
          "captured address (mutant)", "[rtl][mem][mbw][mutant]") {
    mbw_tb::scenario_stall_is_engine_busy<Vmem_bus_wrapper_mut>();
}

TEST_CASE("MemBusWrapper: a write burst is four masked beats and no completion "
          "(mutant)", "[rtl][mem][mbw][mutant]") {
    mbw_tb::scenario_write_burst_cadence<Vmem_bus_wrapper_mut>();
}

TEST_CASE("MemBusWrapper: a refused write beat is held rather than lost (mutant)",
          "[rtl][mem][mbw][mutant]") {
    mbw_tb::scenario_write_under_waitrequest<Vmem_bus_wrapper_mut>();
}

TEST_CASE("MemBusWrapper: each read beat is presented the cycle after it "
          "returns (mutant)", "[rtl][mem][mbw][mutant]") {
    mbw_tb::scenario_read_response_timing<Vmem_bus_wrapper_mut>();
}

TEST_CASE("MemBusWrapper: response timing counts beats rather than cycles "
          "(mutant)", "[rtl][mem][mbw][mutant]") {
    mbw_tb::scenario_read_beats_with_gaps<Vmem_bus_wrapper_mut>();
}

TEST_CASE("MemBusWrapper: twelve reads outstanding return in issue order "
          "(mutant)", "[rtl][mem][mbw][mutant]") {
    mbw_tb::scenario_pending_queue_at_depth<Vmem_bus_wrapper_mut>();
}
