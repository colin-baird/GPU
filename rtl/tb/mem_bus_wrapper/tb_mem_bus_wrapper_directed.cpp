// tb_mem_bus_wrapper_directed — the directed L1 suite for
// rtl/core/mem_bus_wrapper.sv, run against the real unit.
//
// The scenarios live in mbw_directed.h so the mutation gate
// (tb_mem_bus_wrapper_mutant.cpp) runs exactly these, unmodified, against a
// deliberately broken copy: what the gate tests is this suite's ability to
// catch a wrong implementation, which a mutant-specific scenario could not
// answer.
//
// rtl/formal/mem_bus_wrapper_sva.sv is bound in, so every cycle driven below is
// additionally checked against the bus contract re-derived from the port
// activity alone, and the pending-id queue's own checker comes along with it.
//
// Built in both --x-assign 0 and --x-assign unique (contract rule 5).
#include "mbw_directed.h"

#include "Vmem_bus_wrapper.h"
#include "verilated.h"

TEST_CASE("MemBusWrapper: reset leaves the engine idle and the bus quiet",
          "[rtl][mem][mbw]") {
    mbw_tb::scenario_reset<Vmem_bus_wrapper>();
}

TEST_CASE("MemBusWrapper: a command in flight holds the engine and its "
          "captured address", "[rtl][mem][mbw]") {
    mbw_tb::scenario_stall_is_engine_busy<Vmem_bus_wrapper>();
}

TEST_CASE("MemBusWrapper: a write burst is four masked beats and no completion",
          "[rtl][mem][mbw]") {
    mbw_tb::scenario_write_burst_cadence<Vmem_bus_wrapper>();
}

TEST_CASE("MemBusWrapper: a refused write beat is held rather than lost",
          "[rtl][mem][mbw]") {
    mbw_tb::scenario_write_under_waitrequest<Vmem_bus_wrapper>();
}

TEST_CASE("MemBusWrapper: each read beat is presented the cycle after it "
          "returns", "[rtl][mem][mbw]") {
    mbw_tb::scenario_read_response_timing<Vmem_bus_wrapper>();
}

TEST_CASE("MemBusWrapper: response timing counts beats rather than cycles",
          "[rtl][mem][mbw]") {
    mbw_tb::scenario_read_beats_with_gaps<Vmem_bus_wrapper>();
}

TEST_CASE("MemBusWrapper: twelve reads outstanding return in issue order",
          "[rtl][mem][mbw]") {
    mbw_tb::scenario_pending_queue_at_depth<Vmem_bus_wrapper>();
}

TEST_CASE("MemBusWrapper: the request and return directions are independent",
          "[rtl][mem][mbw]") {
    mbw_tb::scenario_interleaved_completions<Vmem_bus_wrapper>();
}
