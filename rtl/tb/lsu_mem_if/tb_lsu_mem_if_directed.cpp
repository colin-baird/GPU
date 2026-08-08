// tb_lsu_mem_if_directed — the directed L1 suite for the composed
// external-memory path (rtl/core/lsu_mem_cluster.sv), run against the real
// units.
//
// The scenarios live in lsu_directed.h so the mutation gate
// (tb_lsu_mem_if_mutant.cpp) runs exactly these, unmodified, against a
// deliberately broken copy of the transport.
//
// rtl/formal/lsu_mem_if_sva.sv and rtl/formal/mem_bus_wrapper_sva.sv are both
// bound in, together with the checkers of the six fifo_reg instances the
// transport is built out of, so every cycle driven below is additionally
// checked against the boundary contract re-derived from the port activity
// alone.
//
// Built in both --x-assign 0 and --x-assign unique (contract rule 5).
#include "lsu_directed.h"

#include "Vlsu_mem_cluster.h"
#include "verilated.h"

TEST_CASE("LsuMemIf: reset leaves both faces quiet", "[rtl][mem][lsu]") {
    lsu_tb::scenario_reset<Vlsu_mem_cluster>();
}

TEST_CASE("LsuMemIf: twelve reads staged on consecutive cycles are all taken",
          "[rtl][mem][lsu]") {
    lsu_tb::scenario_read_slot_never_stalls<Vlsu_mem_cluster>();
}

TEST_CASE("LsuMemIf: the write queue's capacity and each record's own beats "
          "at the bus", "[rtl][mem][lsu]") {
    lsu_tb::scenario_write_stall_gate<Vlsu_mem_cluster>();
}

TEST_CASE("LsuMemIf: a read staged with a write wins the command channel",
          "[rtl][mem][lsu]") {
    lsu_tb::scenario_read_over_write_same_cycle<Vlsu_mem_cluster>();
}

TEST_CASE("LsuMemIf: a read never preempts a burst in flight",
          "[rtl][mem][lsu]") {
    lsu_tb::scenario_read_never_preempts_a_burst<Vlsu_mem_cluster>();
}

TEST_CASE("LsuMemIf: fill beats are presented once while the metadata head "
          "waits", "[rtl][mem][lsu]") {
    lsu_tb::scenario_split_and_pop_at_leisure<Vlsu_mem_cluster>();
}

TEST_CASE("LsuMemIf: a mixed storm holds the completion pairing and the bus "
          "write order", "[rtl][mem][lsu]") {
    lsu_tb::scenario_mixed_storm<Vlsu_mem_cluster>();
}
