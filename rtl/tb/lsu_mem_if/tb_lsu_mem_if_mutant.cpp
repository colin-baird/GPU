// tb_lsu_mem_if_mutant — the directed L1 suite run against one deliberately
// broken copy of the transport (tb/lsu_mem_if/mutants/lsu_mem_if_mut.sv),
// selected at build time by that file's mutation define. The bus wrapper below
// it is the real one: what is mutated is the unit under authorship.
//
// The scenarios are the SAME ones tb_lsu_mem_if_directed.cpp runs against the
// real units, unmodified — the question is whether the SUITE catches a wrong
// implementation. No SVA is bound in: a bound property would abort the process
// on its own terms and would not answer that question.
#include "lsu_directed.h"

#include "Vlsu_mem_cluster_mut.h"
#include "verilated.h"

TEST_CASE("LsuMemIf: twelve reads staged on consecutive cycles are all taken "
          "(mutant)", "[rtl][mem][lsu][mutant]") {
    lsu_tb::scenario_read_slot_never_stalls<Vlsu_mem_cluster_mut>();
}

TEST_CASE("LsuMemIf: the write queue's capacity and each record's own beats "
          "at the bus (mutant)", "[rtl][mem][lsu][mutant]") {
    lsu_tb::scenario_write_stall_gate<Vlsu_mem_cluster_mut>();
}

TEST_CASE("LsuMemIf: a read staged with a write wins the command channel "
          "(mutant)", "[rtl][mem][lsu][mutant]") {
    lsu_tb::scenario_read_over_write_same_cycle<Vlsu_mem_cluster_mut>();
}

TEST_CASE("LsuMemIf: a read never preempts a burst in flight (mutant)",
          "[rtl][mem][lsu][mutant]") {
    lsu_tb::scenario_read_never_preempts_a_burst<Vlsu_mem_cluster_mut>();
}

TEST_CASE("LsuMemIf: fill beats are presented once while the metadata head "
          "waits (mutant)", "[rtl][mem][lsu][mutant]") {
    lsu_tb::scenario_split_and_pop_at_leisure<Vlsu_mem_cluster_mut>();
}

TEST_CASE("LsuMemIf: a mixed storm holds the completion pairing and the bus "
          "write order (mutant)", "[rtl][mem][lsu][mutant]") {
    lsu_tb::scenario_mixed_storm<Vlsu_mem_cluster_mut>();
}
