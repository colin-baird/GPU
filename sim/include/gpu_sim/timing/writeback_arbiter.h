#pragma once

#include "gpu_sim/timing/pipeline_stage.h"
#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/operand_collector.h"
#include "gpu_sim/timing/scoreboard.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/stats.h"
#include <vector>
#include <optional>

namespace gpu_sim {

class IssueBoundaryTraceWriter;

// A dispatched op's result entry: valid only for a write to a register other than x0, the
// only kind that reserved a writeback slot at issue.
inline WritebackEntry make_writeback_entry(const DispatchInput& input, ExecUnit unit,
                                           uint64_t issue_cycle) {
    WritebackEntry entry;
    entry.valid = input.decoded.has_rd && input.decoded.rd != 0;
    entry.warp_id = input.warp_id;
    entry.dest_reg = input.decoded.rd;
    entry.values = input.trace.results;
    entry.source_unit = unit;
    entry.pc = input.pc;
    entry.raw_instruction = input.decoded.raw;
    entry.issue_cycle = issue_cycle;
    entry.active_mask = input.trace.active_mask;
    return entry;
}

// Writeback arbiter (spec §4.7), mirroring rtl/core/wb_arbiter.sv: grants the single GPRF
// write port each cycle. The LDST-typed sources (LoadGatherBufferFile, SharedMemoryUnit) are
// variable latency; ALU, MULTIPLY and SFU present on reserved bitmap slots through their
// selected face; DivideUnit reserves a worst-case slot and may drain earlier. Priority: one
// load (first registered wins, the loser holds) > {fixed, due divide} > opportunistic divide.
// A load displacing a due writeback raises the stall equation, which
// current_writeback_stalled() presents registered, freezing the domain the next cycle. The
// port and commit() are outside the freeze. The arbiter runs first in the evaluate sweep for
// next_busy() and the boundary-capture window.
class WritebackArbiter : public PipelineStage, public RegisteredStage {
public:
    WritebackArbiter(Scoreboard& scoreboard, Stats& stats);

    void evaluate() override;
    void commit() override;
    void reset() override;

    // Panic flush, called by TimingModel::tick() when the panic signal goes active.
    void flush();

    // Sources are classified by get_type(); registration order breaks ties between LDST
    // sources.
    void add_source(ExecutionUnit* unit);

    // The writeback that happened this cycle (for stats/trace).
    const std::optional<WritebackEntry>& current_committed_entry() const {
        return entry_.current();
    }
    // COMBINATIONAL backward: a grant this cycle, or a source still presenting a result (one
    // produced this cycle, after the arbiter ran). Read by
    // TimingModel::execution_units_drained().
    bool next_busy() const;
    uint32_t ready_source_count() const;

    // REGISTERED-backward writeback stall (spec §4.7): the stall equation (a load taking the
    // port while a due writeback, a fixed face or a due divide, needed it) as of the previous
    // cycle. Freeze-domain members sample it once at the top of evaluate(); the displaced
    // writeback drains from its unit's skid rank on the first port-free cycle. A buffered,
    // not-due divide is never displaced.
    bool current_writeback_stalled() const {
        return writeback_stalled_.current();
    }

    // REGISTERED: the edge that ended the previous cycle was frozen, one rank behind
    // current_writeback_stalled(). A freeze holds the operand collector's output, so this marks
    // a re-evaluation of the same op; ALUUnit fires once-per-branch effects only without it.
    bool current_was_frozen_last_cycle() const {
        return was_frozen_last_cycle_.current();
    }

    // WB and WB_STALL records for the boundary capture (issue_boundary_trace.h); null unless
    // capturing. evaluate() opens the shared writer's per-cycle window; commit(), ungated
    // because the port works on frozen cycles, flushes it.
    void set_boundary_trace(IssueBoundaryTraceWriter* trace) {
        boundary_trace_ = trace;
    }
    void set_sim_cycle(const uint64_t* cycle) { sim_cycle_ = cycle; }

private:
    // Fixed sources whose selected face holds a result; the scheduler's bitmap keeps it <= 1.
    uint32_t count_fixed_with_result() const;
    // The fixed source with a result on its selected face, or nullptr.
    ExecutionUnit* first_fixed_with_result() const;

    Scoreboard& scoreboard_;                  // back-pointer
    Stats& stats_;                            // back-pointer
    std::vector<ExecutionUnit*> sources_;     // back-pointer
    IssueBoundaryTraceWriter* boundary_trace_ = nullptr; // sim-instrumentation
    const uint64_t* sim_cycle_ = nullptr;     // back-pointer

    // The port grant; current() is last cycle's writeback, whose scoreboard clear evaluate()
    // applies.
    Reg<std::optional<WritebackEntry>> entry_;
    // This cycle's stall equation: the D input of writeback_stalled_.
    Wire<bool> writeback_stall_event_;
    // A grant this cycle; read through next_busy().
    Wire<bool> busy_;
    // Last cycle's stall equation; a silent cycle latches false.
    PulseReg<bool> writeback_stalled_;
    // writeback_stalled_ delayed by one cycle.
    Reg<bool> was_frozen_last_cycle_;
};

} // namespace gpu_sim
