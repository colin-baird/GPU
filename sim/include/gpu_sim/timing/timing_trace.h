#pragma once

#include "gpu_sim/trace_event.h"
#include "gpu_sim/types.h"
#include <array>
#include <cstdint>
#include <fstream>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace gpu_sim {

// Trace destinations set from the CLI; an empty path disables that output. Each
// boundary-capture stream is its own file with its own CONFIG geometry and time base, and
// enabling one never perturbs another's output.
struct TimingTraceOptions {
    // Chrome/Perfetto structured trace (--trace-file).
    std::string output_path;
    // TENSOR boundary capture (--tensor-boundary-trace).
    std::string tensor_boundary_path;
    // MEMORY boundary capture (--memory-boundary-trace).
    std::string memory_boundary_path;
    // COPY boundary capture (--copy-boundary-trace). The copy engine's external-memory
    // traffic is in the MEMORY stream, under ids >= num_mshrs.
    std::string copy_boundary_path;
    // ISSUE/WRITEBACK boundary capture (--issue-boundary-trace): issue->operand-collect and
    // the writeback arbiter's decisions on a real-cycle time base with WB_STALL freeze
    // markers, since the arbiter does not freeze with the front end.
    std::string issue_boundary_path;

    bool enabled() const { return !output_path.empty(); }
    bool tensor_boundary_enabled() const {
        return !tensor_boundary_path.empty();
    }
    bool memory_boundary_enabled() const {
        return !memory_boundary_path.empty();
    }
    bool copy_boundary_enabled() const { return !copy_boundary_path.empty(); }
    bool issue_boundary_enabled() const {
        return !issue_boundary_path.empty();
    }
};

enum class WarpTraceState : uint8_t {
    FETCH,
    DECODE_PENDING,
    OPERAND_COLLECT,
    EXECUTE_ALU,
    EXECUTE_MUL,
    EXECUTE_DIV,
    EXECUTE_SFU,
    ADDR_GEN,
    LDST_FIFO,
    COALESCING,
    MEMORY_WAIT,
    WRITEBACK_WAIT,
    AT_REST,
    AT_BARRIER,
    // Parked at a GBARRIER until the machine releases every SM of the launch (spec sec 4.9.1).
    AT_GBARRIER,
    PANIC_DRAIN,
    RETIRED
};

enum class WarpRestReason : uint8_t {
    NONE,
    WAIT_FRONTEND,
    WAIT_BRANCH_SHADOW,
    WAIT_SCOREBOARD,
    WAIT_UNIT_ALU,
    WAIT_UNIT_MULTIPLY,
    WAIT_UNIT_DIVIDE,
    WAIT_UNIT_SFU,
    WAIT_UNIT_LDST,
    // Per-warp LSU-outstanding gate (spec sec 4.3, 5.2.1): the warp already
    // has gather_entries global memory entries in flight, so its next one is
    // held at issue rather than at the shared addr-FIFO head.
    WAIT_LSU_OUTSTANDING,
    WAIT_TENSOR_FIFO_FULL,
    // Issue blocked by the copy-FIFO occupancy gate (spec sec 2.7, 4.3, 4.6.2).
    WAIT_COPY_FIFO_FULL,
    WAIT_ROUND_ROBIN,
    WAIT_L1_MSHR,
    WAIT_L1_WRITE_BUFFER,
    // L1 shared lane<->line network (spec sec 5.3.1 Port model): the warp's
    // command cannot cross the lane/line boundary this cycle because the
    // network is still serving an earlier extraction or compose.
    WAIT_L1_LINE_PORT,
    WAIT_MEMORY_RESPONSE,
    WAIT_WRITEBACK,
    WAIT_BARRIER,
    // Grid barrier (spec sec 4.9.1): the warp arrived at a GBARRIER and is held
    // out of issue until the machine releases every ready SM together.
    WAIT_GBARRIER,
    WAIT_TWAIT,
    WAIT_CPWAIT,
    // TMEM row-parity read-port gate (spec sec 4.3, 7.1): a TMEMRD candidate
    // held out of issue for a cycle because the TMMA accumulate read active at
    // its execute cycle targets the same row-parity TMEM slice.
    WAIT_TMEM_PORT,
    // Shared-store RAW gate (spec sec 4.3, 5.7): a TMMA/TMEMLD held out of issue until every
    // issued shared op has completed and the scratchpad store path is quiescent.
    WAIT_SMEM_STORE_DRAIN
};

struct WarpTraceSnapshot {
    uint32_t warp_id = 0;
    bool active = false;
    WarpTraceState state = WarpTraceState::RETIRED;
    WarpRestReason rest_reason = WarpRestReason::NONE;
    uint32_t pc = 0;
    uint32_t raw_instruction = 0;
    ExecUnit target_unit = ExecUnit::NONE;
    uint8_t dest_reg = 0;
    bool branch_taken = false;
    uint32_t branch_target = 0;
    bool has_memory_address = false;
    uint32_t first_memory_address = 0;
    bool coalesced_memory = false;

    // Divergence observability (spec sec 2.6). has_active_mask: active_mask is the
    // instruction's architectural mask; false at sites without one (the multiply pipeline,
    // MSHR fill waits). div_outcome is set only at the operand-collect and ALU sites.
    bool has_active_mask = false;
    uint32_t active_mask = 0xFFFFFFFFu;
    DivergenceOutcome div_outcome = DivergenceOutcome::NONE;
};

struct CycleTraceSnapshot {
    uint64_t cycle = 0;
    uint32_t num_warps = 0;
    std::array<WarpTraceSnapshot, MAX_WARPS> warps{};

    uint32_t active_warps = 0;
    bool opcoll_busy = false;
    uint32_t opcoll_warp = 0;
    bool alu_busy = false;
    bool mul_busy = false;
    uint32_t mul_pipeline_occupancy = 0;
    bool div_busy = false;
    bool sfu_busy = false;
    bool ldst_busy = false;
    uint32_t ldst_fifo_depth = 0;
    uint32_t active_mshrs = 0;
    uint32_t secondary_mshrs = 0;
    uint32_t pinned_lines = 0;
    uint32_t write_buffer_depth = 0;
    bool panic_active = false;
};

const char* to_string(WarpTraceState state);
const char* to_string(WarpRestReason reason);
const char* to_string(DivergenceOutcome outcome);

using TraceArgValue = std::variant<int64_t, uint64_t, double, std::string, bool>;
using TraceArgs = std::vector<std::pair<std::string, TraceArgValue>>;

// Writes the Chrome / Perfetto JSON trace. An I/O sink, not a clocked stage: its fields are
// file bookkeeping, not pipeline state.
class ChromeTraceWriter {
public:
    explicit ChromeTraceWriter(const std::string& path);
    ~ChromeTraceWriter();

    ChromeTraceWriter(const ChromeTraceWriter&) = delete;
    ChromeTraceWriter& operator=(const ChromeTraceWriter&) = delete;

    bool is_open() const { return out_.is_open(); }
    const std::string& path() const { return path_; }

    void write_process_metadata(int pid, const std::string& name);
    void write_thread_metadata(int pid, int tid, const std::string& name, int sort_index = 0);
    void write_complete(const std::string& name, uint64_t ts, uint64_t dur,
                        int pid, int tid, const TraceArgs& args = {});
    void write_instant(const std::string& name, uint64_t ts, int pid, int tid,
                       const TraceArgs& args = {});
    void write_counter(const std::string& name, uint64_t ts, int pid, int tid,
                       const TraceArgs& args);
    void finalize();

private:
    std::ofstream out_;
    std::string path_;              // sim-instrumentation
    bool first_event_ = true;       // sim-instrumentation
    bool finalized_ = false;        // sim-instrumentation

    void begin_event();
    static void write_escaped(std::ostream& out, const std::string& value);
    static void write_args(std::ostream& out, const TraceArgs& args);
};

} // namespace gpu_sim
