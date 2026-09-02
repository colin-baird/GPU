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

struct TimingTraceOptions {
    // Chrome/Perfetto structured trace destination (--trace-file).
    std::string output_path;
    // TENSOR boundary-capture trace destination (--tensor-boundary-trace).
    // An independent channel: it shares this options struct only because both
    // are backend/CLI concerns rather than SimConfig machine parameters.
    std::string tensor_boundary_path;
    // MEMORY boundary-capture trace destination (--memory-boundary-trace).
    // A stream of its own rather than more record kinds in the tensor file:
    // the two boundaries carry disjoint CONFIG geometry and disjoint time
    // bases, and the tensor replay fixtures are pinned files read by a strict
    // parser. Enabling either capture never perturbs the other's output.
    std::string memory_boundary_path;
    // COPY boundary-capture trace destination (--copy-boundary-trace). The
    // third stream, on the same terms as the second: the copy engine's own
    // CONFIG geometry and its own logical time base. Its share of the external
    // memory transport already rides the MEMORY stream under ids >=
    // num_mshrs and is not duplicated here.
    std::string copy_boundary_path;
    // ISSUE/WRITEBACK boundary-capture trace destination
    // (--issue-boundary-trace). The fourth stream: the issue->operand-collect
    // edge plus the writeback arbiter's port decisions, on a REAL-cycle time
    // base with explicit WB_STALL freeze markers (the arbiter's half of the
    // boundary does not freeze with the front end, so this stream cannot ride
    // a frozen logical clock the way the other three do).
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
    // Parked at a GBARRIER awaiting the machine-level release (spec sec 4.9.1).
    // Distinct from AT_BARRIER because the wait spans the whole grid: the SM
    // holds the warp until every SM in the launch is ready.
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
    // Copy engine (spec sec 2.7, 4.3, 4.6.2): issue blocked by the
    // copy-FIFO occupancy gate, and the CPWAIT wait_group hold.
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
    // Shared-store RAW gate (spec sec 4.3, 5.7): a TMMA/TMEMLD held out of
    // issue until every shared op the issue stage put on the scratchpad path
    // has completed and the unit's store path is quiescent, so its staging
    // SHSTs are in the banks before its operand fetch reads them.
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

    // Warp-divergence observability (spec sec 2.6). has_active_mask is true
    // only at snapshot sites that have direct access to the instruction's
    // TraceEvent/WritebackEntry active_mask (operand-collect, ALU, LD/ST
    // addr-gen/FIFO/coalescing, and writeback-wait for the gather buffer and
    // every fixed-latency unit) -- the multiply pipeline snapshot (fully
    // flattened, no mask field) and MSHR entries (a different fill-wait
    // lane_mask, not the architectural active mask) are not wired, so their
    // slices leave this false rather than report a misleadingly "full" mask.
    // div_outcome is populated only at the two sites that carry a full
    // TraceEvent for a control op (operand-collect, ALU); it stays NONE
    // everywhere else, including every non-control instruction.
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
    // ChromeTraceWriter is an I/O sink for the Chrome / Perfetto trace
    // exporter — not a clocked-hardware stage. Its fields are file-handle
    // bookkeeping, not pipeline state; the strict-compliance taxonomy's
    // primitive-wrap requirement does not apply.
    std::ofstream out_;
    std::string path_;              // sim-instrumentation
    bool first_event_ = true;       // sim-instrumentation
    bool finalized_ = false;        // sim-instrumentation

    void begin_event();
    static void write_escaped(std::ostream& out, const std::string& value);
    static void write_args(std::ostream& out, const TraceArgs& args);
};

} // namespace gpu_sim
