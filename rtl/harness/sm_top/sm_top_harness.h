// sm_top_harness — the reusable host-side driver for the Verilated full SM.
//
// `rtl/core/sm_top.sv` is the whole single-SM GPU, but it has no host control
// plane: §6.1's CSR file and §6.7's DMA engine do not exist, so the program
// image, the SFU image, the argument preload, the launch pulse, §6.6's TMEM
// zero sweep and the Avalon-MM master all leave the node as bare ports. This
// class is what stands in for that missing plane. It owns the clock, the reset,
// the four load faces, the launch pulse, an Avalon-MM slave with a real backing
// store, and the §6.5 drain predicate — so a caller hands it a `ProgramImage`
// and a set of arguments and gets back a completion verdict plus the bytes the
// kernel wrote.
//
// It is a LIBRARY, not a testbench: it links `gpu_sim_lib` for the program /
// SFU-image parsers the runner already uses, carries no Catch2 dependency, and
// reports contract violations as strings for its caller to judge. The two
// consumers it exists for are the harness smoke suite (`rtl/tb/sm_top_harness/`)
// and, later, a runner RTL backend that must present the same launch surface as
// `perf_sim`.
//
// ---------------------------------------------------------------------
// ONE KERNEL LAUNCH PER INSTANCE. NOT NEGOTIABLE.
//
// Block RAM contents survive `rst_n` — an M10K has no reset port and its
// power-up state is its only defined initial state (`prim_ram_sdp` artifact 4).
// The register file is block RAM, so §6.3's "x7–x31 are initialized to 0"
// holds STRUCTURALLY at power-up and by nothing else afterwards: a second
// launch on the same instance would inherit the first kernel's registers, its
// instruction image and its SFU image. §6.6's `CTRL.RESET` is the operation
// that would restore them, and the control plane that implements it does not
// exist yet.
//
// So: construct, load, launch, run, read back, destroy. A second `launch()` on
// a live instance is outside the contract and is rejected rather than
// attempted. A fresh process-level instance is the reset.
//
// ---------------------------------------------------------------------
// CYCLE COUNTS ARE NOT THE SIMULATOR'S.
//
// The external-memory model here is the shared Avalon slave in FIXED mode,
// its delay derived from the simulator's `SimConfig::external_memory_latency_cycles`
// by the whole-SM rule in `avalon_slave.h` (`sm_fixed_delay_for_sim_latency`:
// delay = L - 6, measured so that a global load's miss-over-hit round trip is
// the same number of cycles on both machines). That makes the MEMORY cost
// equal, not the totals: several units ship deliberate registered ranks beyond
// their sim mirrors (the front end's issue-to-dispatch is 3 cycles here
// against the sim's 1), a posted write occupies the bus for a whole burst,
// and §6.5's completion is a settle WINDOW (`kSettleCycles`) on top of the
// last busy cycle where the sim's count ends on the first drained one. Use
// this harness for ARCHITECTURAL results — the bytes in memory, the values in
// registers, the completion verdict. The count to put beside the sim's is
// `cycles()` from the launch pulse LESS `kSettleCycles` (the runner's
// `Kernel cycles (launch to quiet):` line); even that is context, not a
// contract.
#pragma once

#include "Vsm_top.h"
#include "Vsm_top___024root.h"
#include "avalon_slave.h"
#include "backing_store.h"
#include "gpu_sim/elf_loader.h"
#include "gpu_sim/timing/issue_boundary_trace.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace rtl_harness {

// Why `run()` stopped.
enum class RunStatus {
    Completed,  // §6.5's termination: all warps inactive AND the machine quiet
    Panicked,   // §4.8.1: a fault was reported on either panic face
    Timeout     // the cycle budget ran out with neither of the above standing
};

// Which of `sm_top`'s two panic report faces raised the fault (§4.8.1).
enum class PanicFace {
    Issue,      // pf_* — the warp scheduler's fault arm (EBREAK, illegal decode)
    Divergence  // pn_* — the reconvergence stack's panic
};

// The first fault seen, latched. §6.1's PANIC_PC has no pin on the issue face
// (see `has_pc`), so a caller must check that flag before reading `pc`.
struct PanicRecord {
    bool valid = false;
    PanicFace face = PanicFace::Issue;
    uint32_t warp = 0;
    uint32_t cause = 0;
    // The issue-side face publishes no PC, so `pc` is meaningful only for a
    // divergence-stack panic. See the header note in sm_top_harness.cpp.
    bool has_pc = false;
    uint32_t pc = 0;
};

// `BackingStore` / `ByteStore` — the external memory behind the Avalon slave —
// live in `rtl/harness/common/backing_store.h` (included above), shared with
// the multi-SM harness and the runner's `FlatMemoryStore` adapter.

class SmTopHarness {
public:
    // §4.1's image, as `sm_top`'s IMEM_WORDS default declares it.
    static constexpr uint32_t kImemWords = 8192;
    static constexpr uint32_t kImemBytes = kImemWords * 4;
    // §3's resident-warp count and §2.6's lane count, as the DUT elaborates.
    static constexpr uint32_t kNumWarps = 8;
    static constexpr uint32_t kLanes = 32;
    static constexpr uint32_t kNumRegs = 32;
    // §5.7's scratchpad geometry as `smem_pkg` (and `tensor_pkg`'s restated
    // copy) elaborates it — a PACKAGE constant, not a launch-time quantity.
    // A SimConfig naming a different size or bank count describes a different
    // machine, and a kernel staging map built for a larger scratchpad reaches
    // above the DUT's top, where its narrow address fields ALIAS rather than
    // fault; both RTL launch paths refuse such a config against these mirrors.
    static constexpr uint32_t kSmemWords = 8192;
    static constexpr uint32_t kSmemBanks = 16;
    // §6.3's ARG0–ARG5 land in x1–x6.
    static constexpr uint32_t kNumArgs = 6;
    // §2.3.3's table + descriptor image, in words.
    static constexpr uint32_t kSfuImageWords = 1040;

    // §6.5's termination is a SETTLE WINDOW, not an instant.
    //
    // `all_inactive` is produced at the ECALL's dispatch (§6.5's RTL note), and
    // two kinds of work outlive it. A fixed-latency result still in an execute
    // pipe has not reached the register file yet. And a store the cache side
    // has already accepted has not necessarily reached the bus: `lsu_cluster`'s
    // `st_idle` is explicitly a CACHE-SIDE condition — its own header states
    // that the transport's write buffer and the Avalon wrapper have no
    // observable on the face it reduces — so an accepted-but-undrained burst
    // reports idle. Measured on the store-stride kernel, the last write command
    // appears NINE cycles after `all_inactive` first rises.
    //
    // So completion requires every term to hold CONTINUOUSLY for this many
    // cycles: any bus command, any writeback commit, any dispatch presentation
    // restarts the window. Counting bus-quiet cycles independently of the SM's
    // own quiescence is the wrong shape and passes a kernel whose last store is
    // still in the write buffer — the SM can fall quiet in the middle of a
    // stretch of bus silence that is merely the gap between two bursts.
    //
    // The value covers the transport's structural read depth (9, see
    // `avalon_slave.h`), a whole four-beat burst, the deepest execute pipe and
    // slack besides.
    static constexpr uint64_t kSettleCycles = 64;

    // `SimConfig::external_memory_latency_cycles`, the SIM's latency. The
    // slave's delay is derived from it by the whole-SM rule in
    // `avalon_slave.h` (`sm_fixed_delay_for_sim_latency`), which is what
    // makes a global load cost the same external-memory cycles on both
    // machines; see the file header on what still keeps the totals apart.
    static constexpr int kDefaultMemLatencyCycles = 17;
    static constexpr int kDefaultFixedDelayCycles =
        rtl_tb::sm_fixed_delay_for_sim_latency(kDefaultMemLatencyCycles);

    // `external_store` is the memory this launch runs against. Null — the
    // default — means the instance's own `ByteStore`, so a single-launch
    // caller gets a private, zero-filled external memory and never has to
    // think about it. A non-null store is BORROWED: the caller owns it, it
    // must outlive the harness, and its contents are neither cleared at
    // construction nor at destruction. That is what a multi-launch chain
    // needs — a fresh instance per launch (the one-launch-per-instance rule
    // above) over external memory that persists across the whole chain,
    // exactly as the simulator's persistent `FlatMemory` behaves under a
    // fresh `TimingModel` per launch.
    // `fixed_mem_delay_cycles` is the slave's own delay (`FixedLatencyMode`:
    // command acceptance to the first returned beat), NOT a sim latency — a
    // caller holding a `SimConfig` converts through
    // `rtl_tb::sm_fixed_delay_for_sim_latency` first.
    explicit SmTopHarness(int fixed_mem_delay_cycles = kDefaultFixedDelayCycles,
                          BackingStore* external_store = nullptr);

#if defined(GPU_SIM_USE_DRAMSIM3)
    // External memory chosen at RUN TIME — FIXED at a latency constant, or
    // DRAMSim3 deciding every beat (`rtl_tb::RuntimeMode`, whose empty
    // `dram.config_path` means FIXED and is identical to the constructor
    // above). A DRAM-mode instance is a PERFORMANCE instrument: it answers what
    // this RTL does against real DDR3 timing, and it cannot back a lockstep or
    // a replay, which need memory with one latency constant. See the
    // `avalon_slave.h` header.
    //
    // DRAM STATE IS PER INSTANCE, and one instance is one launch. Open rows,
    // bank state and the refresh phase all start cold at every launch in a
    // chain, so a chain's later launches do not inherit the row locality the
    // earlier ones built up.
    explicit SmTopHarness(const rtl_tb::RuntimeMode& memory_model,
                          BackingStore* external_store = nullptr);
#endif
    ~SmTopHarness();

    SmTopHarness(const SmTopHarness&) = delete;
    SmTopHarness& operator=(const SmTopHarness&) = delete;

    // ---- load faces (§6.2 steps 1–3; machine-idle, pre-launch only) --------

    // §6.2 step 1. Segments whose base lies below the instruction image go
    // through §4.1's write port, the rest into external memory — the same split
    // `load_image_into_model()` applies on the simulator side. The WHOLE image
    // is filled with a canonical NOP first: an unwritten word reads as
    // 0x00000000, which is an INVALID encoding (§2.1), and a speculative fetch
    // past the end of a program would panic on it.
    void load_program(const gpu_sim::ProgramImage& image);

    // §6.2 step 2: the raw §2.3.3 image, word for word, through the SFU's load
    // port. Words below the table depth address every lane's table copy; the
    // tail routes to the descriptor file.
    void load_lookup_table(const std::string& path);

    // Host preload of an external-memory region from a raw binary file. Not a
    // §6 operation — the host writes external memory directly.
    void load_data(const std::string& path, uint32_t base_addr);
    void load_data(uint32_t base_addr, const uint8_t* data, std::size_t len);

    // §6.2 step 3 / §6.3: ARG0–ARG5 into x1–x6 of every warp named by the
    // mask, the 32-bit value replicated to all lanes.
    //
    // The mask (rather than a warp COUNT) is the parameter because `launch()`
    // takes a mask: §6.2's `CTRL.START` names an arbitrary set, and preloading
    // a set the launch does not match is a caller error worth being able to
    // express. Pass the same mask to both.
    void preload_args(uint32_t warp_mask, const std::array<uint32_t, kNumArgs>& args);

    // ---- launch and run ----------------------------------------------------

    // The ISSUE/WRITEBACK boundary-capture stream, written in the simulator's
    // own `--issue-boundary-trace` format (`resources/trace_and_perf_counters.md`
    // §4.8) so the two schedules can be compared record for record
    // (`tools/issue_stream_diff.py`). Pre-launch only; the stream runs from
    // the launch step (record cycle 0 = the cycle `lch_valid` is high) to the
    // last step of `run()`, settle tail included. Observation only: nothing
    // here drives the DUT.
    //
    // What each record reads (all pre-edge, the same instant the standing
    // invariants sample):
    //   ISSUE     the scheduler's issue face standing on a NON-frozen cycle
    //             (`is_valid_q && !wb_stall_q`) -- the presentation `opcol`
    //             latches, which is the cycle the simulator's OperandCollector
    //             records. A face held through a stall records once, on the
    //             cycle it is finally taken, exactly as the sim's stall-gated
    //             commit does.
    //   WB        the arbiter's grant this cycle (`gwb_accept` / `swb_take` /
    //             `fx_take` / `dv_take`), with the winner's warp, destination
    //             and mask read from the presenting client's own face. The
    //             SMEM client presents no mask; the arbiter writes every lane,
    //             so its record carries the full mask.
    //   WB_STALL  `wb_stall_q` high: the frozen cycle, as in the sim.
    void set_issue_boundary_trace(const std::string& path);

    // §6.2 step 4: one `lch_valid` pulse. Legal once per instance.
    void launch(uint32_t start_pc, uint32_t warp_mask);

    // One clock cycle, with the Avalon slave driven and every standing
    // invariant checked.
    //
    // IT ALSO PLAYS THE GRID BARRIER'S PLATFORM (§4.9.1). A standalone SM has
    // no sync node, so this harness is the node — `gbar_sync_node` at
    // NUM_SMS = 1, rank for rank: `gbar_ready_q` is captured into the node's
    // registered input rank on the cycle it stands, the fire is decided on
    // that rank the cycle after, and `gbar_release` is driven the cycle after
    // that (the node's release register, wired straight to the pin as
    // `soc_top` wires it). A `GBARRIER` picked in cycle N with everything
    // drained is therefore consumed at N+5, the count the composed node
    // charges and the one `TimingModel`'s single-SM join charges on the
    // simulator side. Doing it here rather than in a caller gives every
    // consumer of this class (the harness smoke, the runner's RTL backend, the
    // multi-launch runner) the semantics with no RTL special case and no
    // per-caller wiring. The arm/re-arm follows the node's: one grant per
    // ready, and no second grant until the rank has read ready low again.
    void step();

    // Steps until §6.5's termination stands, a panic latches, or the budget
    // runs out.
    RunStatus run(uint64_t max_cycles);

    // ---- observation -------------------------------------------------------

    std::vector<uint8_t> read_mem(uint32_t addr, uint32_t len) const;
    uint32_t read_mem_word(uint32_t addr) const;

    // The committed architectural value of one thread's register, read out of
    // the register file's bank array through the harness build's Verilator
    // probe (`sm_top_probe.vlt`). Meaningful when the register is not pending:
    // a register with a scoreboard bit set has an in-flight producer and the
    // array still holds its old value.
    uint32_t read_gpr(uint32_t warp, uint32_t reg, uint32_t lane) const;

    // The fetch stage's per-warp next-fetch address (`nxt_q`: the sequential
    // prefetch PC, corrected by taken arrivals and redirects), for diagnosing
    // a hang.
    uint32_t read_next_fetch_pc(uint32_t warp) const;

    uint64_t cycles() const { return cycle_; }
    const PanicRecord& panic() const { return panic_; }
    bool drained() const;

    // The first standing-invariant violation seen, empty while clean. A caller
    // that never checks this is not running the invariants.
    const std::string& invariant_error() const { return invariant_error_; }

    // §5.6.1 traffic census — the sharpest single mis-wire detector this
    // composition has for programs that touch no memory.
    uint64_t avalon_reads() const { return avalon_reads_; }
    uint64_t avalon_writes() const { return avalon_writes_; }
    // How many §4.9.1 grid-barrier releases this harness granted — one per
    // `GBARRIER` the kernel executed, since a single SM's join is itself.
    uint64_t gbar_releases() const { return gbar_releases_; }
    bool avalon_commanded() const { return (avalon_reads_ + avalon_writes_) != 0; }

    // Escape hatch for a caller that needs a face this class does not expose.
    // Reading is safe at any point; driving inputs is the harness's job.
    const Vsm_top& dut() const { return dut_; }

private:
    // Every drain term at this instant. `drained()` is this holding without a
    // break for `kSettleCycles`.
    bool machine_quiet() const;
    void idle_inputs();
    void bring_up();
    void tmem_zero_sweep();
    void write_image_word(uint32_t word_index, uint32_t value);
    void check_invariants();
    void observe_pre_edge();
    void trace_issue_boundary();
    void apply_accepted_beats();
    void fail(const std::string& why);

    // Everything both constructors do once `bfm_` and `store_` are bound.
    void finish_construction();

    Vsm_top dut_;
    rtl_tb::AvalonSlave<Vsm_top> bfm_;
    // The instance's own external memory, used only when the constructor was
    // handed no store. `store_` is the one every access goes through.
    ByteStore own_store_;
    BackingStore* store_ = nullptr;

    // The bank-array base pointer for each lane's register file, resolved once
    // from the probe's flattened symbols (they are per-instance names, so the
    // lane index cannot be an array subscript).
    const uint32_t* gprf_bank_[kLanes] = {};

    uint64_t cycle_ = 0;
    // The harness cycle on which the launch pulse stood -- the origin of the
    // boundary stream's cycle field.
    uint64_t launch_cycle_ = 0;
    uint64_t settled_cycles_ = 0;
    uint64_t avalon_reads_ = 0;
    uint64_t avalon_writes_ = 0;
    // Beat position inside the current write burst. The master holds one
    // address across all four beats of a line burst (`mem_bus_wrapper`'s
    // `avl_address = cmd_addr_q`), so the beat's quarter of the line is not on
    // the bus and has to be counted here.
    uint32_t write_beat_ = 0;
    bool launched_ = false;
    bool program_loaded_ = false;
    // §4.9.1's self-release state (see `step()`): `gbar_rdy_q_` is the node's
    // registered input rank (`gbar_ready_q` as captured last cycle),
    // `gbar_pending_` the grant to drive on the next cycle (the node's
    // release register), `gbar_armed_` the node's one-grant-per-epoch
    // handshake.
    bool gbar_rdy_q_ = false;
    bool gbar_pending_ = false;
    bool gbar_armed_ = true;
    uint64_t gbar_releases_ = 0;
    PanicRecord panic_;
    std::string invariant_error_;
    // Null unless `set_issue_boundary_trace` was called.
    std::unique_ptr<gpu_sim::IssueBoundaryTraceWriter> issue_trace_;
};

}  // namespace rtl_harness
