#pragma once

#include "gpu_sim/config.h"
#include "gpu_sim/trace_event.h"
#include "gpu_sim/functional/register_file.h"
#include "gpu_sim/functional/tensor_memory.h"
#include "gpu_sim/functional/memory.h"
#include <array>
#include <memory>
#include <vector>

namespace gpu_sim {

// The pending reconvergence PC armed by SETRPC (spec sec 2.6). SETRPC does not
// push; it arms this slot, which the immediately-following conditional branch
// consumes (or any other instruction clears). Architectural state per warp.
struct ArmedRpc {
    bool valid = false;
    uint32_t addr = 0;
};

// A reconvergence-stack entry (spec sec 2.6, armed-rpc scheme). Pushed by a
// divergent conditional branch: the not-taken lanes stay active and run the
// fall-through, while the taken lanes are parked in {other_pc, other_mask}. A
// JOIN whose address equals rpc switches active execution to the parked group
// (clearing other_mask so the entry is now spent), and later restores
// restore_mask (all lanes that were active at the branch) as reconvergence.
struct DivStackEntry {
    uint32_t rpc = 0;           // reconvergence PC (the JOIN address that drains this entry)
    uint32_t other_pc = 0;      // parked group's resume PC (the branch target)
    uint32_t other_mask = 0;    // parked lanes; set to 0 once switched-to (spent)
    uint32_t restore_mask = 0;  // full active mask at the branch, restored on merge
};

// The per-warp copy shape written by CPSHAPE and snapshotted by every
// subsequent CPASYNC (spec sec 2.7, the async copy engine). Architectural
// state per warp, in the TMEMBASE mould: set-once-per-configuration, written
// under lane 0, cleared on reset()/init_kernel(). `stride` is the global row
// stride S in bytes (the raw rs1 value); the remaining three fields are the
// unpacked rs2 word (bits [15:0] row_bytes L, [27:16] rows R, [31:28] mode).
// The all-zero default is deliberately ILLEGAL as a descriptor (R = 0, L = 0),
// so a CPASYNC issued before any CPSHAPE panics PANIC_COPY_DESC rather than
// copying something arbitrary.
struct CopyShape {
    uint32_t stride = 0;
    uint32_t rows = 0;
    uint32_t row_bytes = 0;
    uint32_t mode = 0;
};

class FunctionalModel {
public:
    // Owning form: the model allocates its own external memory image, sized by
    // config.external_memory_size_bytes.
    explicit FunctionalModel(const SimConfig& config);

    // Shared form: the model executes over an external memory image it shares
    // with peer models. Every other piece of architectural state — register
    // file, TMEM, SMEM, instruction memory, lookup table, warp masks — stays
    // private, so a grid of SMs is a grid of these over one global address
    // space (spec sec 5.4, 6.8). `memory` must be non-null.
    FunctionalModel(const SimConfig& config, std::shared_ptr<FlatMemory> memory);

    // Execute the instruction at the given PC for the given warp.
    // Updates register file and memory state. Returns a TraceEvent.
    TraceEvent execute(WarpId warp_id, uint32_t pc);

    // State accessors
    FunctionalRegisterFile& register_file() { return reg_file_; }
    const FunctionalRegisterFile& register_file() const { return reg_file_; }
    FunctionalTensorMemory& tensor_memory() { return tmem_; }
    const FunctionalTensorMemory& tensor_memory() const { return tmem_; }
    FlatMemory& memory() { return *memory_; }
    const FlatMemory& memory() const { return *memory_; }
    // The external memory image as a shared handle, for building peer SMs over
    // the same global address space (the shared form of the constructor).
    std::shared_ptr<FlatMemory> memory_handle() const { return memory_; }
    InstructionMemory& instruction_memory() { return instr_mem_; }
    const InstructionMemory& instruction_memory() const { return instr_mem_; }
    LookupTable& lookup_table() { return lookup_table_; }
    const LookupTable& lookup_table() const { return lookup_table_; }
    SharedMemory& shared_memory() { return shared_mem_; }
    const SharedMemory& shared_memory() const { return shared_mem_; }

    // Warp state
    bool is_warp_active(WarpId warp) const { return warp_active_[warp]; }
    void set_warp_active(WarpId warp, bool active) { warp_active_[warp] = active; }
    bool is_panicked() const { return panicked_; }
    uint32_t panic_warp() const { return panic_warp_; }
    uint32_t panic_cause() const { return panic_cause_; }
    uint32_t panic_pc() const { return panic_pc_; }
    void latch_panic(WarpId warp, uint32_t pc, uint32_t cause);

    // Tensor operand bank-row alignment (spec sec 4.6.1). The staging buffer
    // fills from SMEM with aligned bank-row reads, so a TMMA/TMEMLD operand
    // base must sit on a bank row: `shared_mem_banks * 4` bytes (128 B at the
    // default geometry). Violation is PANIC_TENSOR_OPERAND_ALIGN.
    bool tensor_operand_aligned(uint32_t base) const {
        const uint32_t row_bytes = config_.shared_mem_banks * 4u;
        return row_bytes == 0 || (base % row_bytes) == 0;
    }

    // Per-warp TMEM base register (spec sec 2.2). Architectural state, like
    // active_mask() above: every TMEM row reference of this warp resolves to
    // effective_row = (tmem_base(warp) + imm12) & 0xFFF, once, at issue. Read
    // by the timing model's TMEM hazard checker so its row arithmetic is the
    // SAME base the functional write/read path used, rather than a shadow copy
    // that could drift from TMEMBASE.
    uint16_t tmem_base(WarpId warp) const { return tmem_base_[warp]; }

    // Kernel launch (spec sec 6.2): seeds the register file, marks the
    // launched warps active, and clears the per-launch architectural state
    // (divergence state, TMEM base, copy shape, panic latch). TMEM and the
    // scratchpad persist from the previous launch (spec sec 6.6).
    void init_kernel(const SimConfig& config);

    // CTRL.RESET (spec sec 6.6): every warp inactive, TMEM zeroed, the
    // per-warp registers cleared, and the scratchpad poisoned (its contents
    // are undefined after a reset; SharedMemory::kPoisonWord).
    void reset();

    // Per-warp active mask accessor (spec sec 2.6). Architectural state, exactly
    // like the register file: the mask under which the next instruction of this
    // warp will execute. Full 32-lane mask when the warp is fully converged.
    uint32_t active_mask(WarpId warp) const { return active_mask_[warp]; }

    // High-water mark of the reconvergence stack depth (spec sec 2.6),
    // observed across ALL warps and the whole run so far. Updated inside
    // push_div_stack() -- the only mutator that can grow a stack -- so it is
    // always current with no separate polling loop. Timing/observability-only
    // (Stats::divergence_stack_peak mirrors this after every issue, sec
    // trace_and_perf_counters.md); does not affect functional correctness.
    // Zero on a divergence-free binary (no warp ever pushes).
    uint32_t divergence_stack_peak() const { return div_stack_peak_; }

private:
    uint32_t execute_load(MemOp op, uint32_t addr);
    void execute_store(MemOp op, uint32_t addr, uint32_t data);
    uint8_t mem_access_size(MemOp op) const;

    // Same-byte store-collision checker (spec sec 5.2). Two active lanes of one
    // store naming the same BYTE with DIFFERING values leave that byte
    // undefined on hardware; equal values are defined (the carve-out). Throws
    // std::runtime_error on a differing-value collision, naming the PC, warp,
    // byte address, and the colliding lanes and values. Called before the lane
    // sweep commits any byte, and only when the cheap disjointness screen in
    // execute() cannot rule a collision out. Read-only — the applied semantics
    // (ascending lane order) are unchanged by it.
    void check_store_byte_collisions(WarpId warp_id, uint32_t pc,
                                     const DecodedInstruction& d,
                                     uint32_t mask) const;

    // Push a parked-group entry for the warp; returns false (overflow) when the
    // stack is already at config_.divergence_stack_depth.
    bool push_div_stack(WarpId warp, uint32_t rpc, uint32_t other_pc,
                        uint32_t other_mask, uint32_t restore_mask);

    SimConfig config_;
    FunctionalRegisterFile reg_file_;
    FunctionalTensorMemory tmem_;
    // The external memory image. Held by shared_ptr so several models can
    // execute over ONE image (the shared constructor above) while the ordinary
    // owning constructor allocates a private one. A shared_ptr rather than a
    // reference member because the model stays copy- and move-assignable — and
    // note what that means: copying a model SHARES its image rather than
    // duplicating it. Every call site assigns from a temporary, which moves.
    std::shared_ptr<FlatMemory> memory_;
    InstructionMemory instr_mem_;
    LookupTable lookup_table_;
    SharedMemory shared_mem_;

    std::array<bool, MAX_WARPS> warp_active_{};

    // Warp-divergence architectural state (spec sec 2.6, armed-rpc scheme).
    // Per-warp active mask (reset all-ones), the pending SETRPC-armed
    // reconvergence PC, and the parked-group stack (bounded by
    // config_.divergence_stack_depth). Updated at execute time, in program
    // order — paths are serialized by the stack, so this is sound.
    std::array<uint32_t, MAX_WARPS> active_mask_{};
    std::array<ArmedRpc, MAX_WARPS> armed_rpc_{};
    std::array<std::vector<DivStackEntry>, MAX_WARPS> div_stack_{};

    // Per-warp TMEM base register (spec sec 2.2, 3). Written by TMEMBASE
    // (custom-2 funct3=0x1); every TMEM row reference by this warp resolves to
    // effective_row = (tmem_base_[warp] + row_imm) & 0xFFF, computed once per
    // instruction (multi-row sweeps then index effective_row + i with no
    // re-wrap; rows past the last hit the sec 7.1 clamp). 12-bit value; reset
    // to 0 on construction, reset(), and every kernel launch so a binary that
    // never issues TMEMBASE is bit-identical to the pre-TMEMBASE model.
    std::array<uint16_t, MAX_WARPS> tmem_base_{};

    // Per-warp copy shape register (spec sec 2.7, the async copy engine).
    // Written by CPSHAPE (custom-2 funct3=0x5) under lane 0; every subsequent
    // CPASYNC of the same warp SNAPSHOTS it into the descriptor it enqueues, so
    // a later CPSHAPE never retroactively changes an already-issued copy. Reset
    // to the all-zero (illegal) shape on construction, reset(), and every
    // kernel launch, exactly like tmem_base_ above.
    std::array<CopyShape, MAX_WARPS> copy_shape_{};
    // High-water mark backing divergence_stack_peak(). Monotonic non-
    // decreasing within a run; reset to 0 on init_kernel()/reset().
    uint32_t div_stack_peak_ = 0;

    bool panicked_ = false;
    uint32_t panic_warp_ = 0;
    uint32_t panic_cause_ = 0;
    uint32_t panic_pc_ = 0;

    uint64_t sequence_counter_ = 0;
};

} // namespace gpu_sim
